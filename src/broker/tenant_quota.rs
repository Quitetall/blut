// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stateful per-tenant RAM reservations (ADR 0096 M2.1).
//!
//! The existing admission decision is whole-job shaped: it compares a recipe's
//! resolved peak [`Footprint`] against box capacity and a tenant sub-envelope.
//! This module owns the missing state around that pure decision. Reservation and
//! increment happen under one mutex; the returned RAII guard decrements on every
//! completion, error, cancellation, or unwind path.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::broker::admission::{AdmitDecision, TenantBudget, decide_with_tenant_quota};
use crate::broker::{Footprint, GIB, ResourceSnapshot};
use crate::error::{Result, TrainError};
use crate::tenant::Tenant;

/// Prepared tenant admission for one launch path: validated configured share +
/// one coherent resource snapshot. Recipe, HPO, and resume all use this seam so
/// policy resolution, semaphore sizing, and reservation cannot drift apart.
///
/// Neither launch-wide gate reads the box's free RAM (docs/PARTICIPATION.md
/// P14, 2026-12-26): what other jobs use at the instant a launch arrives is
/// the host queue's to wait on, node by node, from their footprints. Here
/// the executor's budget is the tenant's share of the box less the
/// `[queue.admission] reserve`, and a launch is refused only when its
/// footprint could never fit that. The trace13 bakeoff (2026-12-20) had p11
/// to p13 exit 1 with "effective RAM ceiling 0.000 GiB (tenant 56.554 GiB,
/// live 0.000 GiB)": they arrived while the jobs before them held the box.
#[derive(Debug)]
pub struct TenantAdmission {
    tenant: Tenant,
    fraction: f64,
    snapshot: ResourceSnapshot,
    reserve_gib: f64,
}

impl TenantAdmission {
    /// Probe the box once and prepare against it.
    pub fn prepare(tenant: Tenant) -> Result<Self> {
        Self::prepare_from(tenant, launch_snapshot())
    }

    /// Admission against `snapshot`, the one reading the launch has already
    /// taken, with the tenant's configured share and the host's
    /// `[queue.admission] reserve` (`broker.toml`, 2 GiB by default).
    pub fn prepare_from(tenant: Tenant, snapshot: ResourceSnapshot) -> Result<Self> {
        let policy = crate::config::tenants::TenantQuotaPolicy::load()?;
        let fraction = policy.fraction_for(&tenant)?;
        let reserve = crate::config::broker::load()?.queue.admission().reserve;
        Ok(Self::from_snapshot(tenant, fraction, snapshot)
            .with_reserve_gib(reserve as f64 / GIB as f64))
    }

    fn from_snapshot(tenant: Tenant, fraction: f64, snapshot: ResourceSnapshot) -> Self {
        Self {
            tenant,
            fraction,
            snapshot,
            reserve_gib: crate::config::broker::policy::DEFAULT_RAM_RESERVE as f64 / GIB as f64,
        }
    }

    /// The same admission leaving `gib` of the box to the OS.
    pub fn with_reserve_gib(mut self, gib: f64) -> Self {
        self.reserve_gib = gib.max(0.0);
        self
    }

    /// What the gates leave the OS: `[queue.admission] reserve`, GiB.
    pub fn reserve_gib(&self) -> f64 {
        self.reserve_gib
    }

    #[cfg(test)]
    pub(crate) fn from_snapshot_for_test(
        tenant: Tenant,
        fraction: f64,
        snapshot: ResourceSnapshot,
    ) -> Self {
        Self::from_snapshot(tenant, fraction, snapshot)
    }

    /// The immutable resource snapshot captured for this launch. Worker/batch
    /// tuning, executor sizing, and quota reservation must all read this same
    /// value rather than probing independently.
    pub fn snapshot(&self) -> &ResourceSnapshot {
        &self.snapshot
    }

    /// Executor semaphore capacity for this tenant: its share of the box's
    /// RAM less the reserve, whatever the box has free at this instant.
    ///
    /// `None` preserves historical single-tenant behavior when the platform
    /// cannot probe MemTotal. A fractional policy cannot be enforced without
    /// capacity data and is refused.
    pub fn executor_budget_gib(&self) -> Result<Option<u32>> {
        if self.snapshot.mem_total_gb <= 0.0 {
            if self.fraction == 1.0 {
                return Ok(None);
            }
            return Err(TrainError::other(format!(
                "cannot enforce tenant '{}' fraction {:.6}: MemTotal probe unavailable",
                self.tenant, self.fraction
            )));
        }
        let ceiling =
            TenantQuotaTracker::ceiling_gib(&self.snapshot, self.reserve_gib, self.fraction)?;
        if ceiling < 1.0 {
            return Err(TrainError::other(format!(
                "tenant '{}' RAM share {ceiling:.3} GiB ({:.1}G total less the {:.1}G \
                 [queue.admission] reserve, times {:.3}) is below the executor's 1 GiB \
                 accounting quantum",
                self.tenant, self.snapshot.mem_total_gb, self.reserve_gib, self.fraction,
            )));
        }
        Ok(Some(ceiling.floor() as u32))
    }

    /// Reserve `footprint` for the whole job against the box as if idle
    /// (`MemAvailable` read as `MemTotal`): refused only when it could never
    /// fit the box less the reserve, or the tenant's in-flight ceiling.
    pub fn reserve(&self, footprint: &Footprint) -> Result<TenantQuotaReservation> {
        let idle = ResourceSnapshot {
            mem_avail_gb: self.snapshot.mem_total_gb,
            ..self.snapshot.clone()
        };
        process_tracker().reserve(
            &idle,
            footprint,
            self.reserve_gib,
            &self.tenant,
            self.fraction,
        )
    }

    /// Reserve `footprint` against what the box has free now (this
    /// admission's `MemAvailable` less the reserve) as well as the tenant's
    /// ceiling. Only for work that cannot wait on the host queue and whose
    /// memory no ledger admitted (`HostLease::ram_admitted`): a remote
    /// peer's stage on a mesh worker is refused, so its submitter places it
    /// elsewhere, rather than started on a box that cannot hold it. A local
    /// launch never uses this: the host queue waits for its memory (P14).
    ///
    /// The free memory is read again when the reservation is decided
    /// (`/proc/meminfo`, else this admission's snapshot), less every live
    /// reservation made this way: two stages that arrive together do not
    /// both fit into the same free memory.
    pub fn reserve_now(&self, footprint: &Footprint) -> Result<TenantQuotaReservation> {
        let snapshot = self.snapshot.clone();
        process_tracker().reserve_now(
            move || {
                let mut now = snapshot;
                if let Some(info) = crate::broker::mem_admit::read_meminfo(std::path::Path::new(""))
                {
                    now.mem_avail_gb = info.available as f64 / GIB as f64;
                }
                let used = crate::broker::mem_admit::process_anon_bytes()
                    .map(|bytes| bytes as f64 / GIB as f64);
                (now, used)
            },
            footprint,
            self.reserve_gib,
            &self.tenant,
            self.fraction,
        )
    }
}

#[derive(Debug, Default)]
struct TrackerInner {
    in_flight_gib: Mutex<HashMap<Tenant, f64>>,
    /// What live [`TenantQuotaTracker::reserve_now`] reservations hold:
    /// memory a reading of `MemAvailable` may not show in use yet. Its lock
    /// is held from that reading to the reservation.
    now_gib: Mutex<NowReserved>,
}

/// The live [`TenantQuotaTracker::reserve_now`] reservations (M6).
#[derive(Debug, Default)]
struct NowReserved {
    /// Each by its id: what it reserves, GiB, and what this process used
    /// (anonymous memory, GiB) when it was made, before its stage started.
    live: HashMap<u64, (f64, Option<f64>)>,
    next: u64,
}

impl NowReserved {
    /// What the live reservations hold that `MemAvailable` may not show
    /// yet, with this process using `used` GiB now. Only while exactly one
    /// is live can what this process has grown by since be its stage's
    /// memory showing up (at most its own size): with several, growth
    /// cannot be told apart, and every one counts whole (fail closed), as
    /// with `used` or its base unknown.
    fn counted(&self, used: Option<f64>) -> f64 {
        let whole: f64 = self.live.values().map(|(gib, _)| gib).sum();
        match (self.live.values().next(), used) {
            (Some(&(gib, Some(base))), Some(used)) if self.live.len() == 1 => {
                gib - (used - base).clamp(0.0, gib)
            }
            _ => whole,
        }
    }
}

/// Process-wide-capable tenant RAM accountant. Clones share the same state.
#[derive(Clone, Debug, Default)]
pub struct TenantQuotaTracker {
    inner: Arc<TrackerInner>,
}

impl TenantQuotaTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Tenant's exact usable-RAM ceiling for one snapshot.
    pub fn ceiling_gib(snapshot: &ResourceSnapshot, floor_gib: f64, fraction: f64) -> Result<f64> {
        if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
            return Err(TrainError::other(format!(
                "invalid tenant quota fraction {fraction}; expected finite (0, 1]"
            )));
        }
        Ok((snapshot.mem_total_gb - floor_gib).max(0.0) * fraction)
    }

    /// Atomically decide and reserve `footprint` against the tenant's fraction
    /// of usable RAM (`MemTotal - floor_gib`). Invalid fractions fail closed.
    pub fn reserve(
        &self,
        snapshot: &ResourceSnapshot,
        footprint: &Footprint,
        floor_gib: f64,
        tenant: &Tenant,
        fraction: f64,
    ) -> Result<TenantQuotaReservation> {
        Self::ceiling_gib(snapshot, floor_gib, fraction).map_err(|_| {
            TrainError::other(format!(
                "invalid tenant '{tenant}' quota fraction {fraction}; expected finite (0, 1]"
            ))
        })?;

        let mut state = self
            .inner
            .in_flight_gib
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let reserved_gib = footprint.ram_bytes as f64 / GIB as f64;

        // Preserve the pre-tenancy gate's probe-miss behavior for a 100% share:
        // an unreadable MemTotal admitted rather than wedging every non-Linux /
        // sandboxed launch. A fractional share cannot be measured, so refuse it.
        if snapshot.mem_total_gb <= 0.0 {
            if fraction < 1.0 {
                return Err(TrainError::other(format!(
                    "cannot enforce tenant '{tenant}' fraction {fraction:.6}: MemTotal probe unavailable"
                )));
            }
            *state.entry(tenant.clone()).or_insert(0.0) += reserved_gib;
            drop(state);
            return Ok(TenantQuotaReservation {
                inner: self.inner.clone(),
                tenant: tenant.clone(),
                reserved_gib,
                now_id: None,
            });
        }

        let in_flight_gb = state.get(tenant).copied().unwrap_or(0.0);
        let budget = TenantBudget::from_fraction(
            tenant.to_string(),
            in_flight_gb,
            snapshot.mem_total_gb,
            floor_gib,
            fraction,
        );
        match decide_with_tenant_quota(snapshot, footprint, floor_gib, Some(&budget)) {
            AdmitDecision::Refuse { reason } => return Err(TrainError::other(reason)),
            AdmitDecision::Admit { .. } => {}
        }

        *state.entry(tenant.clone()).or_insert(0.0) += reserved_gib;
        drop(state);

        Ok(TenantQuotaReservation {
            inner: self.inner.clone(),
            tenant: tenant.clone(),
            reserved_gib,
            now_id: None,
        })
    }

    /// [`reserve`](Self::reserve) against free memory: `read` is called
    /// under this tracker's lock for the box's memory now and what this
    /// process uses now (anonymous memory, GiB, when known). What the live
    /// reservations made here hold is taken off its `MemAvailable` first,
    /// so concurrent calls cannot each fit into the same free memory, but
    /// only until a stage's memory shows up (M6): while one reservation is
    /// live, what this process (its `RssAnon`, not the box's: the desktop's
    /// memory never counts) has grown by since it was made, at most its own
    /// size, is in `MemAvailable` already and is not counted twice. With
    /// several live, growth cannot be told apart and every one counts
    /// whole; so does one left after others ended (what they grew by may be
    /// kept) and a stage whose memory is elsewhere (a child process).
    pub fn reserve_now(
        &self,
        read: impl FnOnce() -> (ResourceSnapshot, Option<f64>),
        footprint: &Footprint,
        floor_gib: f64,
        tenant: &Tenant,
        fraction: f64,
    ) -> Result<TenantQuotaReservation> {
        let mut now_gib = self
            .inner
            .now_gib
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (mut snapshot, used) = read();
        let counted = now_gib.counted(used);
        if snapshot.mem_total_gb > 0.0 {
            snapshot.mem_avail_gb = (snapshot.mem_avail_gb - counted).max(0.0);
        }
        let mut reservation = self.reserve(&snapshot, footprint, floor_gib, tenant, fraction)?;
        let id = now_gib.next;
        now_gib.next += 1;
        now_gib.live.insert(id, (reservation.reserved_gib, used));
        reservation.now_id = Some(id);
        Ok(reservation)
    }

    /// Current in-flight reservation for diagnostics/tests.
    pub fn in_flight_gib(&self, tenant: &Tenant) -> f64 {
        self.inner
            .in_flight_gib
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(tenant)
            .copied()
            .unwrap_or(0.0)
    }
}

/// Whole-job tenant RAM reservation. Drop is the release operation.
#[derive(Debug)]
pub struct TenantQuotaReservation {
    inner: Arc<TrackerInner>,
    tenant: Tenant,
    reserved_gib: f64,
    /// Its id among the live [`TenantQuotaTracker::reserve_now`]
    /// reservations, when it is one.
    now_id: Option<u64>,
}

impl Drop for TenantQuotaReservation {
    fn drop(&mut self) {
        if let Some(id) = self.now_id {
            let mut now = self
                .inner
                .now_gib
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            now.live.remove(&id);
            // What this process grew by while others were live may be
            // theirs, kept by the allocator after they ended: a reservation
            // left alone is never credited with it. Its base is unknown, so
            // it counts whole.
            if now.live.len() == 1 {
                for (_, base) in now.live.values_mut() {
                    *base = None;
                }
            }
        }
        let mut state = self
            .inner
            .in_flight_gib
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(current) = state.get_mut(&self.tenant) else {
            tracing::error!(
                tenant = %self.tenant,
                "tenant quota reservation released without matching accounting entry"
            );
            return;
        };
        *current = (*current - self.reserved_gib).max(0.0);
        if *current <= f64::EPSILON {
            state.remove(&self.tenant);
        }
    }
}

/// Shared accountant used by CLI launches in this process. Injectable
/// [`TenantQuotaTracker`] instances keep tests and embedders hermetic.
pub fn process_tracker() -> &'static TenantQuotaTracker {
    static TRACKER: OnceLock<TenantQuotaTracker> = OnceLock::new();
    TRACKER.get_or_init(TenantQuotaTracker::new)
}

/// The snapshot a launch admits against.
///
/// Production probes the live machine. Under `cfg(test)` it is a FIXED
/// snapshot, because a unit test must not depend on how much RAM the host
/// happens to have free at that instant. Two `cli::partition` backfill tests
/// drove real admission and failed on CI with "effective RAM ceiling 0.101 GiB
/// ... is below the executor's 1 GiB accounting quantum" — the broker was
/// right, the runner genuinely had ~100 MiB free mid-suite, and the tests were
/// asserting on partition orchestration rather than on admission at all.
///
/// Since P14 (2026-12-26) neither launch-wide gate reads the free RAM of
/// this snapshot; worker and batch tuning still do. The refusal path is
/// tested with hand-built snapshots in this module's own tests. A sibling partition test already injects a
/// fixed snapshot via `from_snapshot_for_test` for the same reason; this
/// extends that idiom to the tests that go through the CLI entry point and
/// therefore cannot pass one in.
///
/// A test that is about the RAM readings themselves queues them on its own
/// thread with [`queue_launch_snapshots_for_test`]: each call takes the next,
/// then the fixed one again.
pub(crate) fn launch_snapshot() -> ResourceSnapshot {
    #[cfg(test)]
    {
        QUEUED_LAUNCH_SNAPSHOTS
            .with(|queued| queued.borrow_mut().pop_front())
            .unwrap_or(ResourceSnapshot {
                mem_total_gb: 64.0,
                mem_avail_gb: 32.0,
                ..Default::default()
            })
    }
    #[cfg(not(test))]
    {
        ResourceSnapshot::probe()
    }
}

#[cfg(test)]
thread_local! {
    static QUEUED_LAUNCH_SNAPSHOTS: std::cell::RefCell<std::collections::VecDeque<ResourceSnapshot>> =
        const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Queue readings for [`launch_snapshot`] on this thread (a current-thread
/// `#[tokio::test]` runs its launch there), replacing any left over, and
/// return a handle that says how many are left and clears them when dropped.
#[cfg(test)]
pub(crate) fn queue_launch_snapshots_for_test(
    readings: impl IntoIterator<Item = ResourceSnapshot>,
) -> QueuedLaunchSnapshots {
    QUEUED_LAUNCH_SNAPSHOTS.with(|queued| {
        let mut queued = queued.borrow_mut();
        queued.clear();
        queued.extend(readings);
    });
    QueuedLaunchSnapshots(std::marker::PhantomData)
}

/// The readings [`queue_launch_snapshots_for_test`] queued. Not `Send`: the
/// queue belongs to the thread that made it.
#[cfg(test)]
pub(crate) struct QueuedLaunchSnapshots(std::marker::PhantomData<*const ()>);

#[cfg(test)]
impl QueuedLaunchSnapshots {
    /// Readings not yet taken.
    pub(crate) fn left(&self) -> usize {
        QUEUED_LAUNCH_SNAPSHOTS.with(|queued| queued.borrow().len())
    }
}

#[cfg(test)]
impl Drop for QueuedLaunchSnapshots {
    fn drop(&mut self) {
        QUEUED_LAUNCH_SNAPSHOTS.with(|queued| queued.borrow_mut().clear());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(total: f64, available: f64) -> ResourceSnapshot {
        ResourceSnapshot {
            mem_total_gb: total,
            mem_avail_gb: available,
            ..ResourceSnapshot::default()
        }
    }

    #[test]
    fn executor_budget_is_the_tenant_share_of_the_box_less_the_reserve() {
        let tenant = Tenant::parse("research/dev").unwrap();
        let half = TenantAdmission::from_snapshot(tenant.clone(), 0.5, snap(32.0, 32.0))
            .with_reserve_gib(6.0);
        assert_eq!(half.executor_budget_gib().unwrap(), Some(13));
        // The default reserve is 2 GiB.
        let whole = TenantAdmission::from_snapshot(tenant.clone(), 1.0, snap(64.0, 64.0));
        assert_eq!(whole.reserve_gib(), 2.0);
        assert_eq!(whole.executor_budget_gib().unwrap(), Some(62));

        let sub_gib = TenantAdmission::from_snapshot(tenant.clone(), 0.25, snap(8.0, 8.0))
            .with_reserve_gib(6.0);
        assert!(sub_gib.executor_budget_gib().is_err());

        let probe_miss_full =
            TenantAdmission::from_snapshot(tenant.clone(), 1.0, ResourceSnapshot::default());
        assert_eq!(probe_miss_full.executor_budget_gib().unwrap(), None);
        let probe_miss_fractional =
            TenantAdmission::from_snapshot(tenant, 0.5, ResourceSnapshot::default());
        assert!(probe_miss_fractional.executor_budget_gib().is_err());
    }

    /// The trace13 bakeoff (2026-12-20): `blut run --wait 2h` of a plan whose
    /// largest node declares ram=8G, launched while the box had 1.4G free,
    /// failed with exit 1 on "effective RAM ceiling 0.000 GiB"; p11 to p13
    /// failed the same way with MemAvailable 1.5G. P14 (2026-12-26): the
    /// launch-wide gates never read the free RAM, so a busy box neither
    /// refuses nor shrinks a launch; only a footprint the box less the
    /// reserve can never hold is refused, with a message that says so.
    #[test]
    fn the_launch_wide_gates_do_not_read_free_ram() {
        for available in [0.0, 1.4, 1.5, 62.5] {
            let busy =
                TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(62.5, available));
            assert_eq!(
                busy.executor_budget_gib().unwrap(),
                Some(60),
                "{available}G free"
            );
            let fp = Footprint {
                ram_bytes: 8 * GIB,
                vram_mib: 0,
            };
            let reservation = busy.reserve(&fp).expect("8G fits the box less the reserve");
            drop(reservation);
        }
        // The tenant's share still bounds the budget.
        let half = TenantAdmission::from_snapshot(Tenant::default(), 0.5, snap(62.5, 1.5))
            .with_reserve_gib(6.5);
        assert_eq!(half.executor_budget_gib().unwrap(), Some(28));
        // Never fits: refused at once, naming the reserve.
        let admission = TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(62.5, 62.5));
        let too_big = Footprint {
            ram_bytes: 61 * GIB,
            vram_mib: 0,
        };
        let err = admission.reserve(&too_big).unwrap_err().to_string();
        assert!(err.contains("exceeds box capacity"), "{err}");
        assert!(err.contains("reserve"), "{err}");
        // A box too small for the 1 GiB quantum is refused.
        let tiny = TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(2.5, 2.5));
        assert!(tiny.executor_budget_gib().is_err());
    }

    /// Work that cannot wait and whose memory no ledger admitted (a remote
    /// peer's stage on a mesh worker) is checked against what is free now.
    #[test]
    fn reserving_now_reads_free_ram() {
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let busy = TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(62.5, 6.0));
        let err = busy.reserve_now(&fp).unwrap_err().to_string();
        assert!(err.contains("8.0G"), "{err}");
        let idle = TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(62.5, 40.0));
        drop(idle.reserve_now(&fp).expect("8G of 40G free fits"));
    }

    /// Two stages arriving together, each fitting the free memory alone but
    /// not both: the second is refused, from one reading or from two.
    #[test]
    fn concurrent_reservations_now_do_not_share_the_same_free_memory() {
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let tenant = Tenant::default();
        // 12G free less a 2G reserve holds one 8G stage, not two.
        let tracker = TenantQuotaTracker::new();
        let first = tracker
            .reserve_now(|| (snap(62.5, 12.0), None), &fp, 2.0, &tenant, 1.0)
            .expect("one fits");
        let err = tracker
            .reserve_now(|| (snap(62.5, 12.0), None), &fp, 2.0, &tenant, 1.0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("8.0G"), "{err}");
        drop(first);
        drop(
            tracker
                .reserve_now(|| (snap(62.5, 12.0), None), &fp, 2.0, &tenant, 1.0)
                .expect("free again once the first ends"),
        );
        // On threads, released together: exactly one is admitted.
        let tracker = TenantQuotaTracker::new();
        let gate = std::sync::Barrier::new(2);
        let admitted = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        tracker.reserve_now(|| (snap(62.5, 12.0), None), &fp, 2.0, &tenant, 1.0)
                    })
                })
                .collect();
            runs.into_iter()
                .map(|r| r.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(admitted.iter().filter(|r| r.is_ok()).count(), 1);
    }

    /// M6: a live reservation is counted against free memory only until its
    /// stage's memory shows up in this process; then `MemAvailable` already
    /// counts it.
    #[test]
    fn a_reservation_is_counted_until_its_memory_shows_up() {
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let tenant = Tenant::default();
        let tracker = TenantQuotaTracker::new();
        let first = tracker
            .reserve_now(|| (snap(62.5, 24.0), Some(1.0)), &fp, 2.0, &tenant, 1.0)
            .expect("one fits");
        // 16G free: the first stage has not touched its 8G, so 16 - 8 - 2
        // leaves 6G, too little.
        assert!(
            tracker
                .reserve_now(|| (snap(62.5, 16.0), Some(1.0)), &fp, 2.0, &tenant, 1.0)
                .is_err()
        );
        // It has: the process grew by 8G, which MemAvailable shows already.
        let second = tracker
            .reserve_now(|| (snap(62.5, 16.0), Some(9.0)), &fp, 2.0, &tenant, 1.0)
            .expect("the first stage's memory is not counted twice");
        // Unknown use: every live reservation counts whole.
        assert!(
            tracker
                .reserve_now(|| (snap(62.5, 20.0), None), &fp, 2.0, &tenant, 1.0)
                .is_err()
        );
        drop((first, second));
        // All released: a fresh base.
        drop(
            tracker
                .reserve_now(|| (snap(62.5, 12.0), Some(30.0)), &fp, 2.0, &tenant, 1.0)
                .expect("nothing live"),
        );
    }

    /// M6: growth of this process is credited only to the one reservation
    /// it can belong to. With two live it cannot be told apart (a stage's,
    /// or something else's in this process), so both count whole; one left
    /// after the other ended is not credited with what grew meanwhile,
    /// which the allocator may keep.
    #[test]
    fn growth_is_credited_only_to_a_reservation_it_can_belong_to() {
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let tenant = Tenant::default();
        let tracker = TenantQuotaTracker::new();
        let at = |avail: f64, used: f64| move || (snap(62.5, avail), Some(used));
        let a = tracker
            .reserve_now(at(40.0, 1.0), &fp, 2.0, &tenant, 1.0)
            .expect("fits");
        let b = tracker
            .reserve_now(at(40.0, 1.0), &fp, 2.0, &tenant, 1.0)
            .expect("40 - 8 - 2 fits");
        // Grown 10G with two live: 22 - 16 - 2 leaves 4G, too little.
        assert!(
            tracker
                .reserve_now(at(22.0, 11.0), &fp, 2.0, &tenant, 1.0)
                .is_err(),
            "growth with several live is credited to none"
        );
        drop(b);
        // `a` alone, the growth seen while `b` was live not its: 17 - 8 - 2.
        assert!(
            tracker
                .reserve_now(at(17.0, 11.0), &fp, 2.0, &tenant, 1.0)
                .is_err(),
            "a reservation left alone is not credited with others' growth"
        );
        drop(a);
        // One live from the start: its own growth, at most its size.
        let c = tracker
            .reserve_now(at(40.0, 1.0), &fp, 2.0, &tenant, 1.0)
            .expect("fits");
        drop(
            tracker
                .reserve_now(at(11.0, 21.0), &fp, 2.0, &tenant, 1.0)
                .expect("its memory shows up: 11 - 0 - 2 fits"),
        );
        assert!(
            tracker
                .reserve_now(at(17.0, 1.0), &fp, 2.0, &tenant, 1.0)
                .is_err(),
            "not yet grown: counted whole"
        );
        drop(c);
    }

    #[test]
    fn queued_launch_snapshots_are_taken_in_order_then_the_fixed_one() {
        let fixed = launch_snapshot();
        {
            let queued = queue_launch_snapshots_for_test([snap(62.5, 1.5), snap(62.5, 20.0)]);
            assert_eq!(queued.left(), 2);
            assert_eq!(launch_snapshot(), snap(62.5, 1.5));
            assert_eq!(launch_snapshot(), snap(62.5, 20.0));
            assert_eq!(queued.left(), 0);
            assert_eq!(launch_snapshot(), fixed);
            let _again = queue_launch_snapshots_for_test([snap(1.0, 1.0)]);
        }
        assert_eq!(
            launch_snapshot(),
            fixed,
            "dropping the handle clears the queue"
        );
    }
}
