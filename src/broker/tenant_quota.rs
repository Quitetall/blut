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

/// Whether the box's free RAM right now (`MemAvailable`) gates a launch.
///
/// The owner's decision of 2026-12-19 (docs/HOST_SCHEDULING.md, "admission
/// does not limit by default"): on the host queue, a class whose
/// `[queue.admission] ram` is off (the default) is not held or refused for
/// RAM; the kernel and the class's cgroup limits share memory, as they do
/// for the wrappers. The launch-wide gates then compare a footprint with the
/// box itself, never with what other jobs happen to use at that instant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LiveRam {
    /// The free RAM gates: [`TenantAdmission::executor_budget_gib`] is at
    /// most `MemAvailable` less the floor, and [`TenantAdmission::reserve`]
    /// refuses a footprint that would leave less than the floor free. The
    /// slice-1 contract (ADR 0046), kept without `broker.toml`, and on the
    /// host queue for a class that gates `ram`.
    #[default]
    Gate,
    /// The free RAM does not gate: the executor's budget is the tenant's
    /// share of the box (`MemTotal` less the floor), and only a footprint the
    /// box could never hold is refused. The host queue, for a class whose
    /// `ram` is not gated.
    Shared,
}

/// Prepared tenant admission for one launch path: validated configured share +
/// one coherent resource snapshot. Recipe, HPO, and resume all use this seam so
/// policy resolution, semaphore sizing, and reservation cannot drift apart.
#[derive(Debug)]
pub struct TenantAdmission {
    tenant: Tenant,
    fraction: f64,
    snapshot: ResourceSnapshot,
    live: LiveRam,
}

impl TenantAdmission {
    /// Probe the box and gate on its free RAM ([`LiveRam::Gate`]).
    pub fn prepare(tenant: Tenant) -> Result<Self> {
        Self::prepare_from(tenant, LiveRam::Gate, launch_snapshot())
    }

    /// Admission against `snapshot`, the one reading the launch has already
    /// taken (a hold on free RAM ends on one), with `live` deciding whether
    /// its free RAM gates. A second probe here could refuse what the hold
    /// just admitted.
    pub fn prepare_from(tenant: Tenant, live: LiveRam, snapshot: ResourceSnapshot) -> Result<Self> {
        let policy = crate::config::tenants::TenantQuotaPolicy::load()?;
        let fraction = policy.fraction_for(&tenant)?;
        Ok(Self::from_snapshot(tenant, fraction, snapshot).with_live(live))
    }

    fn from_snapshot(tenant: Tenant, fraction: f64, snapshot: ResourceSnapshot) -> Self {
        Self {
            tenant,
            fraction,
            snapshot,
            live: LiveRam::Gate,
        }
    }

    fn with_live(mut self, live: LiveRam) -> Self {
        self.live = live;
        self
    }

    /// Whether this launch's free-RAM reading gates it.
    pub fn live_ram(&self) -> LiveRam {
        self.live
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

    /// Executor semaphore capacity for this tenant from the one launch
    /// snapshot. Under [`LiveRam::Gate`] the bound is the smaller of the
    /// tenant's total-RAM slice and currently available RAM after the OS
    /// floor; this prevents concurrent stages/cells selected from the same
    /// snapshot from each independently consuming the full live-free
    /// envelope. Under [`LiveRam::Shared`] it is the tenant's slice alone:
    /// the job's own budget, not what the box has free at this instant.
    ///
    /// `None` preserves historical single-tenant behavior when the platform
    /// cannot probe MemTotal. A fractional policy cannot be enforced without
    /// capacity data and is refused.
    pub fn executor_budget_gib(&self, floor_gib: f64) -> Result<Option<u32>> {
        if self.snapshot.mem_total_gb <= 0.0 {
            if self.fraction == 1.0 {
                return Ok(None);
            }
            return Err(TrainError::other(format!(
                "cannot enforce tenant '{}' fraction {:.6}: MemTotal probe unavailable",
                self.tenant, self.fraction
            )));
        }
        let tenant_ceiling =
            TenantQuotaTracker::ceiling_gib(&self.snapshot, floor_gib, self.fraction)?;
        let live_ceiling = match self.live {
            LiveRam::Shared => tenant_ceiling,
            LiveRam::Gate
                if self.snapshot.mem_avail_gb.is_finite() && self.snapshot.mem_avail_gb > 0.0 =>
            {
                (self.snapshot.mem_avail_gb - floor_gib).max(0.0)
            }
            LiveRam::Gate => 0.0,
        };
        let ceiling = tenant_ceiling.min(live_ceiling);
        if ceiling < 1.0 {
            return Err(TrainError::other(format!(
                "tenant '{}' effective RAM ceiling {ceiling:.3} GiB (tenant {tenant_ceiling:.3} GiB, live {live_ceiling:.3} GiB) is below the executor's 1 GiB accounting quantum",
                self.tenant,
            )));
        }
        Ok(Some(ceiling.floor() as u32))
    }

    /// Reserve `footprint` for the whole job: the box check, then the
    /// tenant's in-flight ceiling. Under [`LiveRam::Shared`] the box check is
    /// against the box as if idle (`MemAvailable` read as `MemTotal`), so it
    /// refuses only a footprint larger than the box less the floor.
    pub fn reserve(&self, footprint: &Footprint, floor_gib: f64) -> Result<TenantQuotaReservation> {
        let idle;
        let snapshot = match self.live {
            LiveRam::Gate => &self.snapshot,
            LiveRam::Shared => {
                idle = ResourceSnapshot {
                    mem_avail_gb: self.snapshot.mem_total_gb,
                    ..self.snapshot.clone()
                };
                &idle
            }
        };
        process_tracker().reserve(snapshot, footprint, floor_gib, &self.tenant, self.fraction)
    }
}

/// The hold a launch waits on while the box's free RAM, right now, is too
/// low for the launch-wide gates: [`TenantAdmission::executor_budget_gib`]
/// (at least the executor's 1 GiB quantum above `floor_gib`) and the box
/// check in [`TenantAdmission::reserve`] (`need_gib` above `floor_gib`).
///
/// Only the momentary shortage is a hold. `None` when the probe missed, or
/// when the footprint can never fit this box: those keep their immediate
/// refusal in the gates themselves, because no amount of waiting admits them.
pub fn live_headroom_hold(
    snapshot: &ResourceSnapshot,
    need_gib: f64,
    floor_gib: f64,
) -> Option<blut_types::admission::HoldReason> {
    if snapshot.mem_total_gb <= 0.0 || !snapshot.mem_avail_gb.is_finite() {
        return None;
    }
    if need_gib > snapshot.mem_total_gb - floor_gib {
        return None;
    }
    let want = need_gib.max(1.0) + floor_gib;
    if snapshot.mem_avail_gb >= want {
        return None;
    }
    Some(
        blut_types::admission::HoldReason::new(
            "free_ram",
            blut_types::admission::HoldKind::Ambient,
        )
        .with_resource("ram")
        .with_current(snapshot.mem_avail_gb)
        .with_limit(">=", want)
        .with_unit("G")
        .with_numbers(blut_types::admission::HoldNumbers::Sensor)
        .with_reason(format!(
            "{:.1}G free; the launch needs {:.1}G above the {floor_gib:.0}G floor",
            snapshot.mem_avail_gb,
            need_gib.max(1.0)
        )),
    )
}

/// Wait, re-probing every `poll`, until [`live_headroom_hold`] clears.
/// `wait` bounds it (`None` waits without limit, zero probes once); on expiry
/// the time waited and the last hold come back, for the caller to report as
/// not admitted. A launch that only ever refused here used to fail outright
/// with exit 1, though it had asked to wait (`blut run --wait`).
///
/// [`wait_for_live_headroom_reading`] also returns the reading that cleared
/// the hold, which a launch admits against.
pub async fn wait_for_live_headroom(
    need_gib: f64,
    floor_gib: f64,
    wait: Option<std::time::Duration>,
    poll: std::time::Duration,
    probe: impl FnMut() -> ResourceSnapshot,
) -> std::result::Result<(), Box<(std::time::Duration, blut_types::admission::HoldReason)>> {
    wait_for_live_headroom_reading(need_gib, floor_gib, wait, poll, probe)
        .await
        .map(|_reading| ())
}

/// [`wait_for_live_headroom`], returning the reading that cleared the hold,
/// for the gates to admit against ([`TenantAdmission::prepare_from`]): a
/// second probe could refuse what the hold just let through.
pub async fn wait_for_live_headroom_reading(
    need_gib: f64,
    floor_gib: f64,
    wait: Option<std::time::Duration>,
    poll: std::time::Duration,
    mut probe: impl FnMut() -> ResourceSnapshot,
) -> std::result::Result<
    ResourceSnapshot,
    Box<(std::time::Duration, blut_types::admission::HoldReason)>,
> {
    let started = std::time::Instant::now();
    loop {
        let snapshot = probe();
        let Some(hold) = live_headroom_hold(&snapshot, need_gib, floor_gib) else {
            return Ok(snapshot);
        };
        let waited = started.elapsed();
        let left = wait.map(|w| w.saturating_sub(waited));
        if left == Some(std::time::Duration::ZERO) {
            return Err(Box::new((waited, hold)));
        }
        tokio::time::sleep(left.map_or(poll, |l| l.min(poll))).await;
    }
}

#[derive(Debug, Default)]
struct TrackerInner {
    in_flight_gib: Mutex<HashMap<Tenant, f64>>,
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
        })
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
}

impl Drop for TenantQuotaReservation {
    fn drop(&mut self) {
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
/// This removes NO coverage. The refusal path is tested deliberately and
/// explicitly, with hand-built snapshots, in this module's own tests
/// (`live_sub_gib.executor_budget_gib(..).is_err()`), which is where a
/// low-memory assertion belongs. A sibling partition test already injects a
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
    fn executor_budget_is_exactly_bounded_or_refused_when_unrepresentable() {
        let tenant = Tenant::parse("research/dev").unwrap();
        let half = TenantAdmission::from_snapshot(tenant.clone(), 0.5, snap(32.0, 32.0));
        assert_eq!(half.executor_budget_gib(6.0).unwrap(), Some(13));

        let sub_gib = TenantAdmission::from_snapshot(tenant.clone(), 0.25, snap(8.0, 8.0));
        assert!(sub_gib.executor_budget_gib(6.0).is_err());

        let live_limited = TenantAdmission::from_snapshot(tenant.clone(), 1.0, snap(64.0, 10.0));
        assert_eq!(live_limited.executor_budget_gib(6.0).unwrap(), Some(4));
        let live_sub_gib = TenantAdmission::from_snapshot(tenant.clone(), 1.0, snap(64.0, 6.5));
        assert!(live_sub_gib.executor_budget_gib(6.0).is_err());

        let probe_miss_full =
            TenantAdmission::from_snapshot(tenant.clone(), 1.0, ResourceSnapshot::default());
        assert_eq!(probe_miss_full.executor_budget_gib(6.0).unwrap(), None);
        let probe_miss_fractional =
            TenantAdmission::from_snapshot(tenant, 0.5, ResourceSnapshot::default());
        assert!(probe_miss_fractional.executor_budget_gib(6.0).is_err());
    }

    /// The trace13 bakeoff (2026-12-20): `blut run --wait 2h` of a plan whose
    /// largest node declares ram=8G, launched while the box had 1.4G free,
    /// failed with exit 1 on "effective RAM ceiling 0.000 GiB". A momentary
    /// shortage is a hold; a footprint the box can never fit is not.
    #[test]
    fn only_a_momentary_ram_shortage_is_a_hold() {
        let busy = snap(62.5, 1.4);
        let hold = live_headroom_hold(&busy, 8.0, 6.0).expect("held while 1.4G free");
        assert_eq!(hold.rule, "free_ram");
        assert_eq!(hold.limit, Some(14.0));
        // AL-W1: the box's free RAM against the launch's own need and the
        // floor: both numbers are the host's own.
        assert_eq!(hold.numbers, blut_types::admission::HoldNumbers::Sensor);
        // The gates themselves refuse the same snapshot.
        let admission = TenantAdmission::from_snapshot(Tenant::default(), 1.0, busy);
        assert!(admission.executor_budget_gib(6.0).is_err());

        // Room for the footprint above the floor: no hold, and both gates admit.
        let free = snap(62.5, 14.0);
        assert!(live_headroom_hold(&free, 8.0, 6.0).is_none());
        let admission = TenantAdmission::from_snapshot(Tenant::default(), 1.0, free.clone());
        assert_eq!(admission.executor_budget_gib(6.0).unwrap(), Some(8));
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let tracker = TenantQuotaTracker::new();
        assert!(
            tracker
                .reserve(&free, &fp, 6.0, &Tenant::default(), 1.0)
                .is_ok()
        );

        // A tiny footprint still needs the executor's 1 GiB quantum.
        assert!(live_headroom_hold(&snap(62.5, 6.5), 0.0, 6.0).is_some());
        // Never fits, or nothing measured: the gates refuse or admit at once.
        assert!(live_headroom_hold(&snap(16.0, 1.0), 12.0, 6.0).is_none());
        assert!(live_headroom_hold(&ResourceSnapshot::default(), 8.0, 6.0).is_none());
    }

    #[tokio::test]
    async fn a_launch_waits_for_free_ram_and_gives_up_at_its_wait() {
        let poll = std::time::Duration::from_millis(1);
        let mut readings = vec![snap(62.5, 1.4), snap(62.5, 3.0), snap(62.5, 20.0)].into_iter();
        let mut probes = 0;
        let admitted = wait_for_live_headroom_reading(8.0, 6.0, None, poll, || {
            probes += 1;
            readings.next().expect("probed past the free reading")
        })
        .await
        .expect("admitted once RAM is free");
        assert_eq!(probes, 3);
        assert_eq!(
            admitted,
            snap(62.5, 20.0),
            "the reading that cleared the hold"
        );

        let (_, hold) =
            *wait_for_live_headroom(8.0, 6.0, Some(std::time::Duration::ZERO), poll, || {
                snap(62.5, 1.4)
            })
            .await
            .expect_err("--wait 0 asks once");
        assert_eq!(hold.current, Some(1.4));

        let (waited, _) = *wait_for_live_headroom(
            8.0,
            6.0,
            Some(std::time::Duration::from_millis(20)),
            poll,
            || snap(62.5, 1.4),
        )
        .await
        .expect_err("still short when the wait ends");
        assert!(waited >= std::time::Duration::from_millis(20));
    }

    /// The trace13 bakeoff (2026-12-20), p11 to p13: on the host queue with no
    /// `[queue.admission]` (ram not gated, the owner's default of 2026-12-19),
    /// a launch arriving while earlier jobs held the box (MemAvailable 1.5G,
    /// so "live 0.000 GiB" after the 6G floor) was refused for RAM. Under
    /// [`LiveRam::Shared`] neither launch-wide gate reads the free RAM: the
    /// budget is the tenant's share and only a footprint the box can never
    /// hold is refused.
    #[test]
    fn a_shared_launch_is_not_gated_on_free_ram() {
        let busy = snap(62.5, 1.5);
        let gated = TenantAdmission::from_snapshot(Tenant::default(), 1.0, busy.clone());
        let err = gated.executor_budget_gib(6.0).unwrap_err().to_string();
        assert!(err.contains("live 0.000 GiB"), "{err}");

        let shared = TenantAdmission::from_snapshot(Tenant::default(), 1.0, busy.clone())
            .with_live(LiveRam::Shared);
        assert_eq!(shared.live_ram(), LiveRam::Shared);
        assert_eq!(shared.executor_budget_gib(6.0).unwrap(), Some(56));
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        let reservation = shared.reserve(&fp, 6.0).expect("8G fits the box");
        assert!(gated.reserve(&fp, 6.0).is_err(), "the gate still refuses");
        drop(reservation);

        // The tenant's share still bounds the budget, and a footprint beyond
        // the box less the floor is still refused at once.
        let half = TenantAdmission::from_snapshot(Tenant::default(), 0.5, busy.clone())
            .with_live(LiveRam::Shared);
        assert_eq!(half.executor_budget_gib(6.0).unwrap(), Some(28));
        let too_big = Footprint {
            ram_bytes: 60 * GIB,
            vram_mib: 0,
        };
        let err = shared.reserve(&too_big, 6.0).unwrap_err().to_string();
        assert!(err.contains("exceeds box capacity"), "{err}");
        // A box too small for the 1 GiB quantum is refused either way.
        let tiny = TenantAdmission::from_snapshot(Tenant::default(), 1.0, snap(6.5, 6.5))
            .with_live(LiveRam::Shared);
        assert!(tiny.executor_budget_gib(6.0).is_err());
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
