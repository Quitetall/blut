// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host admission ledger (#138, P138-ledger): leases and tickets as files
//! plus flock under `paths::admission_state_dir()`, polled by each waiting
//! blut process. No daemon.
//!
//! Layout (docs/GENERAL_RUNNER.md, "Ledger"):
//!
//! ```text
//! <admission_state_dir>/
//!   ledger.lock                          flock, held only while deciding
//!   tickets/<enqueued_ms>-<job>-<node>.json   a waiting node
//!   tickets/<same>.lock                  flocked by the waiting process
//!   leases/<lease_id>.json               an admitted node
//!   leases/<lease_id>.lock               flocked by the admitted process
//!   events.jsonl                         admit, hold and release records
//! ```
//!
//! An entry is alive while its `.lock` is held, or while a systemd unit
//! recorded for its node still runs for its job
//! ([`crate::jobs::live_systemd_units_for_node`]): a driver killed with
//! SIGKILL keeps its lease while the unit it started runs. Dead entries of the
//! current boot are collected by the next decision; entries of an earlier boot
//! are kept for recovery and never count.
//!
//! A GPU lease locks the devices it grants (`scheduler-gpu-<i>.lock`) and, by
//! default (`[queue] legacy_gpu_lock`), shares the box-wide `scheduler.lock`
//! between every live ledger GPU lease on the host under the holder name
//! `blut-ledger`, so a blut that predates the ledger sees the GPU held. The
//! lock is pid-based: the first process takes it, the last one releases it,
//! and a process that ends while another still holds a GPU lease hands it to
//! that process.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use blut_types::admission::{HoldKind, HoldNumbers, HoldReason, NodeResources, ResourceNeeds};
use blut_types::queue::{PoolUsage, QueueEntry, QueueEntryState};

use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::{PoolsConfig, QueueConfig};
use crate::error::{Result, TrainError};
use crate::fslock;
use crate::scheduler_lock::{self, LockKind};

use super::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use super::mem_admit::LiveMemory;
use super::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};

mod entry;
mod lease;
mod legacy;
mod lock;

pub(crate) use self::entry::append_event;
use self::entry::{
    Entry, engine_id, file_safe, io_error, lock_file_of, now_ms, p80_of, read_entries,
    remove_entry_files, stem, try_lock_file, write_json_atomic,
};
pub(crate) use self::lease::LeaseRelease;
use self::lease::{LeaseGuard, record_file_event};
use self::legacy::{LegacyPool, acquire_box_share};
use self::lock::Scan;
pub(crate) use self::lock::{lock_ledger, try_lock_ledger, with_ledger_lock};

const LEDGER_LOCK: &str = "ledger.lock";
const TICKETS: &str = "tickets";
const LEASES: &str = "leases";
const EVENTS: &str = "events.jsonl";
/// `events.jsonl` moves to `events.jsonl.1` once it reaches this size.
const EVENTS_ROTATE_BYTES: u64 = 8 << 20;
const TICKET_SCHEMA: &str = "blut.ledger.ticket/v1";
const LEASE_SCHEMA: &str = "blut.ledger.lease/v1";
/// The holder name of the box-wide `scheduler.lock` while ledger GPU leases
/// share it.
pub(crate) const BOX_HOLDER: &str = "blut-ledger";
/// The reason of the hold a pre-ledger holder of `scheduler.lock` causes.
const PRE_LEDGER: &str = "held by a pre-ledger blut (scheduler.lock)";
const LAYER: &str = "ledger";

/// The external holds this ledger makes itself, afresh on every poll: the
/// participation envelope's (`presence.*`) and `--after`'s (`after:<job>`).
fn is_own_external(kind: HoldKind) -> bool {
    matches!(kind, HoldKind::Presence | HoldKind::Dependency)
}

/// The ledger layer for this host: `Some` exactly when `broker.toml` exists.
pub fn admission(cfg: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    cfg.source.as_ref()?;
    Some(Arc::new(Ledger::new(cfg)))
}

/// Every live entry in the host ledger: waiting tickets in queue order, then
/// leases by admission time. A read-only scan: nothing is collected or
/// locked for longer than a liveness probe.
pub fn queue_entries() -> Result<Vec<QueueEntry>> {
    let dir = crate::paths::locate_admission_state_dir()?;
    let cfg = crate::config::broker::load()?;
    let policy =
        Policy::from_config(&cfg.queue).map_err(|e| TrainError::other(format!("[queue]: {e}")))?;
    let boot = crate::host_identity::boot_id();
    let scan = Scan::read(&dir, boot.as_deref());
    let now = now_ms();
    let waiting: Vec<Waiting> = scan.tickets.iter().map(|(p, e)| e.waiting(p)).collect();
    // The order the next decision would see, read-only: no ledger.lock, no
    // capacity probe (ordering never reads the capacity).
    let leases: Vec<LeaseView> = scan.leases.iter().map(|(_, e)| e.lease_view()).collect();
    let fair = super::fair_share::usage(&dir, cfg.queue.fair_share(), &leases, now);
    let capacity = ResourceNeeds::new();
    let ctx = OrderCtx {
        capacity: &capacity,
        leases: &leases,
        waiting: &waiting,
        fair: &fair,
        now_ms: now,
    };
    let mut out = Vec::new();
    for ticket in queue_policy::queue_order(&ctx, &policy) {
        if let Some((_, entry)) = scan.tickets.iter().find(|(p, _)| stem(p) == ticket.id) {
            out.push(entry.to_queue_entry(QueueEntryState::Waiting));
        }
    }
    let mut leases: Vec<&Entry> = scan.leases.iter().map(|(_, e)| e).collect();
    leases.sort_by_key(|e| (e.admitted_ms.unwrap_or(0), e.lease_id.clone()));
    out.extend(
        leases
            .into_iter()
            .map(|e| e.to_queue_entry(QueueEntryState::Leased)),
    );
    Ok(out)
}

/// Use of every configured pool: slots held by live ledger leases, and slot
/// files of legacy `heavy` holders outside the ledger. A read-only scan.
pub fn pool_usage() -> Result<Vec<PoolUsage>> {
    let cfg = crate::config::broker::load()?;
    if cfg.pools.is_empty() {
        return Ok(Vec::new());
    }
    let dir = crate::paths::locate_admission_state_dir()?;
    let boot = crate::host_identity::boot_id();
    let scan = Scan::read(&dir, boot.as_deref());
    let mut out = Vec::new();
    for (name, pool) in cfg.pools.iter() {
        let mut usage = PoolUsage::new(name, pool.slots);
        usage.used = scan
            .leases
            .iter()
            .map(|(_, e)| e.needs.pools.get(name).copied().unwrap_or(0))
            .fold(0u32, u32::saturating_add);
        if let Ok(Some(legacy)) = LegacyPool::of(name, pool) {
            usage.legacy_used = legacy.held_outside(&scan.leases);
        }
        out.push(usage);
    }
    Ok(out)
}

/// One entry `blut queue gc` removed (or would remove).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct GcEntry {
    /// `ticket` or `lease`.
    pub(crate) kind: &'static str,
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) stage: String,
}

/// What `blut queue gc` found.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct GcReport {
    /// Dead entries of this boot, removed unless it was a dry run.
    pub(crate) dead: Vec<GcEntry>,
    /// Entries of an earlier boot, kept for recovery.
    pub(crate) previous_boot: usize,
    /// Live entries.
    pub(crate) live: usize,
}

/// Collect the ledger's dead entries (all of them on a dry run: none are
/// removed). Entries of an earlier boot are kept.
pub(crate) fn gc(dry_run: bool) -> Result<GcReport> {
    let dir = crate::paths::admission_state_dir()?;
    let _ledger = lock_ledger(&dir)?;
    let boot = crate::host_identity::boot_id();
    let scan = Scan::read(&dir, boot.as_deref());
    let dead = scan
        .dead
        .iter()
        .map(|(kind, _, e)| GcEntry {
            kind,
            job_id: e.job_id.clone(),
            node_idx: e.node_idx,
            stage: e.stage.clone(),
        })
        .collect();
    if !dry_run {
        scan.collect();
    }
    Ok(GcReport {
        dead,
        previous_boot: scan.previous_boot,
        live: scan.tickets.len() + scan.leases.len(),
    })
}

/// Whether an entry recorded in boot `entry` belongs to an earlier boot than
/// `current`. Unknown boots (no boot id on this platform) are never earlier.
pub(crate) fn is_previous_boot(entry: Option<&str>, current: Option<&str>) -> bool {
    matches!((entry, current), (Some(a), Some(b)) if a != b)
}

// ── The layer ──────────────────────────────────────────────────────────────

/// A filed ticket this process holds.
struct Ticket {
    json: PathBuf,
    _guard: fslock::Guard,
    entry: Entry,
    /// The ledger's hold rules last recorded, so `hold` events mark changes.
    last_rules: Vec<String>,
}

/// What the host can hand out: the capacity the policy checks, and the GPU
/// devices with their VRAM (MiB, `u64::MAX` when unknown).
struct HostCapacity {
    needs: ResourceNeeds,
    devices: Vec<(u32, u64)>,
    /// The RAM capacity is the probed total less the reserve, so what is in
    /// use outside BLUT counts against it (P14). With `[queue.capacity]
    /// ram` it is the owner's number, and nothing outside BLUT is read.
    ram_probed: bool,
}

impl HostCapacity {
    fn probe(queue: &QueueConfig, pools: &PoolsConfig) -> Self {
        let over = queue.capacity();
        // The GPUs need the full probe; RAM only `/proc/meminfo`.
        let snapshot = over
            .gpu
            .is_none()
            .then(super::probe::ResourceSnapshot::probe);
        let cpu_millis = over.cpu_millis.unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            u32::try_from(cores.saturating_mul(1000)).unwrap_or(u32::MAX)
        });
        let probed_total = match (&snapshot, over.ram_bytes) {
            (_, Some(_)) => 0,
            (Some(s), None) => (s.mem_total_gb * (1u64 << 30) as f64) as u64,
            (None, None) => super::probe::meminfo_text()
                .and_then(|text| super::mem_admit::parse_meminfo(&text))
                .map_or(0, |m| m.total),
        };
        let ram_bytes =
            super::mem_admit::ram_capacity(over.ram_bytes, probed_total, queue.admission().reserve);
        let devices: Vec<(u32, u64)> = match over.gpu {
            Some(n) => (0..n).map(|i| (i, u64::MAX)).collect(),
            None => snapshot
                .as_ref()
                .map(|s| {
                    s.gpus
                        .iter()
                        .map(|g| {
                            (
                                g.index,
                                if g.vram_total_mib == 0 {
                                    u64::MAX
                                } else {
                                    g.vram_total_mib
                                },
                            )
                        })
                        .collect()
                })
                .unwrap_or_default(),
        };
        let max_vram = devices.iter().map(|(_, v)| *v).max().unwrap_or(u64::MAX);
        let mut needs = ResourceNeeds::new()
            .with_cpu_millis(cpu_millis)
            .with_ram_bytes(ram_bytes)
            .with_gpu(devices.len() as u32, max_vram);
        for (name, pool) in pools.iter() {
            needs = needs.with_pool(name, pool.slots);
        }
        Self {
            needs,
            devices,
            ram_probed: over.ram_bytes.is_none(),
        }
    }
}

/// When and how a grant was decided.
#[derive(Debug, Clone, Copy)]
struct Admission {
    now: u64,
    /// Unheld tickets were ahead ([`Decision::Admit`]).
    backfilled: bool,
}

/// What a grant attempt produced.
enum Grant {
    Granted(Box<LeaseGuard>, NodeResources),
    Held(Vec<HoldReason>),
}

/// The ledger layer of one blut process.
struct Ledger {
    dir: std::result::Result<PathBuf, String>,
    /// The whole config, for the layers that read more than `[queue]`
    /// (presence).
    cfg: BrokerConfig,
    pools: PoolsConfig,
    queue: QueueConfig,
    capacity: OnceLock<HostCapacity>,
    tickets: Mutex<HashMap<(String, u32), Ticket>>,
}

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ledger")
            .field("dir", &self.dir)
            .field("pools", &self.pools)
            .field("queue", &self.queue)
            .finish_non_exhaustive()
    }
}

static LEASE_SEQ: AtomicU64 = AtomicU64::new(0);

impl Ledger {
    fn new(cfg: &BrokerConfig) -> Self {
        Self {
            dir: crate::paths::admission_state_dir().map_err(|e| e.to_string()),
            cfg: cfg.clone(),
            pools: cfg.pools.clone(),
            queue: cfg.queue.clone(),
            capacity: OnceLock::new(),
            tickets: Mutex::new(HashMap::new()),
        }
    }

    fn dir(&self) -> Result<PathBuf> {
        self.dir
            .clone()
            .map_err(|e| TrainError::other(format!("admission state dir: {e}")))
    }

    fn capacity(&self) -> &HostCapacity {
        self.capacity
            .get_or_init(|| HostCapacity::probe(&self.queue, &self.pools))
    }

    fn tickets(&self) -> std::sync::MutexGuard<'_, HashMap<(String, u32), Ticket>> {
        self.tickets.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The RAM memory admission bills node `q` (P14), and the step it is
    /// learned under: its declared `ram=` raised to its step's measured peak,
    /// else that peak, else `[queue.admission] default_ram`, an estimate at
    /// most the host's RAM capacity. The step is the node's own identity
    /// (`AdmissionQuery::step`); a node without one is billed its
    /// declaration or the default and learns nothing. With the footprint
    /// store lost (unreadable, no good copy) every bound is unknown, and a
    /// node is billed the whole capacity: it runs alone (fail closed, M5).
    /// `None` for a nested node: its parent's lease holds its RAM.
    fn ram_bill(&self, q: &AdmissionQuery) -> Option<(Option<String>, u64)> {
        if q.parent.is_some() {
            return None;
        }
        let capacity = self.capacity().needs.ram_bytes;
        let key = q
            .step
            .as_deref()
            .map(|node| super::mem_admit::step_key(q.meta.project.as_deref(), node));
        let store = super::footprint::FootprintStore::load();
        let measured = if store.health() == super::footprint::StoreHealth::Lost {
            Some(capacity)
        } else {
            key.as_deref()
                .and_then(|key| super::mem_admit::measured(&store, key))
        };
        Some((
            key,
            super::mem_admit::billed_ram(
                q.needs.ram_bytes,
                measured,
                self.queue.admission().default_ram,
                capacity,
            ),
        ))
    }

    /// What is in use now, for memory admission (P14) and the free-memory
    /// budget of a presence profile (P15): each lease of `views` (in
    /// `scan.leases` order) gets what its systemd units use, and the
    /// reading's `MemTotal` and what is in use outside the units
    /// (`MemTotal - MemAvailable` less their use) come back. `None` when
    /// `/proc/meminfo` cannot be read.
    fn live_memory(&self, views: &mut [LeaseView], scan: &Scan) -> Option<LiveMemory> {
        let info = super::mem_admit::read_meminfo(&scan.dir)?;
        let mut units_use = 0u64;
        if let Some(roots) = super::mem_admit::UnitRoots::host() {
            for (view, (_, entry)) in views.iter_mut().zip(&scan.leases) {
                if entry.parent.is_some() {
                    continue;
                }
                let units = crate::jobs::systemd_units_for_node(&entry.job_id, entry.node_idx)
                    .unwrap_or_default();
                let slice = crate::config::broker::pools::slice_for(&self.cfg, entry.class);
                if let Some(used) = super::mem_admit::unit_ram(&roots, slice.as_deref(), &units) {
                    view.ram_actual = Some(used);
                    units_use = units_use.saturating_add(used);
                }
            }
        }
        Some(LiveMemory {
            total: info.total,
            outside: info.used().saturating_sub(units_use),
        })
    }

    /// File a ticket for `q`, adopting one an earlier boot left for the same
    /// node so it keeps its place.
    fn file(&self, q: &AdmissionQuery) -> Result<()> {
        let key = (q.job_id.clone(), q.node_idx);
        if self.tickets().contains_key(&key) {
            return Ok(());
        }
        let dir = self.dir()?;
        let _ledger = lock_ledger(&dir)?;
        let tickets_dir = dir.join(TICKETS);
        std::fs::create_dir_all(&tickets_dir).map_err(|e| io_error(&tickets_dir, e))?;
        let boot = crate::host_identity::boot_id();
        for (json, old) in read_entries(&tickets_dir) {
            if old.job_id != q.job_id
                || old.node_idx != q.node_idx
                || !is_previous_boot(old.boot_id.as_deref(), boot.as_deref())
            {
                continue;
            }
            if let Some(guard) = try_lock_file(&lock_file_of(&json))? {
                let entry = Entry::ticket(q, old.enqueued_ms).with_ram_bill(self.ram_bill(q));
                write_json_atomic(&json, &entry)?;
                record_file_event(&dir, &json, &entry, true);
                self.tickets().insert(
                    key,
                    Ticket {
                        json,
                        _guard: guard,
                        entry,
                        last_rules: Vec::new(),
                    },
                );
                return Ok(());
            }
        }
        let mut at = now_ms();
        loop {
            let json = tickets_dir.join(format!(
                "{at:013}-{}-{}.json",
                file_safe(&q.job_id),
                q.node_idx
            ));
            if json.exists() || lock_file_of(&json).exists() {
                at += 1;
                continue;
            }
            let Some(guard) = try_lock_file(&lock_file_of(&json))? else {
                at += 1;
                continue;
            };
            let entry = Entry::ticket(q, at).with_ram_bill(self.ram_bill(q));
            write_json_atomic(&json, &entry)?;
            record_file_event(&dir, &json, &entry, false);
            self.tickets().insert(
                key,
                Ticket {
                    json,
                    _guard: guard,
                    entry,
                    last_rules: Vec::new(),
                },
            );
            return Ok(());
        }
    }

    fn try_admit_inner(&self, q: &AdmissionQuery, prior: &[HoldReason]) -> Result<HostVerdict> {
        if cfg!(not(any(unix, windows))) {
            return Ok(HostVerdict::Refuse(
                "host ledger: this platform has no file locks".into(),
            ));
        }
        let key = (q.job_id.clone(), q.node_idx);
        self.file(q)?;
        let dir = self.dir()?;
        let _ledger = lock_ledger(&dir)?;
        let boot = crate::host_identity::boot_id();
        let scan = Scan::read(&dir, boot.as_deref());
        scan.collect();
        let now = now_ms();
        let policy = match Policy::from_config(&self.queue) {
            Ok(policy) => policy,
            Err(refusal) => return Ok(HostVerdict::Refuse(format!("host ledger: {refusal}"))),
        };

        let mut tickets = self.tickets();
        let ticket = tickets
            .get_mut(&key)
            .ok_or_else(|| TrainError::other("host ledger: ticket vanished"))?;
        let filed = ticket.entry.waiting(&ticket.json);
        // A ticket a later generation superseded is withdrawn, and its job
        // ends cancelled: the superseder's `cancel_victims` may not have
        // reached it yet (#233). The cancel origin goes on record first, so
        // the job reads as superseded whichever side gets there first.
        if let Some(superseded) = super::supersede::superseded(&dir, &filed) {
            if let Some(ticket) = tickets.remove(&key) {
                remove_entry_files(&ticket.json);
            }
            let origin = blut_types::sched::CancelOrigin::supersede(superseded.by_job.clone());
            if let Err(e) = crate::cancel_origin::record(&q.job_id, &origin) {
                tracing::warn!(
                    "record that {} supersedes {}: {e}",
                    superseded.by_job,
                    q.job_id
                );
            }
            return Ok(HostVerdict::Cancel(format!(
                "host ledger: superseded: {}",
                superseded.why
            )));
        }
        let mut leases: Vec<LeaseView> = scan.leases.iter().map(|(_, e)| e.lease_view()).collect();
        let live = if filed.nested {
            None
        } else {
            self.live_memory(&mut leases, &scan)
        };
        // Only external holds keep a ticket in place without reserving: an
        // earlier layer's (ambient, paused), and this ledger's own presence
        // and dependency holds. The ledger makes its own afresh each poll and
        // reports them in its verdict, so they come back in `prior` and are
        // dropped from it: one never outlives what made it. Its capacity and
        // queue holds from the last poll do not hold either.
        let mut external: Vec<HoldReason> = prior
            .iter()
            .filter(|h| queue_policy::is_external_hold(h.kind) && !is_own_external(h.kind))
            .cloned()
            .collect();
        let mut own: Vec<HoldReason> = Vec::new();
        match super::after::holds(&filed.meta, now) {
            Ok(holds) => own.extend(holds),
            Err(why) => {
                if let Some(ticket) = tickets.remove(&key) {
                    remove_entry_files(&ticket.json);
                }
                return Ok(HostVerdict::Refuse(format!("host ledger: {why}")));
            }
        }
        // A GPU node a profile switch could take the GPU from must be able to
        // give it back (PT-GPU, docs/PARTICIPATION.md P7).
        let host_gpus = self.capacity().needs.gpu.count;
        if let Some(why) = super::preempt::refusal(&self.cfg, &filed, host_gpus) {
            if let Some(ticket) = tickets.remove(&key) {
                remove_entry_files(&ticket.json);
            }
            return Ok(HostVerdict::Refuse(format!("host ledger: {why}")));
        }
        if !filed.nested {
            own.extend(super::presence::envelope_holds(
                &dir,
                &self.cfg,
                &filed,
                &leases,
                live.as_ref(),
                now,
            ));
        }
        external.extend(own.iter().cloned());
        if ticket.entry.holds != external {
            ticket.entry.holds = external.clone();
            write_json_atomic(&ticket.json, &ticket.entry)?;
        }
        let me = filed.with_held(!external.is_empty());
        let mut waiting: Vec<Waiting> = scan
            .tickets
            .iter()
            .filter(|(p, _)| stem(p) != me.id)
            .map(|(p, e)| e.waiting(p))
            .collect();
        waiting.push(me.clone());

        let host = self.capacity();
        let mut capacity = host.needs.clone();
        let mut legacy = Vec::new();
        for (name, slots) in &q.needs.pools {
            let Some(pool) = self.pools.get(name) else {
                continue;
            };
            match LegacyPool::of(name, pool) {
                Ok(Some(l)) => legacy.push((l, *slots)),
                Ok(None) => {}
                Err(e) => {
                    return Ok(HostVerdict::Refuse(format!(
                        "host ledger: pool {name}: legacy_flock_dir: {e}"
                    )));
                }
            }
        }
        let fair = super::fair_share::usage(&dir, self.queue.fair_share(), &leases, now);
        let mut used = leases;
        match live {
            // The box's rule: what is in use outside BLUT counts against its
            // probed capacity, at this reading's MemTotal less the reserve.
            Some(live) if host.ram_probed => {
                capacity.ram_bytes = super::mem_admit::ram_capacity(
                    None,
                    live.total,
                    self.queue.admission().reserve,
                );
                used.push(LeaseView::outside_ram(live.outside));
            }
            // The owner's `[queue.capacity] ram`: footprints alone count
            // against it (the reading was taken for presence only).
            _ => {
                for lease in &mut used {
                    lease.ram_actual = None;
                }
            }
        }
        for (name, pool) in self.pools.iter() {
            if let Ok(Some(l)) = LegacyPool::of(name, pool) {
                let outside = l.held_outside(&scan.leases);
                if outside > 0 {
                    used.push(LeaseView::of_needs(
                        ResourceNeeds::new().with_pool(name, outside),
                    ));
                }
            }
        }
        let ctx = OrderCtx {
            capacity: &capacity,
            leases: &used,
            waiting: &waiting,
            fair: &fair,
            now_ms: now,
        };
        // This ledger admits the node's memory (P14) when its class gates
        // ram, it holds its own and the host's RAM is known.
        let ram_admitted =
            !me.nested && policy.gates.of(Some(me.class)).ram && capacity.ram_bytes != u64::MAX;
        let holds = match queue_policy::decide(&ctx, &me, &policy) {
            Decision::Refuse(message) => {
                return Ok(HostVerdict::Refuse(format!("host ledger: {message}")));
            }
            Decision::Hold(holds) => holds,
            Decision::Admit {
                backfilled,
                ram_unchecked,
            } => match self.grant(
                &dir,
                ticket,
                q,
                &scan,
                host,
                &legacy,
                Admission { now, backfilled },
            )? {
                Grant::Granted(guard, grant) => {
                    if let Some(ticket) = tickets.remove(&key) {
                        remove_entry_files(&ticket.json);
                    }
                    let mut lease = HostLease::new(LAYER)
                        .with_grant(grant)
                        // Run alone (M1): its memory was let through,
                        // not admitted.
                        .with_ram_admitted(ram_admitted && !ram_unchecked)
                        .with_guard(guard);
                    // The run history keys the node's run by the profile it
                    // was admitted under (PT-EST).
                    if let Some(profile) =
                        super::presence::profile_in_force(&dir, &self.cfg.presence, now)
                    {
                        lease = lease.with_profile(profile);
                    }
                    return Ok(HostVerdict::Admit(lease));
                }
                Grant::Held(holds) => holds,
            },
        };
        let ledger_holds = holds;
        // The verdict says everything this ledger holds the node for: its
        // presence and dependency holds, then its capacity and queue holds.
        let holds: Vec<HoldReason> = own
            .into_iter()
            .chain(ledger_holds.iter().cloned())
            .collect();
        let rules: Vec<String> = holds.iter().map(|h| h.rule.clone()).collect();
        if rules != ticket.last_rules {
            ticket.last_rules = rules;
            ticket.entry.ledger_holds = ledger_holds;
            let _ = write_json_atomic(&ticket.json, &ticket.entry);
            append_event(
                &dir,
                serde_json::json!({
                    "at_ms": now,
                    "event": "hold",
                    "job_id": q.job_id,
                    "node_idx": q.node_idx,
                    "stage": q.stage_name,
                    "class": q.class,
                    "holds": holds,
                }),
            );
        }
        Ok(HostVerdict::Hold(holds))
    }

    /// Take what an admitted node holds: its legacy slots, its share of the
    /// box-wide GPU lock and its devices, then write and lock its lease. The
    /// caller holds `ledger.lock`.
    #[allow(clippy::too_many_arguments)]
    fn grant(
        &self,
        dir: &Path,
        ticket: &Ticket,
        q: &AdmissionQuery,
        scan: &Scan,
        host: &HostCapacity,
        legacy: &[(LegacyPool, u32)],
        admission: Admission,
    ) -> Result<Grant> {
        let Admission { now, backfilled } = admission;
        let pid = std::process::id();
        let lease_id = format!(
            "{now:013}-{pid}-{}",
            LEASE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let leases_dir = dir.join(LEASES);
        std::fs::create_dir_all(&leases_dir).map_err(|e| io_error(&leases_dir, e))?;
        let json = leases_dir.join(format!("{lease_id}.json"));
        // From here on, dropping `guard` undoes whatever it holds.
        let mut guard = LeaseGuard {
            dir: dir.to_path_buf(),
            json: json.clone(),
            lock: None,
            lease_id: lease_id.clone(),
            job_id: q.job_id.clone(),
            node_idx: q.node_idx,
            admitted_ms: now,
            devices: Vec::new(),
            share: None,
            legacy: Vec::new(),
            recorded: false,
            class: q.class,
            needs: q.needs.clone(),
            meta: ticket.entry.meta.clone(),
            p80_ms: p80_of(ticket.entry.estimate.as_ref()),
            timeout_ms: ticket.entry.timeout_ms,
            backfilled,
            parent: ticket.entry.parent.clone(),
            capacity: host.needs.clone(),
            stage: q.stage_name.clone(),
            step: ticket
                .entry
                .ram_billed
                .zip(ticket.entry.ram_step.clone())
                .map(|(billed, key)| (key, billed, ticket.entry.needs.ram_bytes)),
        };
        let mut legacy_slots: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        for (pool, n) in legacy {
            match pool.take(*n, &scan.leases)? {
                Some(taken) => {
                    for (i, slot) in taken {
                        legacy_slots.entry(pool.name.clone()).or_default().push(i);
                        guard.legacy.push(slot);
                    }
                }
                None => {
                    return Ok(Grant::Held(vec![
                        HoldReason::new(format!("pool.{}", pool.name), HoldKind::Pool)
                            .with_resource(pool.name.clone())
                            .with_reason("a legacy slot holder took the free slot"),
                    ]));
                }
            }
        }
        let mut devices = Vec::new();
        let gpu = q.needs.gpu.count;
        if gpu > 0 {
            if self.queue.legacy_gpu_lock() {
                match acquire_box_share()? {
                    Ok(share) => guard.share = Some(share),
                    Err(hold) => return Ok(Grant::Held(vec![hold])),
                }
            }
            let used: BTreeSet<u32> = scan
                .leases
                .iter()
                .flat_map(|(_, e)| e.gpu_devices.iter().copied())
                .collect();
            let holder = format!("{BOX_HOLDER}:{}:{}", q.job_id, q.node_idx);
            for &(index, vram) in &host.devices {
                if devices.len() as u32 == gpu {
                    break;
                }
                if used.contains(&index) || q.needs.gpu.min_vram_mib > vram {
                    continue;
                }
                match scheduler_lock::acquire_exclusive_device(
                    index as usize,
                    holder.clone(),
                    LockKind::Training,
                ) {
                    Ok(lock) => {
                        devices.push(index);
                        guard.devices.push(lock);
                    }
                    Err(e) => tracing::debug!("host ledger: GPU {index}: {e}"),
                }
            }
            if (devices.len() as u32) < gpu {
                let busy = used.len() as f64;
                return Ok(Grant::Held(vec![
                    HoldReason::new("capacity.gpu", HoldKind::Capacity)
                        .with_resource("gpu")
                        .with_current(busy)
                        .with_limit("<=", host.devices.len() as f64)
                        // The devices are the host's; the reading sums leases.
                        .with_numbers(HoldNumbers::Cap)
                        .with_reason(format!(
                            "needs {gpu}; a free device's lock is held outside the ledger"
                        )),
                ]));
            }
        }
        let lock_file = lock_file_of(&json);
        guard.lock = Some(
            try_lock_file(&lock_file)?
                .ok_or_else(|| TrainError::other(format!("{} is locked", lock_file.display())))?,
        );
        let mut entry = ticket.entry.clone();
        entry.schema = LEASE_SCHEMA.to_string();
        entry.needs = q.needs.clone();
        entry.holds.clear();
        entry.ledger_holds.clear();
        entry.lease_id = Some(lease_id.clone());
        entry.admitted_ms = Some(now);
        entry.gpu_devices = devices;
        entry.legacy_slots = legacy_slots;
        entry.backfilled = backfilled;
        entry.engine = engine_id();
        write_json_atomic(&json, &entry)?;
        guard.recorded = true;
        let grant = entry.grant();
        append_event(
            dir,
            serde_json::json!({
                "at_ms": now,
                "event": "admit",
                "job_id": q.job_id,
                "node_idx": q.node_idx,
                "stage": q.stage_name,
                "class": q.class,
                "lease_id": lease_id,
                "waited_ms": now.saturating_sub(entry.enqueued_ms),
                "grant": grant,
            }),
        );
        Ok(Grant::Granted(Box::new(guard), grant))
    }
}

impl HostAdmission for Ledger {
    fn name(&self) -> &str {
        LAYER
    }

    fn enqueue(&self, q: &AdmissionQuery) {
        if let Err(e) = self.file(q) {
            tracing::warn!("host ledger: file {} node {}: {e}", q.job_id, q.node_idx);
        }
    }

    fn try_admit(&self, q: &AdmissionQuery, prior_holds: &[HoldReason]) -> HostVerdict {
        self.try_admit_inner(q, prior_holds)
            .unwrap_or_else(|e| HostVerdict::Refuse(format!("host ledger: {e}")))
    }

    fn withdraw(&self, q: &AdmissionQuery) {
        let Some(ticket) = self.tickets().remove(&(q.job_id.clone(), q.node_idx)) else {
            return;
        };
        let dir = self.dir().ok();
        let _ledger = dir.as_deref().and_then(|dir| lock_ledger(dir).ok());
        remove_entry_files(&ticket.json);
        if let Some(dir) = dir.as_deref()
            && super::trace::RECORD_FILE_EVENTS
        {
            append_event(
                dir,
                serde_json::json!({
                    "at_ms": now_ms(),
                    "event": blut_types::sched::EVENT_WITHDRAW,
                    "job_id": q.job_id,
                    "node_idx": q.node_idx,
                    "ticket": stem(&ticket.json),
                }),
            );
        }
        drop(ticket);
    }
}

// What `tests_pol` reaches through `use super::*`.
#[cfg(test)]
use self::entry::{append_line, write_json_atomic_with};
#[cfg(test)]
use blut_types::admission::QueueClass;
#[cfg(all(test, unix))]
use blut_types::sched::TicketMeta;
#[cfg(test)]
use std::fs::OpenOptions;
#[cfg(test)]
use std::io::Write;

#[cfg(test)]
#[path = "ledger_tests_pol.rs"]
mod tests_pol;

#[cfg(test)]
mod tests;
