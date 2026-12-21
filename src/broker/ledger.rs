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

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use blut_types::admission::{HoldKind, HoldReason, NodeResources, QueueClass, ResourceNeeds};
use blut_types::queue::{Estimate, PoolUsage, QueueEntry, QueueEntryState};
use blut_types::sched::{LeaseParentRef, TicketMeta};
use serde::{Deserialize, Serialize};

use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::{PoolsConfig, QueueConfig};
use crate::error::{Result, TrainError};
use crate::fslock;
use crate::scheduler_lock::{self, ExclusiveLock, LockKind};

use super::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use super::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};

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

// ── On-disk entries ────────────────────────────────────────────────────────

/// A ticket or lease file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Entry {
    schema: String,
    job_id: String,
    node_idx: u32,
    stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    class: QueueClass,
    needs: ResourceNeeds,
    enqueued_ms: u64,
    pid: u32,
    #[serde(default)]
    boot_id: Option<String>,
    host: String,
    /// Holds of earlier layers (ambient rules, pause): a ticket carrying any
    /// keeps its place but reserves nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    holds: Vec<HoldReason>,
    /// The ledger's own last holds of a ticket, for queue views.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ledger_holds: Vec<HoldReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lease_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    admitted_ms: Option<u64>,
    /// GPU device indices a lease was granted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    gpu_devices: Vec<u32>,
    /// Legacy slot indices a lease flocks, per pool.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    legacy_slots: BTreeMap<String, Vec<u32>>,
    /// What the ticket carries besides class and needs (0.4).
    #[serde(default, skip_serializing_if = "TicketMeta::is_empty")]
    meta: TicketMeta,
    /// The node's duration estimate (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    estimate: Option<Estimate>,
    /// The node's remaining critical path, ms (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cp_ms: Option<u64>,
    /// The node's declared hard timeout, ms (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    timeout_ms: Option<u64>,
    /// A lease admitted ahead of unheld tickets (0.4; leases only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    backfilled: bool,
    /// The lease a nested launch runs under (0.4). Such an entry counts only
    /// its pools: its parent's lease holds its cpu, ram and GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent: Option<LeaseParentRef>,
    /// The blut that wrote the entry: version and code identity (0.4).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    engine: String,
}

/// `<version> <code identity, 12 hex digits>` of this binary, as entries
/// record it.
fn engine_id() -> String {
    let digest: String = crate::framework::code_identity::current_digest()
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{} {digest}", env!("CARGO_PKG_VERSION"))
}

impl Entry {
    fn ticket(q: &AdmissionQuery, enqueued_ms: u64) -> Self {
        Self {
            schema: TICKET_SCHEMA.to_string(),
            job_id: q.job_id.clone(),
            node_idx: q.node_idx,
            stage: q.stage_name.clone(),
            label: q.label.clone(),
            class: q.class,
            needs: q.needs.clone(),
            enqueued_ms,
            pid: std::process::id(),
            boot_id: crate::host_identity::boot_id(),
            host: crate::host_identity::hostname(),
            holds: Vec::new(),
            ledger_holds: Vec::new(),
            lease_id: None,
            admitted_ms: None,
            gpu_devices: Vec::new(),
            legacy_slots: BTreeMap::new(),
            meta: q.meta.clone(),
            estimate: q.estimate.clone(),
            cp_ms: q.cp_ms,
            timeout_ms: q.timeout_ms,
            backfilled: false,
            parent: q.parent.clone(),
            engine: engine_id(),
        }
    }

    fn waiting(&self, path: &Path) -> Waiting {
        Waiting::new(stem(path), self.class, self.held_needs(), self.enqueued_ms)
            .with_held(!self.holds.is_empty())
            .with_meta(self.meta.clone())
            .with_estimate(self.estimate.clone())
            .with_cp_ms(self.cp_ms)
            .with_timeout_ms(self.timeout_ms)
            .with_nested(self.parent.is_some())
    }

    /// The needs this entry holds on the host: all of them, or only its
    /// pools when it is nested under a parent lease.
    fn held_needs(&self) -> ResourceNeeds {
        if self.parent.is_none() {
            return self.needs.clone();
        }
        let mut pools = ResourceNeeds::new();
        pools.pools = self.needs.pools.clone();
        pools
    }

    /// The lease as the policy sees it.
    fn lease_view(&self) -> LeaseView {
        LeaseView {
            needs: self.held_needs(),
            class: Some(self.class),
            project: self.meta.project.clone(),
            admitted_ms: self.admitted_ms,
            p80_ms: p80_of(self.estimate.as_ref()),
            timeout_ms: self.timeout_ms,
        }
    }

    fn to_queue_entry(&self, state: QueueEntryState) -> QueueEntry {
        let mut out = QueueEntry::new(
            self.job_id.clone(),
            self.node_idx,
            self.class,
            self.needs.clone(),
            self.enqueued_ms,
        );
        out.state = state;
        out.holds = self
            .holds
            .iter()
            .chain(&self.ledger_holds)
            .cloned()
            .collect();
        out.lease_id = self.lease_id.clone();
        out.pid = Some(self.pid);
        out.boot_id = self.boot_id.clone();
        out.host = Some(self.host.clone());
        out.meta = (!self.meta.is_empty()).then(|| self.meta.clone());
        out.estimate = self.estimate.clone();
        out.cp_ms = self.cp_ms;
        out.timeout_ms = self.timeout_ms;
        out.backfilled = self.backfilled;
        out.parent = self.parent.clone();
        out.engine = (!self.engine.is_empty()).then(|| self.engine.clone());
        out
    }

    fn grant(&self) -> NodeResources {
        let held = self.held_needs();
        let mut grant = NodeResources::new()
            .with_cpu_millis(held.cpu_millis)
            .with_ram_bytes(held.ram_bytes)
            .with_gpu_devices(self.gpu_devices.clone());
        for (pool, slots) in &held.pools {
            grant = grant.with_pool(pool.clone(), *slots);
        }
        grant
    }
}

/// The 80th-percentile duration of a known estimate.
fn p80_of(estimate: Option<&Estimate>) -> Option<u64> {
    match estimate {
        Some(Estimate::Known { p80_ms, .. }) => Some(*p80_ms),
        _ => None,
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

fn io_error(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn lock_file_of(json: &Path) -> PathBuf {
    json.with_extension("lock")
}

/// `text` with every character outside `[A-Za-z0-9_.-]` replaced, for a
/// file name.
fn file_safe(text: &str) -> String {
    text.chars()
        .take(96)
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Every parseable entry in `dir` (`*.json`, not dot files).
fn read_entries(dir: &Path) -> Vec<(PathBuf, Entry)> {
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out: Vec<(PathBuf, Entry)> = read
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "json")
                && !p
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        })
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let entry: Entry = serde_json::from_str(&text).ok()?;
            Some((p, entry))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Write `value` to `path` through a temp file and a rename.
fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<()> {
    write_json_atomic_with(path, value, |tmp, body| std::fs::write(tmp, body))
}

/// [`write_json_atomic`] with the temp file write explicit (tests fail it).
fn write_json_atomic_with(
    path: &Path,
    value: &impl Serialize,
    write: impl FnOnce(&Path, &[u8]) -> std::io::Result<()>,
) -> Result<()> {
    let body = serde_json::to_vec_pretty(value)
        .map_err(|e| TrainError::other(format!("serialize {}: {e}", path.display())))?;
    let tmp = path.with_file_name(format!(
        ".{}.{}.tmp",
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        std::process::id()
    ));
    // A failed write (ENOSPC) leaves a partial temp file: remove it, as a
    // failed rename does, so nothing leaks into the ledger dirs (#231).
    write(&tmp, &body).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io_error(&tmp, e)
    })?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io_error(path, e)
    })
}

fn remove_entry_files(json: &Path) {
    let _ = std::fs::remove_file(json);
    let _ = std::fs::remove_file(lock_file_of(json));
}

/// Open (creating it) and lock `path` if it is free right now.
fn try_lock_file(path: &Path) -> Result<Option<fslock::Guard>> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| io_error(path, e))?;
    fslock::try_lock_exclusive(file).map_err(|e| io_error(path, e))
}

/// Whether another handle holds the lock at `path`. No file means not held;
/// a file that cannot be probed counts as held, so nothing live is collected.
fn lock_held(path: &Path) -> bool {
    let file = match OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    !matches!(fslock::try_lock_exclusive(file), Ok(Some(_)))
}

/// Whether a systemd unit recorded for the entry's node still runs for its
/// job. A `systemctl` error counts as no units.
fn units_live(entry: &Entry) -> bool {
    crate::jobs::live_systemd_units_for_node(&entry.job_id, entry.node_idx)
        .is_ok_and(|units| !units.is_empty())
}

fn entry_alive(json: &Path, entry: &Entry) -> bool {
    lock_held(&lock_file_of(json)) || units_live(entry)
}

/// Append one record to `events.jsonl` (the caller holds `ledger.lock`),
/// rotating the file at [`EVENTS_ROTATE_BYTES`]. Best effort.
pub(crate) fn append_event(dir: &Path, event: serde_json::Value) {
    let path = dir.join(EVENTS);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() >= EVENTS_ROTATE_BYTES) {
        let _ = std::fs::rename(&path, dir.join(format!("{EVENTS}.1")));
    }
    let line = match serde_json::to_string(&event) {
        Ok(line) => line,
        Err(_) => return,
    };
    if let Err(e) = append_line(&path, &line, |f, bytes| f.write_all(bytes)) {
        tracing::warn!("host ledger: append {}: {e}", path.display());
    }
}

/// Append `line` and a newline to `path`, creating it, through `write`
/// (tests fail it), so that the record is a line of its own (#230):
///
/// - a file that ends inside a line (a writer killed mid-record) gets a
///   newline first, so the partial line does not swallow this record;
/// - the record goes out in one write;
/// - a write that fails (a full disk) is cut back to the file's length
///   before it, so it leaves no partial record behind.
///
/// The caller holds `ledger.lock`, so no other appender runs in between.
fn append_line(
    path: &Path,
    line: &str,
    write: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    let len = file.metadata()?.len();
    let mut record = String::with_capacity(line.len() + 2);
    if len > 0 {
        let mut last = [0u8; 1];
        file.seek(SeekFrom::Start(len - 1))?;
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            record.push('\n');
        }
    }
    record.push_str(line);
    record.push('\n');
    write(&mut file, record.as_bytes()).inspect_err(|_| {
        // On Windows an append handle lacks FILE_WRITE_DATA, so it cannot
        // change the length; cut the file back through a write handle then.
        if file.set_len(len).is_err() {
            let _ = OpenOptions::new()
                .write(true)
                .open(path)
                .and_then(|f| f.set_len(len));
        }
    })
}

// ── ledger.lock ────────────────────────────────────────────────────────────

thread_local! {
    /// How deep this thread is inside `ledger.lock`. A lease dropped inside
    /// the critical section (a grant that fails half-way) must not lock it
    /// again: a second flock from the same thread would wait for itself.
    static LEDGER_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// `ledger.lock`, held while it lives.
///
/// Not `Send`: the re-entrancy count ([`LEDGER_DEPTH`]) is per thread, so a
/// guard held across an `.await` could be dropped on another thread with a
/// wrong depth. With the marker, a `Send` future that holds one does not
/// compile.
pub(crate) struct LedgerLock {
    _guard: Option<fslock::Guard>,
    _not_send: PhantomData<*const ()>,
}

// LedgerLock is not Send: with a Send LedgerLock both impls below would
// apply and the call would be ambiguous (the `assert_not_impl_any` idiom,
// without a crate).
const _: fn() = || {
    trait AmbiguousIfSend<A> {
        fn some_item() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    #[allow(dead_code)]
    struct Invalid;
    impl<T: ?Sized + Send> AmbiguousIfSend<Invalid> for T {}
    let _ = <LedgerLock as AmbiguousIfSend<_>>::some_item;
};

impl LedgerLock {
    fn held(guard: Option<fslock::Guard>) -> Self {
        Self {
            _guard: guard,
            _not_send: PhantomData,
        }
    }
}

pub(crate) fn lock_ledger(dir: &Path) -> Result<LedgerLock> {
    if LEDGER_DEPTH.get() > 0 {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get() + 1);
        return Ok(LedgerLock::held(None));
    }
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let path = dir.join(LEDGER_LOCK);
    let guard = fslock::lock_path(&path).map_err(|e| io_error(&path, e))?;
    LEDGER_DEPTH.set(1);
    Ok(LedgerLock::held(Some(guard)))
}

/// Run `f` on the admission state directory while holding `ledger.lock`
/// (for the scheduling hooks of a launch, `supersede::mark`).
pub(crate) fn with_ledger_lock<T>(f: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    let dir = crate::paths::admission_state_dir()?;
    let _ledger = lock_ledger(&dir)?;
    f(&dir)
}

/// `ledger.lock` if it can be taken within `timeout`, polling: for the
/// presence tick only, which must never wait unbounded ([`lock_ledger`]
/// waits as long as it takes). `Ok(None)` when it stayed held.
#[allow(dead_code)] // read by S2c-tick-freeze
pub(crate) fn try_lock_ledger(dir: &Path, timeout: Duration) -> Result<Option<LedgerLock>> {
    if LEDGER_DEPTH.get() > 0 {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get() + 1);
        return Ok(Some(LedgerLock::held(None)));
    }
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let path = dir.join(LEDGER_LOCK);
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if let Some(guard) = try_lock_file(&path)? {
            LEDGER_DEPTH.set(1);
            return Ok(Some(LedgerLock::held(Some(guard))));
        }
        if std::time::Instant::now() >= deadline {
            return Ok(None);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

impl Drop for LedgerLock {
    fn drop(&mut self) {
        LEDGER_DEPTH.set(LEDGER_DEPTH.get().saturating_sub(1));
    }
}

// ── Scans ──────────────────────────────────────────────────────────────────

/// The ledger's entries, sorted by liveness.
struct Scan {
    /// Live tickets of this boot.
    tickets: Vec<(PathBuf, Entry)>,
    /// Live leases of this boot.
    leases: Vec<(PathBuf, Entry)>,
    /// Dead entries of this boot: (`ticket` or `lease`, path, entry).
    dead: Vec<(&'static str, PathBuf, Entry)>,
    /// Entries of an earlier boot, kept for recovery.
    previous_boot: usize,
}

impl Scan {
    fn read(dir: &Path, boot: Option<&str>) -> Self {
        let mut scan = Scan {
            tickets: Vec::new(),
            leases: Vec::new(),
            dead: Vec::new(),
            previous_boot: 0,
        };
        for (kind, sub) in [("ticket", TICKETS), ("lease", LEASES)] {
            for (path, entry) in read_entries(&dir.join(sub)) {
                if is_previous_boot(entry.boot_id.as_deref(), boot) {
                    scan.previous_boot += 1;
                } else if entry_alive(&path, &entry) {
                    match kind {
                        "ticket" => scan.tickets.push((path, entry)),
                        _ => scan.leases.push((path, entry)),
                    }
                } else {
                    scan.dead.push((kind, path, entry));
                }
            }
        }
        scan
    }

    /// Remove the dead entries (the caller holds `ledger.lock`).
    fn collect(&self) {
        for (_, path, _) in &self.dead {
            remove_entry_files(path);
        }
    }
}

// ── Legacy `heavy` slots ───────────────────────────────────────────────────

/// A pool that mirrors legacy `heavy` slot files.
struct LegacyPool {
    name: String,
    dir: PathBuf,
    prefix: String,
    slots: u32,
}

impl LegacyPool {
    fn of(
        name: &str,
        pool: &crate::config::broker::pools::PoolConfig,
    ) -> std::result::Result<Option<Self>, String> {
        Ok(pool.legacy_dir()?.map(|dir| LegacyPool {
            name: name.to_string(),
            dir,
            prefix: pool.legacy_prefix_for(name),
            slots: pool.slots,
        }))
    }

    fn slot(&self, i: u32) -> PathBuf {
        self.dir.join(format!("{}{i}", self.prefix))
    }

    /// Slot indices recorded by live leases.
    fn ours(&self, leases: &[(PathBuf, Entry)]) -> BTreeSet<u32> {
        leases
            .iter()
            .filter_map(|(_, e)| e.legacy_slots.get(&self.name))
            .flatten()
            .copied()
            .collect()
    }

    /// Slot files held by someone other than a live ledger lease.
    fn held_outside(&self, leases: &[(PathBuf, Entry)]) -> u32 {
        let ours = self.ours(leases);
        (1..=self.slots)
            .filter(|i| !ours.contains(i) && lock_held(&self.slot(*i)))
            .count() as u32
    }

    /// Lock `n` free slot files (never ones live leases record). `None`
    /// when fewer than `n` are free; nothing stays locked then.
    fn take(
        &self,
        n: u32,
        leases: &[(PathBuf, Entry)],
    ) -> Result<Option<Vec<(u32, fslock::Guard)>>> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        let ours = self.ours(leases);
        let mut taken = Vec::new();
        for i in (1..=self.slots).filter(|i| !ours.contains(i)) {
            if taken.len() as u32 == n {
                break;
            }
            if let Some(guard) = try_lock_file(&self.slot(i))? {
                taken.push((i, guard));
            }
        }
        Ok((taken.len() as u32 == n).then_some(taken))
    }
}

// ── The box-wide GPU lock ──────────────────────────────────────────────────

/// This process's share in the box-wide `scheduler.lock`. Every GPU lease of
/// the process holds one `Arc`; the lock is taken by the first and released
/// (or handed to another process) when the last one drops.
struct BoxShare {
    /// The lock, when this process took it. `None` when another ledger
    /// process holds it for the host, or it was handed to this one.
    owned: Mutex<Option<ExclusiveLock>>,
}

static BOX_SHARE: Mutex<Weak<BoxShare>> = Mutex::new(Weak::new());

/// Join the host's shared hold of `scheduler.lock` (the caller holds
/// `ledger.lock`). `Err` with the hold when a pre-ledger blut has it.
fn acquire_box_share() -> Result<std::result::Result<Arc<BoxShare>, HoldReason>> {
    let path = scheduler_lock::lock_path()?;
    let mut slot = BOX_SHARE.lock().unwrap_or_else(|p| p.into_inner());
    let share = slot.upgrade().unwrap_or_else(|| {
        let share = Arc::new(BoxShare {
            owned: Mutex::new(None),
        });
        *slot = Arc::downgrade(&share);
        share
    });
    let pre_ledger = || {
        HoldReason::new("capacity.gpu", HoldKind::Capacity)
            .with_resource("gpu")
            .with_reason(PRE_LEDGER)
    };
    match scheduler_lock::read_lock_at(&path) {
        Some(info) if scheduler_lock::holder_alive(&info) => {
            if info.holder == BOX_HOLDER {
                Ok(Ok(share))
            } else {
                Ok(Err(pre_ledger()))
            }
        }
        // Absent or stale: take it for the host.
        _ => match scheduler_lock::acquire_exclusive_at(&path, BOX_HOLDER, LockKind::Training) {
            Ok(lock) => {
                let mut owned = share.owned.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(old) = owned.replace(lock) {
                    // Its file is gone; never let its Drop touch the new one.
                    scheduler_lock::disarm(old);
                }
                drop(owned);
                Ok(Ok(share))
            }
            Err(e) => {
                tracing::debug!("host ledger: scheduler.lock: {e}");
                Ok(Err(pre_ledger()))
            }
        },
    }
}

/// Drop one GPU lease's share (the caller holds `ledger.lock`). The last
/// share of the process releases the lock when it names this process: to
/// another process that still holds a ledger GPU lease, else by removing it.
fn release_box_share(share: Arc<BoxShare>, dir: &Path) {
    let slot = BOX_SHARE.lock().unwrap_or_else(|p| p.into_inner());
    if Arc::strong_count(&share) > 1 {
        return;
    }
    let owned = share.owned.lock().unwrap_or_else(|p| p.into_inner()).take();
    drop(share);
    drop(slot);
    let Ok(path) = scheduler_lock::lock_path() else {
        drop(owned);
        return;
    };
    let me = std::process::id();
    if !scheduler_lock::read_lock_at(&path).is_some_and(|info| info.pid == me) {
        if let Some(lock) = owned {
            scheduler_lock::disarm(lock);
        }
        return;
    }
    let boot = crate::host_identity::boot_id();
    let heir = read_entries(&dir.join(LEASES))
        .into_iter()
        .filter(|(path, e)| {
            e.pid != me
                && !e.gpu_devices.is_empty()
                && !is_previous_boot(e.boot_id.as_deref(), boot.as_deref())
                && lock_held(&lock_file_of(path))
        })
        .map(|(_, e)| e.pid)
        .next();
    let released = match (heir, owned) {
        (Some(pid), Some(lock)) => scheduler_lock::hand_off(lock, pid),
        (Some(pid), None) => scheduler_lock::hand_off_at(&path, me, pid).map(|_| ()),
        (None, Some(lock)) => {
            drop(lock);
            Ok(())
        }
        (None, None) => scheduler_lock::remove_if_holder_at(&path, me).map(|_| ()),
    };
    if let Err(e) = released {
        tracing::warn!("host ledger: release scheduler.lock: {e}");
    }
}

// ── Leases ─────────────────────────────────────────────────────────────────

/// A lease as it ends: what fair share and backfill record on release. It
/// is built before the lease file is removed, from what the grant copied;
/// nothing is read from `broker.toml` or probed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LeaseRelease {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) lease_id: String,
    pub(crate) class: QueueClass,
    pub(crate) needs: ResourceNeeds,
    pub(crate) meta: TicketMeta,
    pub(crate) admitted_ms: u64,
    pub(crate) released_ms: u64,
    pub(crate) p80_ms: Option<u64>,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) backfilled: bool,
    /// The `[queue]` capacity the admission was decided against.
    pub(crate) capacity: ResourceNeeds,
    pub(crate) parent: Option<LeaseParentRef>,
}

/// A test's view of each release, with whether the lease file still existed.
#[cfg(test)]
type ReleaseHook = Box<dyn FnMut(&LeaseRelease, bool)>;

#[cfg(test)]
thread_local! {
    /// A test's view of each release on its thread, with whether the lease
    /// file still existed when the hooks ran.
    static RELEASE_HOOK: std::cell::RefCell<Option<ReleaseHook>> =
        std::cell::RefCell::new(None);
}

/// What an admitted node holds until it ends. Dropping it removes the lease
/// and releases its locks under `ledger.lock`.
struct LeaseGuard {
    dir: PathBuf,
    json: PathBuf,
    lock: Option<fslock::Guard>,
    lease_id: String,
    job_id: String,
    node_idx: u32,
    admitted_ms: u64,
    devices: Vec<ExclusiveLock>,
    share: Option<Arc<BoxShare>>,
    legacy: Vec<fslock::Guard>,
    /// Whether the lease was written (and its admission recorded).
    recorded: bool,
    class: QueueClass,
    needs: ResourceNeeds,
    meta: TicketMeta,
    p80_ms: Option<u64>,
    timeout_ms: Option<u64>,
    backfilled: bool,
    parent: Option<LeaseParentRef>,
    /// The capacity the admission was decided against.
    capacity: ResourceNeeds,
}

impl LeaseGuard {
    fn release(&self, released_ms: u64) -> LeaseRelease {
        LeaseRelease {
            job_id: self.job_id.clone(),
            node_idx: self.node_idx,
            lease_id: self.lease_id.clone(),
            class: self.class,
            needs: self.needs.clone(),
            meta: self.meta.clone(),
            admitted_ms: self.admitted_ms,
            released_ms,
            p80_ms: self.p80_ms,
            timeout_ms: self.timeout_ms,
            backfilled: self.backfilled,
            capacity: self.capacity.clone(),
            parent: self.parent.clone(),
        }
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let _ledger = lock_ledger(&self.dir)
            .inspect_err(|e| tracing::warn!("host ledger: release {}: {e}", self.lease_id))
            .ok();
        if self.recorded {
            // Before the lease file goes, under the ledger.lock held above.
            let rel = self.release(now_ms());
            super::fair_share::on_release(&self.dir, &rel);
            super::backfill::on_release(&self.dir, &rel);
            #[cfg(test)]
            RELEASE_HOOK.with(|hook| {
                if let Some(hook) = hook.borrow_mut().as_mut() {
                    hook(&rel, self.json.exists());
                }
            });
        }
        let _ = std::fs::remove_file(&self.json);
        if let Some(share) = self.share.take() {
            release_box_share(share, &self.dir);
        }
        self.devices.clear();
        self.legacy.clear();
        let _ = std::fs::remove_file(lock_file_of(&self.json));
        drop(self.lock.take());
        if self.recorded {
            let now = now_ms();
            append_event(
                &self.dir,
                serde_json::json!({
                    "at_ms": now,
                    "event": "release",
                    "job_id": self.job_id,
                    "node_idx": self.node_idx,
                    "lease_id": self.lease_id,
                    "held_ms": now.saturating_sub(self.admitted_ms),
                }),
            );
        }
    }
}

/// Record a filed (or adopted) ticket in `events.jsonl`, when
/// [`super::trace::RECORD_FILE_EVENTS`] asks for it. The caller holds
/// `ledger.lock`.
fn record_file_event(dir: &Path, json: &Path, entry: &Entry, adopted: bool) {
    if !super::trace::RECORD_FILE_EVENTS {
        return;
    }
    append_event(
        dir,
        serde_json::json!({
            "at_ms": now_ms(),
            "event": blut_types::sched::EVENT_FILE,
            "job_id": entry.job_id,
            "node_idx": entry.node_idx,
            "stage": entry.stage,
            "class": entry.class,
            "ticket": stem(json),
            "adopted": adopted,
            "meta": entry.meta,
        }),
    );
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
}

impl HostCapacity {
    fn probe(queue: &QueueConfig, pools: &PoolsConfig) -> Self {
        let over = queue.capacity();
        let snapshot = (over.ram_bytes.is_none() || over.gpu.is_none())
            .then(super::probe::ResourceSnapshot::probe);
        let cpu_millis = over.cpu_millis.unwrap_or_else(|| {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            u32::try_from(cores.saturating_mul(1000)).unwrap_or(u32::MAX)
        });
        let ram_bytes = over.ram_bytes.unwrap_or_else(|| {
            snapshot
                .as_ref()
                .map_or(0, |s| (s.mem_total_gb * (1u64 << 30) as f64) as u64)
        });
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
        Self { needs, devices }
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
                let entry = Entry::ticket(q, old.enqueued_ms);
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
            let entry = Entry::ticket(q, at);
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
        let leases: Vec<LeaseView> = scan.leases.iter().map(|(_, e)| e.lease_view()).collect();
        // Only holds of earlier layers (and presence and dependencies) keep a
        // ticket in place without reserving; the ledger's own holds from the
        // last poll do not.
        let mut external: Vec<HoldReason> = prior
            .iter()
            .filter(|h| queue_policy::is_external_hold(h.kind))
            .cloned()
            .collect();
        match super::after::holds(&filed.meta, now) {
            Ok(holds) => external.extend(holds),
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
            external.extend(super::presence::envelope_holds(
                &dir, &self.cfg, &filed, &leases, now,
            ));
        }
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
            capacity: &host.needs,
            leases: &used,
            waiting: &waiting,
            fair: &fair,
            now_ms: now,
        };
        let holds = match queue_policy::decide(&ctx, &me, &policy) {
            Decision::Refuse(message) => {
                return Ok(HostVerdict::Refuse(format!("host ledger: {message}")));
            }
            Decision::Hold(holds) => holds,
            Decision::Admit { backfilled } => match self.grant(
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
                    return Ok(HostVerdict::Admit(
                        HostLease::new(LAYER).with_grant(grant).with_guard(guard),
                    ));
                }
                Grant::Held(holds) => holds,
            },
        };
        let rules: Vec<String> = holds.iter().map(|h| h.rule.clone()).collect();
        if rules != ticket.last_rules {
            ticket.last_rules = rules;
            ticket.entry.ledger_holds = holds.clone();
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

#[cfg(test)]
#[path = "ledger_tests_pol.rs"]
mod tests_pol;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previous_boot_needs_two_known_boots_that_differ() {
        assert!(is_previous_boot(Some("a"), Some("b")));
        assert!(!is_previous_boot(Some("a"), Some("a")));
        assert!(!is_previous_boot(None, Some("b")));
        assert!(!is_previous_boot(Some("a"), None));
        assert!(!is_previous_boot(None, None));
    }

    #[test]
    fn file_safe_keeps_names_usable() {
        assert_eq!(file_safe("job-1_x.y"), "job-1_x.y");
        assert_eq!(file_safe("a/b c"), "a_b_c");
        assert_eq!(file_safe(&"x".repeat(200)).len(), 96);
    }

    #[test]
    fn entries_round_trip_and_skip_junk() {
        let dir = tempfile::tempdir().unwrap();
        let q = AdmissionQuery::new("job", 3, "stage")
            .with_needs(ResourceNeeds::new().with_cpu_millis(1500).with_pool("p", 1))
            .with_class(QueueClass::Ci);
        let entry = Entry::ticket(&q, 42);
        write_json_atomic(&dir.path().join("t.json"), &entry).unwrap();
        std::fs::write(dir.path().join("junk.json"), "{").unwrap();
        std::fs::write(dir.path().join(".hidden.json"), "{}").unwrap();
        let read = read_entries(dir.path());
        assert_eq!(read.len(), 1);
        assert_eq!(read[0].1, entry);
        assert_eq!(read[0].1.waiting(&read[0].0).id, "t");
        let grant = entry.grant();
        assert_eq!(grant.cpu_millis, 1500);
        assert_eq!(grant.pools.get("p"), Some(&1));
    }

    #[test]
    fn lock_held_tells_a_held_lock_from_a_free_or_missing_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.lock");
        assert!(!lock_held(&path), "missing");
        let guard = try_lock_file(&path).unwrap().expect("free");
        assert!(lock_held(&path), "held through another handle");
        drop(guard);
        assert!(!lock_held(&path), "free again");
    }

    #[test]
    fn events_rotate_at_the_size_limit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(EVENTS);
        std::fs::write(&path, vec![b'x'; EVENTS_ROTATE_BYTES as usize]).unwrap();
        append_event(dir.path(), serde_json::json!({"event": "admit"}));
        assert!(dir.path().join(format!("{EVENTS}.1")).exists());
        let fresh = std::fs::read_to_string(&path).unwrap();
        assert_eq!(fresh.lines().count(), 1, "{fresh}");
    }

    #[test]
    fn ledger_lock_is_reentrant_on_one_thread() {
        let dir = tempfile::tempdir().unwrap();
        let outer = lock_ledger(dir.path()).unwrap();
        let inner = lock_ledger(dir.path()).unwrap();
        drop(inner);
        drop(outer);
        assert_eq!(LEDGER_DEPTH.get(), 0);
        let again = lock_ledger(dir.path()).unwrap();
        drop(again);
    }

    /// Points the admission dir, the broker config, the jobs dir and the
    /// boot id at a temp dir while held.
    #[cfg(unix)]
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    #[cfg(unix)]
    impl Sandbox {
        fn new(broker: &str) -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("broker.toml"), broker).unwrap();
            let mut sandbox = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            let root = sandbox.dir.path().to_path_buf();
            sandbox.set("BLUT_ADMISSION_DIR", root.join("admission"));
            sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
            sandbox.set("LAMU_TRAIN_JOBS_DIR", root.join("jobs"));
            sandbox.set("BLUT_BOOT_ID", "boot-1".into());
            sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
            sandbox
        }

        fn set(&mut self, key: &'static str, value: PathBuf) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(key, value) };
        }

        fn ledger(&self) -> Ledger {
            Ledger::new(&crate::config::broker::load().unwrap())
        }
    }

    #[cfg(unix)]
    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is still held.
                unsafe {
                    match value {
                        Some(v) => std::env::set_var(key, v),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    const LIC_HOST: &str = "[pools.lic]\nslots = 1\n\n[queue]\nlegacy_gpu_lock = false\n\n\
                            [queue.capacity]\ncpu = 4\nram = \"8G\"\ngpu = 0\n";

    fn query(job: &str, needs: &str, class: QueueClass) -> AdmissionQuery {
        AdmissionQuery::new(job, 0, "stage")
            .with_needs(needs.parse().unwrap())
            .with_class(class)
    }

    #[cfg(unix)]
    #[test]
    fn a_backfilled_admission_says_so_on_the_lease_the_entry_and_the_release() {
        use std::cell::RefCell;
        use std::rc::Rc;

        let sb = Sandbox::new(LIC_HOST);
        let ledger = sb.ledger();
        let seen: Rc<RefCell<Vec<(LeaseRelease, bool)>>> = Rc::default();
        let sink = seen.clone();
        RELEASE_HOOK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move |rel: &LeaseRelease, existed: bool| {
                sink.borrow_mut().push((rel.clone(), existed));
            }));
        });

        // `a` takes the only pool slot; nothing is ahead of it.
        let holder = query("a", "cpu=1,pool=lic", QueueClass::Interactive)
            .with_meta(
                TicketMeta::new()
                    .with_project("p")
                    .with_priority(3)
                    .unwrap(),
            )
            .with_estimate(Some(Estimate::known(5, 1_000, 2_000, None)))
            .with_timeout_ms(Some(60_000));
        let HostVerdict::Admit(first) = ledger.try_admit(&holder, &[]) else {
            panic!("the first lease is admitted");
        };
        // `h` waits for the slot, unheld, so it is ahead of `s`.
        let head = query("h", "cpu=1,pool=lic", QueueClass::Interactive);
        assert!(matches!(ledger.try_admit(&head, &[]), HostVerdict::Hold(_)));
        let small = query("s", "cpu=1", QueueClass::Batch);
        let HostVerdict::Admit(second) = ledger.try_admit(&small, &[]) else {
            panic!("the small ticket fits beside the reservation");
        };

        let leases = read_entries(&sb.dir.path().join("admission").join(LEASES));
        let by_job = |job: &str| {
            leases
                .iter()
                .find(|(_, e)| e.job_id == job)
                .map(|(_, e)| e.clone())
                .unwrap()
        };
        assert!(!by_job("a").backfilled, "nothing was ahead of a");
        assert!(by_job("s").backfilled, "h was ahead of s");
        assert!(by_job("s").engine.starts_with(env!("CARGO_PKG_VERSION")));
        let entries = queue_entries().unwrap();
        let entry = |job: &str| entries.iter().find(|e| e.job_id == job).unwrap();
        assert!(entry("s").backfilled);
        assert!(!entry("a").backfilled);
        assert_eq!(
            entry("a").meta.as_ref().and_then(|m| m.project.as_deref()),
            Some("p")
        );
        assert!(entry("a").engine.is_some());

        drop(second);
        drop(first);
        RELEASE_HOOK.with(|hook| *hook.borrow_mut() = None);
        let seen = seen.borrow();
        assert_eq!(seen.len(), 2);
        let (small_rel, existed) = &seen[0];
        assert!(*existed, "captured before the lease file is removed");
        assert_eq!(small_rel.job_id, "s");
        assert!(small_rel.backfilled);
        let (rel, existed) = &seen[1];
        assert!(*existed);
        assert_eq!(rel.job_id, "a");
        assert_eq!(rel.class, QueueClass::Interactive);
        assert_eq!(
            rel.needs,
            "cpu=1,pool=lic".parse::<ResourceNeeds>().unwrap()
        );
        assert_eq!(rel.meta.priority, 3);
        assert_eq!(rel.meta.project.as_deref(), Some("p"));
        assert_eq!(rel.p80_ms, Some(2_000));
        assert_eq!(rel.timeout_ms, Some(60_000));
        assert!(!rel.backfilled);
        assert_eq!(rel.capacity.cpu_millis, 4_000);
        assert_eq!(rel.capacity.pools.get("lic"), Some(&1));
        assert!(rel.released_ms >= rel.admitted_ms);
        ledger.withdraw(&head);
    }

    #[test]
    fn a_legacy_ticket_parses_with_defaults_and_writes_back_the_same() {
        let legacy = r#"{
  "schema": "blut.ledger.ticket/v1",
  "job_id": "j",
  "node_idx": 0,
  "stage": "s",
  "class": "batch",
  "needs": {
    "cpu_millis": 1000,
    "ram_bytes": 0,
    "gpu": {
      "count": 0,
      "min_vram_mib": 0
    },
    "io": null,
    "pools": {}
  },
  "enqueued_ms": 5,
  "pid": 1,
  "boot_id": "b",
  "host": "h"
}"#;
        let entry: Entry = serde_json::from_str(legacy).unwrap();
        assert!(entry.meta.is_empty());
        assert!(entry.estimate.is_none() && entry.parent.is_none() && !entry.backfilled);
        assert!(entry.engine.is_empty());
        assert_eq!(serde_json::to_string_pretty(&entry).unwrap(), legacy);
    }

    #[test]
    fn a_nested_entry_holds_only_its_pools() {
        let q = query("n", "cpu=2,ram=1G,gpu=1,pool=lic", QueueClass::Batch)
            .with_parent(Some(LeaseParentRef::new("l", "p", 0)));
        let entry = Entry::ticket(&q, 1);
        let view = entry.lease_view();
        assert_eq!(view.needs, ResourceNeeds::new().with_pool("lic", 1));
        assert!(entry.waiting(Path::new("t.json")).nested);
        let plain = Entry::ticket(&q.clone().with_parent(None), 1);
        assert_eq!(plain.lease_view().needs, plain.needs);
    }

    #[test]
    fn try_lock_ledger_gives_up_when_the_lock_stays_held() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LEDGER_LOCK);
        let other = try_lock_file(&path).unwrap().expect("free");
        let started = std::time::Instant::now();
        let got = std::thread::scope(|s| {
            s.spawn(|| try_lock_ledger(dir.path(), Duration::from_millis(200)).map(|l| l.is_some()))
                .join()
                .unwrap()
        });
        assert!(!got.unwrap(), "held by another handle");
        assert!(started.elapsed() >= Duration::from_millis(200));
        drop(other);
        let got = std::thread::scope(|s| {
            s.spawn(|| try_lock_ledger(dir.path(), Duration::from_millis(200)).map(|l| l.is_some()))
                .join()
                .unwrap()
        });
        assert!(got.unwrap());
    }
}
