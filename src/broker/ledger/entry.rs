// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Ticket and lease files on disk, and the events log.

use super::{EVENTS, EVENTS_ROTATE_BYTES, TICKET_SCHEMA};
use crate::broker::host_admission::AdmissionQuery;
use crate::broker::queue_policy::{LeaseView, Waiting};
use crate::error::{Result, TrainError};
use crate::fslock;
use blut_types::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};
use blut_types::queue::{Estimate, QueueEntry, QueueEntryState};
use blut_types::sched::{LeaseParentRef, TicketMeta};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

// ── On-disk entries ────────────────────────────────────────────────────────

/// A ticket or lease file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Entry {
    pub(super) schema: String,
    pub(super) job_id: String,
    pub(super) node_idx: u32,
    pub(super) stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    pub(super) class: QueueClass,
    pub(super) needs: ResourceNeeds,
    pub(super) enqueued_ms: u64,
    pub(super) pid: u32,
    #[serde(default)]
    pub(super) boot_id: Option<String>,
    host: String,
    /// Holds of earlier layers (ambient rules, pause): a ticket carrying any
    /// keeps its place but reserves nothing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) holds: Vec<HoldReason>,
    /// The ledger's own last holds of a ticket, for queue views.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) ledger_holds: Vec<HoldReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) lease_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) admitted_ms: Option<u64>,
    /// GPU device indices a lease was granted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) gpu_devices: Vec<u32>,
    /// Legacy slot indices a lease flocks, per pool.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) legacy_slots: BTreeMap<String, Vec<u32>>,
    /// What the ticket carries besides class and needs (0.4).
    #[serde(default, skip_serializing_if = "TicketMeta::is_empty")]
    pub(super) meta: TicketMeta,
    /// The node's duration estimate (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) estimate: Option<Estimate>,
    /// The node's remaining critical path, ms (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cp_ms: Option<u64>,
    /// The node's declared hard timeout, ms (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) timeout_ms: Option<u64>,
    /// A lease admitted ahead of unheld tickets (0.4; leases only).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) backfilled: bool,
    /// The lease a nested launch runs under (0.4). Such an entry counts only
    /// its pools: its parent's lease holds its cpu, ram and GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) parent: Option<LeaseParentRef>,
    /// The blut that wrote the entry: version and code identity (0.4).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub(super) engine: String,
    /// The RAM (bytes) memory admission bills the node: its declared `ram=`
    /// raised to its step's measured peak, else that peak, else the default
    /// (docs/PARTICIPATION.md P14). `needs` keeps what was declared. Absent
    /// on an entry an older blut wrote: `needs.ram_bytes` is billed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) ram_billed: Option<u64>,
    /// The footprint-store key the node is billed and learned under
    /// (`broker::mem_admit::step_key`); absent for a node with no identity
    /// (it learns nothing) and on an entry an older blut wrote.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) ram_step: Option<String>,
}

/// `<version> <code identity, 12 hex digits>` of this binary, as entries
/// record it.
pub(super) fn engine_id() -> String {
    let digest: String = crate::framework::code_identity::current_digest()
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{} {digest}", env!("CARGO_PKG_VERSION"))
}

impl Entry {
    pub(super) fn ticket(q: &AdmissionQuery, enqueued_ms: u64) -> Self {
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
            ram_billed: None,
            ram_step: None,
        }
    }

    /// The same entry billed as [`HostLedger::ram_bill`](super::HostLedger)
    /// says: the bytes, and the step they are learned under.
    pub(super) fn with_ram_bill(mut self, bill: Option<(Option<String>, u64)>) -> Self {
        let (step, billed) = bill.unzip();
        self.ram_billed = billed;
        self.ram_step = step.flatten();
        self
    }

    pub(super) fn waiting(&self, path: &Path) -> Waiting {
        Waiting::new(stem(path), self.class, self.held_needs(), self.enqueued_ms)
            .with_held(!self.holds.is_empty())
            .with_meta(self.meta.clone())
            .with_estimate(self.estimate.clone())
            .with_cp_ms(self.cp_ms)
            .with_timeout_ms(self.timeout_ms)
            .with_nested(self.parent.is_some())
            .with_ram_estimated(
                self.parent.is_none() && self.ram_billed.is_some_and(|b| b > self.needs.ram_bytes),
            )
    }

    /// The needs this entry holds on the host: all of them, its RAM as
    /// billed, or only its pools when it is nested under a parent lease.
    fn held_needs(&self) -> ResourceNeeds {
        if self.parent.is_none() {
            let mut needs = self.needs.clone();
            if let Some(billed) = self.ram_billed {
                needs.ram_bytes = billed;
            }
            return needs;
        }
        let mut pools = ResourceNeeds::new();
        pools.pools = self.needs.pools.clone();
        pools
    }

    /// The lease as the policy sees it.
    pub(super) fn lease_view(&self) -> LeaseView {
        LeaseView {
            needs: self.held_needs(),
            class: Some(self.class),
            project: self.meta.project.clone(),
            admitted_ms: self.admitted_ms,
            p80_ms: p80_of(self.estimate.as_ref()),
            timeout_ms: self.timeout_ms,
            ..LeaseView::default()
        }
    }

    pub(super) fn to_queue_entry(&self, state: QueueEntryState) -> QueueEntry {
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

    pub(super) fn grant(&self) -> NodeResources {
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
pub(super) fn p80_of(estimate: Option<&Estimate>) -> Option<u64> {
    match estimate {
        Some(Estimate::Known { p80_ms, .. }) => Some(*p80_ms),
        _ => None,
    }
}

pub(super) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

pub(super) fn io_error(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

pub(super) fn stem(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub(super) fn lock_file_of(json: &Path) -> PathBuf {
    json.with_extension("lock")
}

/// `text` with every character outside `[A-Za-z0-9_.-]` replaced, for a
/// file name.
pub(super) fn file_safe(text: &str) -> String {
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
pub(super) fn read_entries(dir: &Path) -> Vec<(PathBuf, Entry)> {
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
pub(super) fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<()> {
    write_json_atomic_with(path, value, |tmp, body| std::fs::write(tmp, body))
}

/// [`write_json_atomic`] with the temp file write explicit (tests fail it).
pub(super) fn write_json_atomic_with(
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

pub(super) fn remove_entry_files(json: &Path) {
    let _ = std::fs::remove_file(json);
    let _ = std::fs::remove_file(lock_file_of(json));
}

/// Open (creating it) and lock `path` if it is free right now.
pub(super) fn try_lock_file(path: &Path) -> Result<Option<fslock::Guard>> {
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
pub(super) fn lock_held(path: &Path) -> bool {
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

pub(super) fn entry_alive(json: &Path, entry: &Entry) -> bool {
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
pub(super) fn append_line(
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
