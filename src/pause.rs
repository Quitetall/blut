// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pausing and resuming jobs and nodes (#142, P142-pause;
//! docs/GENERAL_RUNNER.md, "Pause").
//!
//! A pause is a durable record per node,
//! `<admission_state_dir>/pause/<job>/<node>.json` ([`PauseRecord`]), plus a
//! freeze of the node's systemd units through the cgroup freezer
//! ([`crate::containment::freezer`]). [`pause_job`] writes the records first
//! and then freezes, so a node that starts in between sees the record; the
//! executor reads the records and does the rest:
//!
//! - a node that has not been admitted yet waits before its admission, with
//!   its host-queue ticket filed, and reports `StageHeld` with rule `paused`;
//! - a running node reports `StagePaused` and `StageResumed`, and the time it
//!   spends paused does not count against its own soft and hard timeouts;
//! - a process a paused node starts waits in [`wait_until_unpaused`] before
//!   it is placed.
//!
//! A paused node keeps every admission it holds. [`unpause_job`] thaws the
//! units and then removes the records. No RBAC is applied, as for `blut
//! cancel`.
//!
//! A record says who paused the node ([`PauseOrigin`]): a person (`blut
//! pause`, the default and the only origin 0.3 knew) or presence (0.4
//! scheduling track, docs/HOST_SCHEDULING.md), which pauses one node at a
//! time with `pause_node_with` and resumes only its own records with
//! `unpause_origin`. The executor treats both alike: a paused node reports
//! `StagePaused` and `StageResumed`, and the paused time stays out of its
//! timeouts.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};
use crate::jobs::NodeScope;

/// Directory under `paths::admission_state_dir()` holding the pause records,
/// one subdirectory per job.
pub const PAUSE_DIR: &str = "pause";

/// How often a waiting or running node re-reads its pause record.
pub const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// File in the job directory listing `<node idx> <unit>` per line
/// (`jobs::record_systemd_unit_for_node`).
const UNITS_BY_NODE_FILE: &str = "systemd_units_by_node";

/// How long [`pause_job`] waits between two reads of the job's live units
/// before it trusts that no unit is still starting.
const SETTLE_ROUND: Duration = Duration::from_millis(200);

/// Upper bound on [`pause_job`]'s read-freeze rounds.
const MAX_FREEZE_ROUNDS: usize = 20;

/// One paused node: `<admission_state_dir>/pause/<job>/<node>.json`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PauseRecord {
    /// When the node was paused (Unix milliseconds).
    pub paused_unix_ms: u64,
    /// Who paused it, `user@host`.
    pub by: String,
    /// Why, as given to `blut pause --reason`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// The node's systemd units the pause froze, as `<name>.service`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub units: Vec<String>,
    /// Who paused it. Left out for a person's pause, so 0.3 records read
    /// and write back byte-identical.
    #[serde(default, skip_serializing_if = "PauseOrigin::is_manual")]
    pub origin: PauseOrigin,
    /// When the pause ends by itself (Unix milliseconds), if it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_unix_ms: Option<u64>,
}

/// Who paused a node.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PauseOrigin {
    /// A person, with `blut pause` or a UI.
    #[default]
    Manual,
    /// Presence froze it: the owner is at the machine and `resource` is
    /// under pressure (`signal` names the reading).
    Presence {
        /// The resource under pressure (`cpu`).
        resource: String,
        /// The reading that tripped (a PSI key, a rule name).
        signal: String,
    },
    /// Its parent's pause reached it: a nested launch under a node of
    /// `parent_job`, paused by `blut pause <parent_job>` or the TUI.
    Cascade {
        /// The job whose pause cascaded.
        parent_job: String,
    },
}

impl PauseOrigin {
    /// Whether a person paused it.
    pub fn is_manual(&self) -> bool {
        matches!(self, PauseOrigin::Manual)
    }

    /// A presence pause for `resource`, tripped by `signal`.
    pub fn presence(resource: impl Into<String>, signal: impl Into<String>) -> Self {
        PauseOrigin::Presence {
            resource: resource.into(),
            signal: signal.into(),
        }
    }

    /// A cascade pause from `parent_job`.
    pub fn cascade(parent_job: impl Into<String>) -> Self {
        PauseOrigin::Cascade {
            parent_job: parent_job.into(),
        }
    }

    /// Whether `self` and `other` are the same kind of origin (any two
    /// presence pauses are; two cascades only from the same parent job).
    #[allow(dead_code)] // read through unpause_origin
    fn same_kind(&self, other: &PauseOrigin) -> bool {
        match (self, other) {
            (PauseOrigin::Cascade { parent_job: a }, PauseOrigin::Cascade { parent_job: b }) => {
                a == b
            }
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }
}

impl PauseRecord {
    /// A record made now by this user on this host.
    pub fn new(reason: Option<String>) -> Self {
        Self {
            paused_unix_ms: now_unix_ms(),
            by: who(),
            reason,
            units: Vec::new(),
            origin: PauseOrigin::Manual,
            expires_unix_ms: None,
        }
    }

    /// Set the frozen units.
    pub fn with_units(mut self, units: Vec<String>) -> Self {
        self.units = units;
        self
    }

    /// Set who paused the node.
    pub fn with_origin(mut self, origin: PauseOrigin) -> Self {
        self.origin = origin;
        self
    }

    /// Set when the pause ends by itself.
    pub fn with_expires_unix_ms(mut self, at: Option<u64>) -> Self {
        self.expires_unix_ms = at;
        self
    }

    /// The reason the executor reports with `StagePaused` and the `paused`
    /// hold: the given reason, which for a presence pause always names
    /// presence.
    pub fn event_reason(&self) -> Option<String> {
        match &self.origin {
            PauseOrigin::Presence { resource, signal } => Some(match &self.reason {
                Some(reason) if reason.contains("presence") => reason.clone(),
                Some(reason) => format!("presence: {reason}"),
                None => format!("presence: {resource} pressure ({signal})"),
            }),
            PauseOrigin::Cascade { parent_job } => Some(
                self.reason
                    .clone()
                    .unwrap_or_else(|| format!("paused with {parent_job}, its parent job")),
            ),
            _ => self.reason.clone(),
        }
    }

    /// Stand-in for a record file that exists but does not parse: the node is
    /// still paused.
    fn unreadable() -> Self {
        Self {
            paused_unix_ms: 0,
            by: String::new(),
            reason: Some("unreadable pause record".into()),
            units: Vec::new(),
            origin: PauseOrigin::Manual,
            expires_unix_ms: None,
        }
    }
}

/// A paused node of some job ([`list_all`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PausedNode {
    /// The job id.
    pub job_id: String,
    /// The plan node index.
    pub node_idx: u32,
    /// Its record.
    pub record: PauseRecord,
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or_default()
}

/// `user@host` of this process.
fn who() -> String {
    let user = ["USER", "USERNAME", "LOGNAME"]
        .iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.trim().is_empty()))
        .unwrap_or_else(|| "unknown".into());
    format!("{}@{}", user.trim(), crate::host_identity::hostname())
}

/// A job id that names one directory: no separators, not `.` or `..`.
fn valid_job_id(job_id: &str) -> bool {
    !job_id.is_empty() && job_id != "." && job_id != ".." && !job_id.contains(['/', '\\', '\0'])
}

fn job_pause_dir(job_id: &str) -> Result<PathBuf> {
    if !valid_job_id(job_id) {
        return Err(TrainError::other(format!("not a job id: {job_id:?}")));
    }
    Ok(crate::paths::locate_admission_state_dir()?
        .join(PAUSE_DIR)
        .join(job_id))
}

fn record_path(job_id: &str, node: u32) -> Result<PathBuf> {
    Ok(job_pause_dir(job_id)?.join(format!("{node}.json")))
}

fn io_error(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Write (or replace) the pause record of node `node` of `job_id`,
/// atomically.
pub fn record_pause(job_id: &str, node: u32, record: &PauseRecord) -> Result<()> {
    let dir = job_pause_dir(job_id)?;
    std::fs::create_dir_all(&dir).map_err(|e| io_error(&dir, e))?;
    let path = dir.join(format!("{node}.json"));
    let tmp = dir.join(format!(".{node}.json.tmp-{}", std::process::id()));
    let body = serde_json::to_vec_pretty(record)
        .map_err(|e| TrainError::other(format!("encode pause record: {e}")))?;
    std::fs::write(&tmp, body).map_err(|e| io_error(&tmp, e))?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io_error(&path, e)
    })
}

/// The pause record of node `node` of `job_id`, if it is paused.
pub fn read_pause(job_id: &str, node: u32) -> Result<Option<PauseRecord>> {
    let path = record_path(job_id, node)?;
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| TrainError::other(format!("pause record {}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_error(&path, e)),
    }
}

/// Remove the pause record of one node of `job_id`, or with `None` every
/// record of the job. Removing what is not there succeeds.
pub fn clear_pause(job_id: &str, node: Option<u32>) -> Result<()> {
    let dir = job_pause_dir(job_id)?;
    let removed = match node {
        Some(node) => {
            let path = dir.join(format!("{node}.json"));
            let removed = std::fs::remove_file(&path).map_err(|e| (path, e));
            // The job's directory goes with its last record.
            let _ = std::fs::remove_dir(&dir);
            removed
        }
        None => std::fs::remove_dir_all(&dir).map_err(|e| (dir.clone(), e)),
    };
    match removed {
        Ok(()) => Ok(()),
        Err((_, e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err((path, e)) => Err(io_error(&path, e)),
    }
}

/// The nodes of `job_id` that are paused, in ascending order.
pub fn paused_nodes(job_id: &str) -> Result<Vec<u32>> {
    let dir = job_pause_dir(job_id)?;
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io_error(&dir, e)),
    };
    let mut nodes: Vec<u32> = entries
        .flatten()
        .filter_map(|entry| {
            entry
                .file_name()
                .to_str()?
                .strip_suffix(".json")?
                .parse::<u32>()
                .ok()
        })
        .collect();
    nodes.sort_unstable();
    Ok(nodes)
}

/// Whether node `node` of `job_id` is paused. A record that cannot be looked
/// up (no state directory) reads as not paused.
pub fn is_paused(job_id: &str, node: u32) -> bool {
    record_path(job_id, node).is_ok_and(|path| path.is_file())
}

/// Every paused node of every job, ordered by job and node.
pub fn list_all() -> Result<Vec<PausedNode>> {
    let root = crate::paths::locate_admission_state_dir()?.join(PAUSE_DIR);
    let entries = match std::fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io_error(&root, e)),
    };
    let mut jobs: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|job| valid_job_id(job))
        .collect();
    jobs.sort();
    let mut out = Vec::new();
    for job_id in jobs {
        for node_idx in paused_nodes(&job_id)? {
            if let Some(record) = read_pause(&job_id, node_idx)? {
                out.push(PausedNode {
                    job_id: job_id.clone(),
                    node_idx,
                    record,
                });
            }
        }
    }
    Ok(out)
}

/// The record of a node as a watcher sees it: `None` when not paused, a
/// stand-in when the file exists but does not parse.
fn current_record(job_id: &str, node: u32) -> Option<PauseRecord> {
    let path = record_path(job_id, node).ok()?;
    let bytes = std::fs::read(path).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap_or_else(|_| PauseRecord::unreadable()))
}

/// A change [`PauseWatch::changed`] saw.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PauseChange {
    /// The node was paused, with this record.
    Paused(PauseRecord),
    /// The node's record is gone.
    Resumed,
}

/// Watches one node's pause record ([`watch`]). It reads the record at most
/// once per [`POLL_INTERVAL`], however often [`changed`](Self::changed) is
/// called or dropped.
#[non_exhaustive]
#[derive(Debug)]
pub struct PauseWatch {
    job_id: String,
    node: u32,
    current: Option<PauseRecord>,
    next_poll: tokio::time::Instant,
}

/// Watch node `node` of `job_id`. The state is read once now; the next read
/// is one [`POLL_INTERVAL`] later.
pub fn watch(job_id: &str, node: u32) -> PauseWatch {
    PauseWatch {
        job_id: job_id.to_string(),
        node,
        current: current_record(job_id, node),
        next_poll: tokio::time::Instant::now() + POLL_INTERVAL,
    }
}

impl PauseWatch {
    /// Whether the node was paused at the last read.
    pub fn is_paused(&self) -> bool {
        self.current.is_some()
    }

    /// The record seen at the last read.
    pub fn record(&self) -> Option<&PauseRecord> {
        self.current.as_ref()
    }

    /// Wait until the node is paused or resumed. Cancel safe: dropping the
    /// future loses no change, and the next call keeps the poll schedule.
    pub async fn changed(&mut self) -> PauseChange {
        loop {
            tokio::time::sleep_until(self.next_poll).await;
            // Rescheduled before the read: a read abandoned half way (the
            // future dropped) still counts against the once-a-second budget.
            self.next_poll = tokio::time::Instant::now() + POLL_INTERVAL;
            let job_id = self.job_id.clone();
            let node = self.node;
            let now = tokio::task::spawn_blocking(move || current_record(&job_id, node))
                .await
                .unwrap_or(None);
            match (self.current.is_some(), now) {
                (false, Some(record)) => {
                    self.current = Some(record.clone());
                    return PauseChange::Paused(record);
                }
                (true, None) => {
                    self.current = None;
                    return PauseChange::Resumed;
                }
                (true, Some(record)) => self.current = Some(record),
                (false, None) => {}
            }
        }
    }
}

/// Wait while the node in `scope` of job `job_id` is paused: a process a
/// paused node starts is placed only once it is unpaused. Returns at once
/// when either is unknown or the node is not paused.
pub async fn wait_until_unpaused(job_id: Option<&str>, scope: Option<&NodeScope>) -> Result<()> {
    let (Some(job_id), Some(scope)) = (job_id, scope) else {
        return Ok(());
    };
    let mut watch = watch(job_id, scope.node_idx);
    if watch.is_paused() {
        tracing::info!(
            "node {} of job {job_id} is paused; its process starts once it is unpaused",
            scope.node_idx
        );
    }
    while watch.is_paused() {
        watch.changed().await;
    }
    Ok(())
}

// ── Executor side ─────────────────────────────────────────────────────

/// Paused time of one running node (#142): the executor adds it to the
/// node's soft and hard deadlines, so pausing never times a node out.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PauseClock {
    paused_since: Option<Instant>,
    paused_total: Duration,
}

impl PauseClock {
    /// Start a paused interval at `at` (no-op while one is open).
    pub(crate) fn pause(&mut self, at: Instant) {
        self.paused_since.get_or_insert(at);
    }

    /// Close the open interval at `at`; returns its length.
    pub(crate) fn resume(&mut self, at: Instant) -> Duration {
        match self.paused_since.take() {
            Some(since) => {
                let interval = at.saturating_duration_since(since);
                self.paused_total += interval;
                interval
            }
            None => Duration::ZERO,
        }
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.paused_since.is_some()
    }

    /// Paused time up to `now`, the open interval included.
    pub(crate) fn paused_total(&self, now: Instant) -> Duration {
        self.paused_total
            + self
                .paused_since
                .map_or(Duration::ZERO, |since| now.saturating_duration_since(since))
    }
}

/// The pause state of one running node, as the executor's timeout loop sees
/// it: a [`PauseWatch`], the [`PauseClock`] and the status hub its
/// `StagePaused` / `StageResumed` events go to.
pub(crate) struct NodePause {
    watch: PauseWatch,
    clock: PauseClock,
    status: Arc<crate::framework::status::StatusHub>,
    node_idx: u32,
    stage_name: String,
}

impl NodePause {
    pub(crate) fn new(
        job_id: &str,
        node_idx: u32,
        stage_name: &str,
        status: Arc<crate::framework::status::StatusHub>,
    ) -> Self {
        Self {
            watch: watch(job_id, node_idx),
            clock: PauseClock::default(),
            status,
            node_idx,
            stage_name: stage_name.to_string(),
        }
    }

    /// A node already paused when its run starts says so at once.
    pub(crate) fn start(&mut self, now: Instant) {
        if let Some(record) = self.watch.record().cloned() {
            self.paused(now, record);
        }
    }

    pub(crate) fn is_paused(&self) -> bool {
        self.clock.is_paused()
    }

    pub(crate) fn paused_total(&self, now: Instant) -> Duration {
        self.clock.paused_total(now)
    }

    fn paused(&mut self, now: Instant, record: PauseRecord) {
        self.clock.pause(now);
        self.status
            .emit(crate::framework::status::StageEvent::StagePaused {
                node_idx: self.node_idx,
                stage_name: self.stage_name.clone(),
                reason: record.event_reason(),
            });
    }

    /// Wait for the next pause or resume and report it. Cancel safe.
    pub(crate) async fn next(&mut self) {
        match self.watch.changed().await {
            PauseChange::Paused(record) => self.paused(Instant::now(), record),
            PauseChange::Resumed => {
                let interval = self.clock.resume(Instant::now());
                self.status
                    .emit(crate::framework::status::StageEvent::StageResumed {
                        node_idx: self.node_idx,
                        stage_name: self.stage_name.clone(),
                        paused_ms: u64::try_from(interval.as_millis()).unwrap_or(u64::MAX),
                    });
            }
        }
    }
}

/// Why [`hold_while_paused`] stopped waiting before the node was unpaused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateStop {
    /// The plan was cancelled.
    Cancelled,
    /// The plan deadline passed.
    Deadline,
}

/// The executor's pause gate for a node that has not been admitted yet. When
/// the node is paused: file its ticket with the host (`host`, so it keeps its
/// place in the queue), report `StageHeld` with rule `paused` and the
/// record's reason, and wait until the record is gone, the plan is cancelled
/// or `deadline` passes (then the ticket is withdrawn). Returns at once when
/// the node is not paused.
///
/// Without host admission no later event replaces the `paused` hold, so an
/// unpaused node reports `StageAdmitted` (no grant) itself; with it, the
/// host admission that follows does.
pub(crate) async fn hold_while_paused(
    job_id: &str,
    node_idx: u32,
    stage_name: &str,
    host: Option<(
        Arc<dyn crate::broker::host_admission::HostAdmission>,
        crate::broker::host_admission::AdmissionQuery,
    )>,
    status: &crate::framework::status::StatusHub,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<Instant>,
) -> std::result::Result<(), GateStop> {
    use crate::framework::status::StageEvent;
    use blut_types::admission::{HoldKind, HoldReason};

    let mut watch = watch(job_id, node_idx);
    let Some(record) = watch.record().cloned() else {
        return Ok(());
    };
    let started = Instant::now();
    if let Some((host, query)) = host.clone() {
        let filed = tokio::task::spawn_blocking(move || host.enqueue(&query)).await;
        if let Err(e) = filed {
            tracing::warn!("file the host-queue ticket of paused node {node_idx}: {e}");
        }
    }
    let mut hold = HoldReason::new("paused", HoldKind::Paused);
    if let Some(reason) = record.event_reason() {
        hold = hold.with_reason(reason);
    }
    if record.paused_unix_ms > 0 {
        hold = hold.with_observed_unix_ms(record.paused_unix_ms);
    }
    status.emit(StageEvent::StageHeld {
        node_idx,
        stage_name: stage_name.to_string(),
        hold: vec![hold],
    });
    tracing::info!("node {node_idx} ({stage_name}) of job {job_id} is paused; it waits");
    let withdraw = || async {
        if let Some((host, query)) = host.clone()
            && let Err(e) = tokio::task::spawn_blocking(move || host.withdraw(&query)).await
        {
            tracing::warn!("withdraw the host-queue ticket of paused node {node_idx}: {e}");
        }
    };
    let deadline = deadline.map(tokio::time::Instant::from_std);
    while watch.is_paused() {
        tokio::select! {
            _ = cancel.cancelled() => {
                withdraw().await;
                return Err(GateStop::Cancelled);
            }
            _ = async {
                match deadline {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            } => {
                withdraw().await;
                return Err(GateStop::Deadline);
            }
            _ = watch.changed() => {}
        }
    }
    if host.is_none() {
        status.emit(StageEvent::StageAdmitted {
            node_idx,
            stage_name: stage_name.to_string(),
            waited_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            grant: None,
            profile: None,
        });
    }
    Ok(())
}

// ── pause_job / unpause_job ─────────────────────────────────────────────

/// What [`pause_job`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PauseReport {
    /// Nodes paused by this call.
    pub(crate) paused: Vec<u32>,
    /// Nodes that were paused already.
    pub(crate) already: Vec<u32>,
    /// Units frozen, as `<name>.service`.
    pub(crate) frozen: Vec<String>,
    /// Paused nodes that run but have no frozen unit: a stage running inside
    /// the BLUT process keeps running; only a process it starts later waits.
    pub(crate) unfrozen_running: Vec<u32>,
}

/// What [`unpause_job`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct UnpauseReport {
    /// Nodes unpaused.
    pub(crate) nodes: Vec<u32>,
    /// Units thawed, as `<name>.service`.
    pub(crate) thawed: Vec<String>,
}

/// Pause job `job_id`, or one node of it, with an optional reason. The
/// freezer self-test runs first and a failure refuses; then the records are
/// written, then the live systemd units are frozen. A failure rolls back
/// what this call did. A whole-job pause also pauses each nested child
/// (`pause_children`), as `blut pause` does.
pub fn pause_job(job_id: &str, node: Option<u32>, reason: Option<String>) -> anyhow::Result<()> {
    pause_job_report(job_id, node, reason.clone())?;
    if node.is_none() {
        for (child, result) in pause_children(job_id, reason) {
            if let Err(e) = result {
                tracing::warn!("pause {child}, nested under {job_id}: {e:#}");
            }
        }
    }
    Ok(())
}

/// Resume job `job_id`, or one node of it: thaw its live systemd units, then
/// remove the records. A whole-job unpause also resumes what its pause
/// cascaded to (`unpause_children`), as `blut resume` does.
pub fn unpause_job(job_id: &str, node: Option<u32>) -> anyhow::Result<()> {
    unpause_job_report(job_id, node)?;
    if node.is_none() {
        for (child, result) in unpause_children(job_id) {
            if let Err(e) = result {
                tracing::warn!("unpause {child}, nested under {job_id}: {e:#}");
            }
        }
    }
    Ok(())
}

/// Pause each nested child of `job_id` (one level down,
/// [`crate::broker::nested::children_of`]) as a whole job, with origin
/// [`PauseOrigin::Cascade`]. A child's node that is paused already keeps
/// its own record. Each child's result, in the order the children were
/// filed.
pub(crate) fn pause_children(
    job_id: &str,
    reason: Option<String>,
) -> Vec<(String, anyhow::Result<PauseReport>)> {
    crate::broker::nested::children_of(job_id)
        .into_iter()
        .map(|child| {
            let record = PauseRecord::new(reason.clone()).with_origin(PauseOrigin::cascade(job_id));
            let result = pause_job_as(&child, None, record);
            (child, result)
        })
        .collect()
}

/// Resume the nodes of each nested child of `job_id` that its pause
/// cascaded to ([`unpause_origin`] with [`PauseOrigin::Cascade`]). A node
/// the child's own user paused stays paused. Each child's result, with
/// empty `nodes` when nothing of it was cascade-paused.
pub(crate) fn unpause_children(job_id: &str) -> Vec<(String, anyhow::Result<UnpauseReport>)> {
    let origin = PauseOrigin::cascade(job_id);
    crate::broker::nested::children_of(job_id)
        .into_iter()
        .map(|child| {
            let result = paused_nodes(&child)
                .map_err(anyhow::Error::from)
                .and_then(|nodes| {
                    let mut report = UnpauseReport::default();
                    for n in nodes {
                        let one = unpause_origin(&child, n, &origin)?;
                        report.nodes.extend(one.nodes);
                        report.thawed.extend(one.thawed);
                    }
                    Ok(report)
                });
            (child, result)
        })
        .collect()
}

/// The plan, when the job recorded one, with each node's folded status.
fn plan_status(
    job_dir: &Path,
) -> Option<(
    crate::framework::graph::PlanGraph,
    Vec<crate::framework::graph::NodeObservation>,
)> {
    let plan = crate::framework::graph::PlanGraph::read_from(job_dir)?;
    let lines = crate::jobs::read_status_lines_at(job_dir).unwrap_or_default();
    let observed = crate::framework::graph::fold_job(&plan, &lines);
    Some((plan, observed))
}

fn is_terminal(observed: &[crate::framework::graph::NodeObservation], idx: usize) -> bool {
    observed
        .get(idx)
        .and_then(|o| o.status)
        .is_some_and(crate::framework::graph::NodeStatus::is_terminal)
}

/// Node indices with a systemd unit recorded in the job directory.
fn nodes_with_units(job_dir: &Path) -> BTreeSet<u32> {
    std::fs::read_to_string(job_dir.join(UNITS_BY_NODE_FILE))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| line.trim().split_once(' ')?.0.parse::<u32>().ok())
        .collect()
}

/// The nodes a whole-job pause covers: every unfinished node of the recorded
/// plan, and every node with a recorded systemd unit that is not finished.
fn job_nodes(job_dir: &Path) -> Vec<u32> {
    let status = plan_status(job_dir);
    let mut nodes = BTreeSet::new();
    if let Some((plan, observed)) = &status {
        nodes.extend(
            plan.nodes
                .iter()
                .filter(|n| !is_terminal(observed, n.idx))
                .filter_map(|n| u32::try_from(n.idx).ok()),
        );
    }
    nodes.extend(nodes_with_units(job_dir).into_iter().filter(|&idx| {
        status
            .as_ref()
            .is_none_or(|(_, observed)| !is_terminal(observed, idx as usize))
    }));
    nodes.into_iter().collect()
}

fn live_units(job_id: &str, node: Option<u32>) -> Result<Vec<String>> {
    match node {
        Some(node) => crate::jobs::live_systemd_units_for_node(job_id, node),
        None => crate::jobs::live_systemd_units(job_id),
    }
}

/// Freeze the live units of `job_id` (or of one node), re-reading the unit
/// records until two reads in a row show no unit left to freeze: a node that
/// passed its pause check just before the records were written records its
/// unit before starting it. On failure, the error and the units frozen so
/// far.
fn freeze_until_stable(
    job_id: &str,
    node: Option<u32>,
) -> std::result::Result<Vec<String>, (anyhow::Error, Vec<String>)> {
    let mut frozen: Vec<String> = Vec::new();
    let mut quiet = 0;
    for _ in 0..MAX_FREEZE_ROUNDS {
        let live = match live_units(job_id, node) {
            Ok(live) => live,
            Err(e) => {
                return Err((
                    anyhow!("cannot list the systemd units of {job_id}: {e}"),
                    frozen,
                ));
            }
        };
        let fresh: Vec<String> = live.into_iter().filter(|u| !frozen.contains(u)).collect();
        if fresh.is_empty() {
            quiet += 1;
            if quiet >= 2 {
                break;
            }
            std::thread::sleep(SETTLE_ROUND);
            continue;
        }
        quiet = 0;
        for unit in fresh {
            match crate::containment::freezer::freeze(&unit) {
                Ok(()) => frozen.push(unit),
                Err(e) => {
                    // A unit that stopped between the read and the freeze is
                    // not a failure; one that still runs is.
                    let gone = live_units(job_id, node).is_ok_and(|live| !live.contains(&unit));
                    if !gone {
                        return Err((anyhow!("could not freeze {unit}: {e}"), frozen));
                    }
                }
            }
        }
    }
    Ok(frozen)
}

pub(crate) fn pause_job_report(
    job_id: &str,
    node: Option<u32>,
    reason: Option<String>,
) -> anyhow::Result<PauseReport> {
    pause_job_as(job_id, node, PauseRecord::new(reason))
}

/// [`pause_job_report`] with the record to write (its origin, its reason):
/// the freezer self-test, the records, then the settled freeze.
pub(crate) fn pause_job_as(
    job_id: &str,
    node: Option<u32>,
    record: PauseRecord,
) -> anyhow::Result<PauseReport> {
    if !valid_job_id(job_id) {
        bail!("not a job id: {job_id:?}");
    }
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    if !job_dir.is_dir() {
        bail!("no job {job_id}. Run `blut jobs` to list.");
    }
    if let Ok(
        state @ (crate::jobs::JobState::Done
        | crate::jobs::JobState::Failed
        | crate::jobs::JobState::Cancelled),
    ) = crate::jobs::read_state(job_id)
    {
        bail!(
            "job {job_id} already finished ({}); nothing to pause",
            state.as_str()
        );
    }
    let nodes = match node {
        Some(node) => {
            if let Some((plan, _)) = plan_status(&job_dir)
                && node as usize >= plan.nodes.len()
            {
                bail!(
                    "job {job_id} has no node {node} (its plan has {} nodes)",
                    plan.nodes.len()
                );
            }
            vec![node]
        }
        None => job_nodes(&job_dir),
    };
    if nodes.is_empty() {
        bail!("job {job_id} has no unfinished node to pause");
    }
    crate::containment::freezer::ensure_self_test()
        .map_err(|e| anyhow!("cannot pause {job_id}: {e}"))?;
    pause_nodes(job_id, &nodes, node, &record, FreezeMode::Settle)
}

/// How a pause freezes the node's units.
#[allow(dead_code)] // Once is read by S2c-tick-freeze
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FreezeMode {
    /// `blut pause`: freeze, then re-read the units until no new one shows
    /// up (up to 20 rounds of 200 ms, each `systemctl` call bounded by the
    /// freezer's own 15 s and 5 s waits).
    Settle,
    /// The presence tick: read the node's live units once and freeze each
    /// within `call_timeout`. Any failure thaws what it froze and removes
    /// the record. It never runs the freezer self-test: it needs a passed
    /// one cached for this boot, and is an error otherwise.
    Once {
        /// The bound of each read and each freeze.
        call_timeout: Duration,
    },
}

/// One node's pause as [`pause_node_with`] takes it.
#[allow(dead_code)] // read by S2c-tick-freeze
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PauseRequest {
    pub(crate) reason: Option<String>,
    pub(crate) origin: PauseOrigin,
    pub(crate) expires_unix_ms: Option<u64>,
    pub(crate) freeze: FreezeMode,
}

#[allow(dead_code)] // read by S2c-tick-freeze
impl PauseRequest {
    /// A pause by `origin`, settled like `blut pause`, with no reason and
    /// no expiry.
    pub(crate) fn new(origin: PauseOrigin) -> Self {
        Self {
            reason: None,
            origin,
            expires_unix_ms: None,
            freeze: FreezeMode::Settle,
        }
    }

    /// Set the reason.
    pub(crate) fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    /// Set the expiry.
    pub(crate) fn with_expires_unix_ms(mut self, at: u64) -> Self {
        self.expires_unix_ms = Some(at);
        self
    }

    /// Set the freeze mode.
    pub(crate) fn with_freeze(mut self, freeze: FreezeMode) -> Self {
        self.freeze = freeze;
        self
    }
}

/// Whether a freezer self-test passed in this boot, as
/// `<admission_state_dir>/freezer_selftest.json` caches it. Nothing is run.
#[allow(dead_code)] // read through pause_node_with
fn self_test_passed_this_boot() -> bool {
    let Some(boot) = crate::host_identity::boot_id() else {
        return false;
    };
    let Ok(dir) = crate::paths::locate_admission_state_dir() else {
        return false;
    };
    std::fs::read(dir.join(crate::containment::freezer::SELFTEST_CACHE_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|record| {
            record.get("ok").and_then(serde_json::Value::as_bool) == Some(true)
                && record.get("boot_id").and_then(serde_json::Value::as_str) == Some(boot.as_str())
        })
}

/// Pause node `node` of `job_id` as `req` asks: write its record, then
/// freeze its live units. The record comes first, as for `blut pause`, so
/// the executor sees a presence pause exactly like a manual one. A node
/// that is paused already is left as it is (`already`). A failure thaws
/// what was frozen and removes the record.
#[allow(dead_code)] // read by S2c-tick-freeze
pub(crate) fn pause_node_with(
    job_id: &str,
    node: u32,
    req: &PauseRequest,
) -> anyhow::Result<PauseReport> {
    if !valid_job_id(job_id) {
        bail!("not a job id: {job_id:?}");
    }
    if matches!(req.freeze, FreezeMode::Once { .. }) && !self_test_passed_this_boot() {
        bail!(
            "cannot pause node {node} of {job_id}: no freezer self-test has passed in this boot \
             (`blut pause` runs one; a presence freeze never does)"
        );
    }
    let record = PauseRecord::new(req.reason.clone())
        .with_origin(req.origin.clone())
        .with_expires_unix_ms(req.expires_unix_ms);
    pause_nodes(job_id, &[node], Some(node), &record, req.freeze)
}

/// Resume node `node` of `job_id` when `origin` paused it: thaw its live
/// units, then remove the record. A record of another origin (a person's
/// pause, when presence resumes) stays as it is, and so does its freeze.
#[allow(dead_code)] // read by S2c-tick-freeze
pub(crate) fn unpause_origin(
    job_id: &str,
    node: u32,
    origin: &PauseOrigin,
) -> anyhow::Result<UnpauseReport> {
    if !valid_job_id(job_id) {
        bail!("not a job id: {job_id:?}");
    }
    let mut report = UnpauseReport::default();
    let Some(record) = read_pause(job_id, node)? else {
        return Ok(report);
    };
    if !record.origin.same_kind(origin) {
        return Ok(report);
    }
    let live = live_units(job_id, Some(node))
        .map_err(|e| anyhow!("cannot list the systemd units of {job_id}: {e}"))?;
    for unit in live {
        crate::containment::freezer::thaw(&unit)
            .map_err(|e| anyhow!("could not thaw {unit} of {job_id}: {e}"))?;
        report.thawed.push(unit);
    }
    clear_pause(job_id, Some(node))?;
    report.nodes.push(node);
    Ok(report)
}

/// Run `f` on its own thread and wait at most `timeout` for it. `None` when
/// it did not finish in time; it then finishes on its own, and `abandoned`
/// gets its result.
fn within<T: Send + 'static>(
    timeout: Duration,
    f: impl FnOnce() -> T + Send + 'static,
    abandoned: impl FnOnce(T) + Send + 'static,
) -> Option<T> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        if let Err(unsent) = tx.send(f()) {
            abandoned(unsent.0);
        }
    });
    rx.recv_timeout(timeout).ok()
}

/// [`FreezeMode::Once`]: read the node's live units once and freeze each
/// within `timeout`. On failure, the error and the units frozen (or maybe
/// frozen) so far.
fn freeze_once(
    job_id: &str,
    node: u32,
    timeout: Duration,
) -> std::result::Result<Vec<String>, (anyhow::Error, Vec<String>)> {
    let job = job_id.to_string();
    let live = match within(timeout, move || live_units(&job, Some(node)), |_| {}) {
        Some(Ok(live)) => live,
        Some(Err(e)) => {
            return Err((
                anyhow!("cannot list the systemd units of {job_id}: {e}"),
                Vec::new(),
            ));
        }
        None => {
            return Err((
                anyhow!("listing the systemd units of {job_id} took over {timeout:?}"),
                Vec::new(),
            ));
        }
    };
    let mut frozen = Vec::new();
    for unit in live {
        let target = unit.clone();
        let late = unit.clone();
        let done = within(
            timeout,
            move || crate::containment::freezer::freeze(&target),
            // A freeze that finished after we gave up is undone.
            move |result| {
                if result.is_ok() {
                    crate::containment::freezer::thaw_all(&[late]);
                }
            },
        );
        match done {
            Some(Ok(())) => frozen.push(unit),
            Some(Err(e)) => return Err((anyhow!("could not freeze {unit}: {e}"), frozen)),
            None => {
                frozen.push(unit.clone());
                return Err((anyhow!("freezing {unit} took over {timeout:?}"), frozen));
            }
        }
    }
    Ok(frozen)
}

/// Pause `nodes` of `job_id` (`scope` is the one node, or `None` for the
/// whole job): the records first, so a node that starts from now on sees
/// them, then the freeze `mode` asks for, then each record names the units
/// it froze. A failure rolls back what this call did.
fn pause_nodes(
    job_id: &str,
    nodes: &[u32],
    scope: Option<u32>,
    record: &PauseRecord,
    mode: FreezeMode,
) -> anyhow::Result<PauseReport> {
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    let mut report = PauseReport::default();
    for &n in nodes {
        if is_paused(job_id, n) {
            report.already.push(n);
            continue;
        }
        if let Err(e) = record_pause(job_id, n, record) {
            rollback(job_id, &report.paused, &[]);
            return Err(anyhow!("cannot pause {job_id}: {e}"));
        }
        report.paused.push(n);
    }
    if report.paused.is_empty() && matches!(mode, FreezeMode::Once { .. }) {
        // Paused already, by someone else: leave it as it is.
        return Ok(report);
    }

    // Then freeze what runs.
    report.frozen = match mode {
        FreezeMode::Settle => match freeze_until_stable(job_id, scope) {
            Ok(frozen) => frozen,
            Err((e, frozen)) => {
                rollback(job_id, &report.paused, &frozen);
                return Err(e.context(format!("pause {job_id} rolled back")));
            }
        },
        FreezeMode::Once { call_timeout } => {
            let node = scope.ok_or_else(|| anyhow!("a single freeze pauses one node"))?;
            match freeze_once(job_id, node, call_timeout) {
                Ok(frozen) => frozen,
                Err((e, frozen)) => {
                    // Bounded: one thaw call, no settling.
                    crate::containment::freezer::thaw_all(&frozen);
                    rollback(job_id, &report.paused, &[]);
                    return Err(e.context(format!("pause {job_id} rolled back")));
                }
            }
        }
    };

    // Record which units each node had frozen.
    let observed = plan_status(&job_dir).map(|(_, observed)| observed);
    for &n in report.paused.iter().chain(&report.already) {
        let units: Vec<String> = crate::jobs::systemd_units_for_node(job_id, n)
            .unwrap_or_default()
            .into_iter()
            .map(|unit| format!("{unit}.service"))
            .filter(|unit| report.frozen.contains(unit))
            .collect();
        let running = observed.as_ref().is_some_and(|observed| {
            observed.get(n as usize).and_then(|o| o.status)
                == Some(crate::framework::graph::NodeStatus::Running)
        });
        if running && units.is_empty() {
            report.unfrozen_running.push(n);
        }
        if report.paused.contains(&n)
            && !units.is_empty()
            && let Err(e) = record_pause(job_id, n, &record.clone().with_units(units))
        {
            tracing::warn!("record the frozen units of node {n} of {job_id}: {e}");
        }
    }
    Ok(report)
}

/// Undo a failed pause: thaw what it froze and remove the records it wrote.
fn rollback(job_id: &str, written: &[u32], frozen: &[String]) {
    for unit in frozen {
        if let Err(e) = crate::containment::freezer::thaw(unit) {
            tracing::warn!("roll back the pause of {job_id}: thaw {unit}: {e}");
        }
    }
    for &n in written {
        if let Err(e) = clear_pause(job_id, Some(n)) {
            tracing::warn!("roll back the pause of {job_id}: node {n}: {e}");
        }
    }
}

pub(crate) fn unpause_job_report(job_id: &str, node: Option<u32>) -> anyhow::Result<UnpauseReport> {
    if !valid_job_id(job_id) {
        bail!("not a job id: {job_id:?}");
    }
    let nodes = match node {
        Some(node) if is_paused(job_id, node) => vec![node],
        Some(node) => bail!("node {node} of job {job_id} is not paused"),
        None => paused_nodes(job_id)?,
    };
    if nodes.is_empty() {
        bail!("job {job_id} is not paused");
    }
    let live = live_units(job_id, node)
        .map_err(|e| anyhow!("cannot list the systemd units of {job_id}: {e}"))?;
    let mut report = UnpauseReport {
        nodes,
        thawed: Vec::new(),
    };
    for unit in live {
        crate::containment::freezer::thaw(&unit)
            .map_err(|e| anyhow!("could not thaw {unit} of {job_id}: {e}"))?;
        report.thawed.push(unit);
    }
    // Thawed first, then the records go: a waiting node starts only now.
    clear_pause(job_id, node)?;
    Ok(report)
}

#[cfg(test)]
// The async tests hold TEST_ENV_LOCK (a std Mutex) across `.await`, as the
// other env-pinning tests do; it is never contended by real async work.
#[allow(clippy::await_holding_lock)]
mod tests {
    use super::*;

    /// Points `$BLUT_ADMISSION_DIR` at a temp dir while held.
    struct StateDir {
        dir: tempfile::TempDir,
        prev: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl StateDir {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let prev = std::env::var_os("BLUT_ADMISSION_DIR");
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var("BLUT_ADMISSION_DIR", dir.path()) };
            Self {
                dir,
                prev,
                _lock: lock,
            }
        }
    }

    impl Drop for StateDir {
        fn drop(&mut self) {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match self.prev.take() {
                    Some(v) => std::env::set_var("BLUT_ADMISSION_DIR", v),
                    None => std::env::remove_var("BLUT_ADMISSION_DIR"),
                }
            }
        }
    }

    #[test]
    fn records_round_trip_and_clear() {
        let state = StateDir::new();
        assert!(paused_nodes("job-a").unwrap().is_empty());
        assert!(!is_paused("job-a", 0));
        let record =
            PauseRecord::new(Some("disk full".into())).with_units(vec!["u.service".into()]);
        record_pause("job-a", 2, &record).unwrap();
        record_pause("job-a", 0, &PauseRecord::new(None)).unwrap();
        record_pause("job-b", 1, &PauseRecord::new(None)).unwrap();
        assert!(state.dir.path().join("pause/job-a/2.json").is_file());
        assert_eq!(paused_nodes("job-a").unwrap(), vec![0, 2]);
        assert!(is_paused("job-a", 2));
        assert_eq!(read_pause("job-a", 2).unwrap(), Some(record.clone()));
        assert!(record.by.contains('@'), "by is user@host: {}", record.by);
        let all: Vec<(String, u32)> = list_all()
            .unwrap()
            .into_iter()
            .map(|p| (p.job_id, p.node_idx))
            .collect();
        assert_eq!(
            all,
            vec![
                ("job-a".into(), 0),
                ("job-a".into(), 2),
                ("job-b".into(), 1)
            ]
        );

        clear_pause("job-a", Some(2)).unwrap();
        assert_eq!(paused_nodes("job-a").unwrap(), vec![0]);
        clear_pause("job-a", None).unwrap();
        assert!(paused_nodes("job-a").unwrap().is_empty());
        assert!(!state.dir.path().join("pause/job-a").exists());
        clear_pause("job-a", None).unwrap();
        clear_pause("job-a", Some(7)).unwrap();
    }

    #[test]
    fn job_ids_that_are_not_one_directory_are_refused() {
        let _state = StateDir::new();
        for bad in ["", ".", "..", "a/b", "a\\b"] {
            assert!(
                record_pause(bad, 0, &PauseRecord::new(None)).is_err(),
                "{bad:?}"
            );
            assert!(!is_paused(bad, 0));
        }
        // Temp job dirs start with a dot; those are fine.
        record_pause(".tmpAbc", 0, &PauseRecord::new(None)).unwrap();
        assert!(is_paused(".tmpAbc", 0));
    }

    #[test]
    fn the_clock_counts_closed_and_open_intervals() {
        let t0 = Instant::now();
        let mut clock = PauseClock::default();
        assert_eq!(clock.paused_total(t0), Duration::ZERO);
        clock.pause(t0);
        clock.pause(t0 + Duration::from_secs(1));
        assert!(clock.is_paused());
        assert_eq!(
            clock.paused_total(t0 + Duration::from_secs(2)),
            Duration::from_secs(2)
        );
        assert_eq!(
            clock.resume(t0 + Duration::from_secs(3)),
            Duration::from_secs(3)
        );
        assert!(!clock.is_paused());
        assert_eq!(clock.resume(t0 + Duration::from_secs(4)), Duration::ZERO);
        clock.pause(t0 + Duration::from_secs(10));
        assert_eq!(
            clock.paused_total(t0 + Duration::from_secs(11)),
            Duration::from_secs(4)
        );
    }

    #[tokio::test]
    async fn a_watch_sees_pause_and_resume() {
        let _state = StateDir::new();
        let mut w = watch("job-w", 3);
        assert!(!w.is_paused());
        record_pause("job-w", 3, &PauseRecord::new(Some("why".into()))).unwrap();
        let change = tokio::time::timeout(Duration::from_secs(5), w.changed())
            .await
            .unwrap();
        assert!(matches!(change, PauseChange::Paused(ref r) if r.reason.as_deref() == Some("why")));
        assert!(w.is_paused());
        clear_pause("job-w", Some(3)).unwrap();
        let change = tokio::time::timeout(Duration::from_secs(5), w.changed())
            .await
            .unwrap();
        assert_eq!(change, PauseChange::Resumed);
    }

    #[tokio::test]
    async fn a_process_of_a_paused_node_waits_until_unpaused() {
        let _state = StateDir::new();
        let scope = NodeScope::new(1, blut_types::admission::QueueClass::Batch);
        // Nothing paused, or no job or scope: returns at once.
        wait_until_unpaused(Some("job-s"), Some(&scope))
            .await
            .unwrap();
        wait_until_unpaused(None, Some(&scope)).await.unwrap();
        record_pause("job-s", 1, &PauseRecord::new(None)).unwrap();
        wait_until_unpaused(Some("job-s"), None).await.unwrap();
        let waiting = tokio::time::timeout(
            Duration::from_millis(1500),
            wait_until_unpaused(Some("job-s"), Some(&scope)),
        )
        .await;
        assert!(waiting.is_err(), "a paused node's process waits");
        let unpause = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            clear_pause("job-s", Some(1)).unwrap();
        };
        let (waited, ()) = tokio::join!(
            tokio::time::timeout(
                Duration::from_secs(5),
                wait_until_unpaused(Some("job-s"), Some(&scope))
            ),
            unpause
        );
        waited.expect("unpausing releases it").unwrap();
    }

    #[test]
    fn whole_job_nodes_skip_finished_ones() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(UNITS_BY_NODE_FILE),
            "1 blut-a-1-1\n4 blut-b-1-2\ngarbage\n",
        )
        .unwrap();
        assert_eq!(
            job_nodes(dir.path()),
            vec![1, 4],
            "without a plan: unit nodes"
        );

        let plan = crate::framework::graph::PlanGraph {
            name: "p".into(),
            nodes: (0..3)
                .map(|idx| crate::framework::graph::PlanGraphNode {
                    idx,
                    stage_name: "s".into(),
                    args_summary: String::new(),
                    label: None,
                    needs: None,
                })
                .collect(),
            edges: Vec::new(),
            condition_gates: Vec::new(),
        };
        plan.write_to(dir.path()).unwrap();
        std::fs::write(
            dir.path().join("status.jsonl"),
            "{\"kind\":\"stage_end\",\"node_idx\":0,\"stage_name\":\"s\"}\n",
        )
        .unwrap();
        assert_eq!(job_nodes(dir.path()), vec![1, 2, 4]);
    }

    #[test]
    fn a_legacy_record_reads_as_a_manual_pause_and_writes_back_the_same() {
        let legacy = "{\n  \"paused_unix_ms\": 5,\n  \"by\": \"me@box\",\n  \"reason\": \"lunch\",\n  \
                      \"units\": [\n    \"u.service\"\n  ]\n}";
        let record: PauseRecord = serde_json::from_str(legacy).unwrap();
        assert_eq!(record.origin, PauseOrigin::Manual);
        assert_eq!(record.expires_unix_ms, None);
        assert_eq!(serde_json::to_string_pretty(&record).unwrap(), legacy);
        let presence = record
            .clone()
            .with_origin(PauseOrigin::presence("cpu", "psi:/:cpu:some:avg10"))
            .with_expires_unix_ms(Some(9));
        let json = serde_json::to_string(&presence).unwrap();
        assert!(json.contains(r#""origin":{"kind":"presence""#), "{json}");
        assert_eq!(
            serde_json::from_str::<PauseRecord>(&json).unwrap(),
            presence
        );
        assert!(presence.event_reason().unwrap().contains("presence"));
        assert_eq!(record.event_reason().as_deref(), Some("lunch"));
    }

    #[test]
    fn presence_resumes_only_its_own_pauses() {
        let _state = StateDir::new();
        record_pause("job-m", 0, &PauseRecord::new(Some("manual".into()))).unwrap();
        let presence = PauseOrigin::presence("cpu", "load");
        let report = unpause_origin("job-m", 0, &presence).unwrap();
        assert!(report.nodes.is_empty());
        assert!(is_paused("job-m", 0), "a person's pause stays");
        record_pause(
            "job-p",
            1,
            &PauseRecord::new(None).with_origin(PauseOrigin::presence("cpu", "other")),
        )
        .unwrap();
        assert!(
            unpause_origin("job-p", 1, &PauseOrigin::Manual)
                .unwrap()
                .nodes
                .is_empty()
        );
        assert!(is_paused("job-p", 1));
        assert_eq!(
            unpause_origin("job-p", 1, &presence).unwrap().nodes,
            vec![1]
        );
        assert!(!is_paused("job-p", 1));
    }

    #[test]
    fn a_single_freeze_needs_a_self_test_that_passed_this_boot() {
        let state = StateDir::new();
        let req =
            PauseRequest::new(PauseOrigin::presence("cpu", "load")).with_freeze(FreezeMode::Once {
                call_timeout: Duration::from_secs(3),
            });
        let err = pause_node_with("job-o", 0, &req).unwrap_err().to_string();
        assert!(err.contains("self-test"), "{err}");
        assert!(!is_paused("job-o", 0), "nothing was written");
        assert!(
            !state
                .dir
                .path()
                .join(crate::containment::freezer::SELFTEST_CACHE_FILE)
                .exists(),
            "no self-test ran"
        );
    }

    /// Linux: a shim `systemctl` that logs each call with whether the pause
    /// record of node 0 of `job` existed, hangs on `freeze` when told to, and
    /// otherwise answers like tests/fixtures/pause/systemctl-shim.sh.
    #[cfg(target_os = "linux")]
    mod shimmed {
        use super::*;

        pub(super) struct Shim {
            pub(super) root: tempfile::TempDir,
            saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
            _lock: std::sync::MutexGuard<'static, ()>,
        }

        impl Shim {
            pub(super) fn new(job: &str, unit: &str) -> Self {
                let lock = crate::TEST_ENV_LOCK
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                let root = tempfile::tempdir().unwrap();
                let shim_dir = root.path().join("shim");
                std::fs::create_dir_all(&shim_dir).unwrap();
                std::fs::write(shim_dir.join("job"), job).unwrap();
                let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/pause/systemctl-shim.sh");
                let record = root.path().join("admission/pause").join(job).join("0.json");
                let script = shim_dir.join("systemctl");
                std::fs::write(
                    &script,
                    format!(
                        "#!/bin/sh\nverb=\"\"\nfor a in \"$@\"; do case \"$a\" in --*|-p|--) ;; *) [ -z \"$verb\" ] && verb=\"$a\" ;; esac; done\n\
                         if [ -e '{record}' ]; then r=yes; else r=no; fi\n\
                         echo \"$verb record=$r|$*\" >> '{log}'\n\
                         if [ \"$verb\" = freeze ] && [ -e '{hang}' ]; then exec sleep 30; fi\n\
                         exec sh '{fixture}' \"$@\"\n",
                        record = record.display(),
                        log = shim_dir.join("order.log").display(),
                        hang = shim_dir.join("freeze_hangs").display(),
                        fixture = fixture.display(),
                    ),
                )
                .unwrap();
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
                let job_dir = root.path().join("jobs").join(job);
                std::fs::create_dir_all(&job_dir).unwrap();
                std::fs::write(job_dir.join("systemd_units"), format!("{unit}\n")).unwrap();
                std::fs::write(job_dir.join(UNITS_BY_NODE_FILE), format!("0 {unit}\n")).unwrap();
                let mut shim = Self {
                    root,
                    saved: Vec::new(),
                    _lock: lock,
                };
                let base = shim.root.path().to_path_buf();
                shim.set("BLUT_ADMISSION_DIR", base.join("admission").into());
                shim.set("LAMU_TRAIN_JOBS_DIR", base.join("jobs").into());
                shim.set("BLUT_SYSTEMCTL", script.into());
                shim.set("BLUT_SHIM_DIR", shim_dir.into());
                shim.set("BLUT_BOOT_ID", "pause-shim-boot".into());
                shim
            }

            fn set(&mut self, key: &'static str, value: std::ffi::OsString) {
                self.saved.push((key, std::env::var_os(key)));
                // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
                unsafe { std::env::set_var(key, value) };
            }

            pub(super) fn log(&self) -> Vec<String> {
                std::fs::read_to_string(self.root.path().join("shim/order.log"))
                    .unwrap_or_default()
                    .lines()
                    .map(str::to_string)
                    .collect()
            }

            pub(super) fn self_test_passed(&self) {
                let dir = self.root.path().join("admission");
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(
                    dir.join(crate::containment::freezer::SELFTEST_CACHE_FILE),
                    r#"{"boot_id":"pause-shim-boot","systemctl_version":"systemd 999","slice":"s","ok":true,"at_unix_ms":1}"#,
                )
                .unwrap();
            }
        }

        impl Drop for Shim {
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

        #[test]
        fn a_presence_pause_writes_its_record_before_it_freezes() {
            let shim = Shim::new("job-presence", "blut-presence-unit");
            let req = PauseRequest::new(PauseOrigin::presence("cpu", "psi")).with_reason("busy");
            let report = pause_node_with("job-presence", 0, &req).unwrap();
            assert_eq!(report.paused, vec![0]);
            assert_eq!(
                report.frozen,
                vec!["blut-presence-unit.service".to_string()]
            );
            let log = shim.log();
            let freeze = log
                .iter()
                .find(|l| l.starts_with("freeze"))
                .expect("a freeze call");
            assert!(freeze.starts_with("freeze record=yes"), "{log:?}");
            let record = read_pause("job-presence", 0).unwrap().unwrap();
            assert_eq!(record.origin, PauseOrigin::presence("cpu", "psi"));
            assert_eq!(record.units, vec!["blut-presence-unit.service".to_string()]);
            let resumed =
                unpause_origin("job-presence", 0, &PauseOrigin::presence("x", "y")).unwrap();
            assert_eq!(
                resumed.thawed,
                vec!["blut-presence-unit.service".to_string()]
            );
            assert!(!is_paused("job-presence", 0));
        }

        #[test]
        fn a_hanging_single_freeze_gives_up_in_time_thaws_and_leaves_no_record() {
            let shim = Shim::new("job-hang", "blut-hang-unit");
            shim.self_test_passed();
            std::fs::write(shim.root.path().join("shim/freeze_hangs"), "").unwrap();
            let req = PauseRequest::new(PauseOrigin::presence("cpu", "psi")).with_freeze(
                FreezeMode::Once {
                    call_timeout: Duration::from_secs(3),
                },
            );
            let started = Instant::now();
            let err = pause_node_with("job-hang", 0, &req).unwrap_err();
            assert!(
                started.elapsed() < Duration::from_secs(4),
                "{:?}",
                started.elapsed()
            );
            assert!(format!("{err:#}").contains("took over"), "{err:#}");
            assert!(!is_paused("job-hang", 0), "the record is gone");
            let log = shim.log();
            assert!(log.iter().any(|l| l.starts_with("thaw")), "thawed: {log:?}");
            assert!(
                !log.iter().any(|l| l.contains("--version")),
                "no self-test ran: {log:?}"
            );
        }
    }
}
