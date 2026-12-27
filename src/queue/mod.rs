// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host queue view (#145, P145-reader): one [`QueueSnapshot`] of the jobs
//! on this host, read by `blut queue status`, `blut queue view`, the TUI and
//! the blut-web sidecar.
//!
//! Reading never creates a job directory, never writes into one and takes no
//! ledger or job lock. Everything comes from what the jobs and the ledger
//! already record; there is no second data path:
//!
//! - jobs: [`jobs::list_jobs`], live ones (running, queued, paused) and, with
//!   [`SnapshotOptions::all`], the last [`FINISHED_JOBS_SHOWN`] finished ones.
//!   The job state is the one `blut jobs` shows;
//! - per-node state, holds, placed host, elapsed time and grant: the job's
//!   `status.jsonl`, folded by the fold `blut dag` uses;
//! - needs and label: the job's `plan.json`;
//! - observed usage: the node's last usage sample in the same log;
//! - queue position and pools: the host ledger's own state
//!   ([`ledger::queue_entries`](crate::broker::ledger::queue_entries) and
//!   [`ledger::pool_usage`](crate::broker::ledger::pool_usage)), not a copy
//!   of node data;
//! - the duration estimate: [`history::estimate_node`]. It may first ingest
//!   finished jobs into the duration history under the admission state
//!   directory (never into a job directory), unless
//!   [`SnapshotOptions::without_history_ingest`] says not to.

pub mod outside;
pub mod render;

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use blut_types::history::DurationSample;
use blut_types::queue::{
    Estimate, JobQueueState, NodeQueueState, ObservedUsage, QueueEntry, QueueEntryState, QueueJob,
    QueueNode, QueueSnapshot,
};
use serde::Deserialize;
use serde_json::Value;

use crate::broker::estimate::{DiskHistory, HistorySource};
use crate::broker::history::{self, EstimateKey};
use crate::error::{Result, TrainError};
use crate::framework::graph::{self, NodeObservation, NodeStatus, PlanGraph};
use crate::jobs::{self, JobState, JobSummary};

/// How many finished jobs [`SnapshotOptions::all`] adds: the most recently
/// submitted ones.
pub const FINISHED_JOBS_SHOWN: usize = 20;

/// What [`snapshot_with`] reads.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotOptions {
    /// Also show the last [`FINISHED_JOBS_SHOWN`] finished jobs.
    pub all: bool,
    /// Only this job, live or finished: its id or a prefix of exactly one id.
    pub job: Option<String>,
    /// The time the snapshot is taken at (unix ms), which elapsed times are
    /// measured to. `None` reads the system clock; a fixed value makes a
    /// snapshot of recorded state reproducible.
    pub now_unix_ms: Option<u64>,
    /// Estimate durations from the history as it is, without adding the jobs
    /// that finished since. The snapshot then writes nothing at all.
    pub no_history_ingest: bool,
}

impl SnapshotOptions {
    /// Live jobs only, at the current time.
    pub fn new() -> Self {
        Self::default()
    }

    /// Also show the last finished jobs.
    pub fn with_all(mut self, all: bool) -> Self {
        self.all = all;
        self
    }

    /// Only the job `job` (an id or a unique prefix of one).
    pub fn with_job(mut self, job: impl Into<String>) -> Self {
        self.job = Some(job.into());
        self
    }

    /// Write nothing: estimate from the duration history as it is, without
    /// adding the jobs that finished since.
    pub fn without_history_ingest(mut self) -> Self {
        self.no_history_ingest = true;
        self
    }

    /// Take the snapshot at `now_unix_ms` instead of the system clock.
    pub fn at_unix_ms(mut self, now_unix_ms: u64) -> Self {
        self.now_unix_ms = Some(now_unix_ms);
        self
    }
}

/// The current queue snapshot of this host: every live job.
pub fn snapshot() -> Result<QueueSnapshot> {
    snapshot_with(SnapshotOptions::default())
}

/// The queue snapshot of this host as `opts` selects it.
///
/// Jobs are in submission order (their ids), live jobs first, then the
/// finished ones `all` adds. A `job` that matches no job, or a prefix of
/// several, is an error. A job without `plan.json` (a training job launched
/// outside a plan) has no nodes.
pub fn snapshot_with(opts: SnapshotOptions) -> Result<QueueSnapshot> {
    snapshot_admitted(opts, &mut |_| Ok(true))
}

/// [`snapshot_with`], with the finished jobs `all` adds windowed over the
/// jobs `admit` keeps: the last [`FINISHED_JOBS_SHOWN`] of those, read
/// newest first until that many are kept. An export passes its boundary's
/// admission, so a job it withholds takes no place in the window: windowed
/// first and admitted after, the jobs shown would be the window less the
/// withheld ones, and how many fewer than [`FINISHED_JOBS_SHOWN`] they are
/// would count the withheld jobs among the recent ones (EMIT-2).
///
/// Live jobs and the one job `job` names are read whatever `admit` says:
/// the caller admits each row as it does already.
pub fn snapshot_admitted(
    opts: SnapshotOptions,
    admit: &mut dyn FnMut(&str) -> Result<bool>,
) -> Result<QueueSnapshot> {
    let now_ms = opts.now_unix_ms.unwrap_or_else(now_unix_ms);
    let jobs_dir = crate::paths::jobs_dir()?;
    let selected = select_jobs(jobs::list_jobs()?, &opts, admit)?;
    let entries = crate::broker::ledger::queue_entries()?;
    let positions = waiting_positions(&entries);
    let ledger = ledger_entries(&entries);
    let history: Box<dyn HistorySource> = if opts.no_history_ingest {
        Box::new(recorded_history()?)
    } else {
        Box::new(DiskHistory::new())
    };
    let mut snap = QueueSnapshot::empty(crate::host_identity::hostname(), now_ms);
    if let Ok(dir) = crate::paths::locate_admission_state_dir() {
        let cfg = crate::config::broker::load()?;
        snap.presence = crate::broker::presence::view(&dir, &cfg);
    }
    for summary in &selected {
        let mut job = read_job(&jobs_dir, summary, &positions, history.as_ref(), now_ms);
        fill_sched(&mut job, &jobs_dir, &ledger);
        snap = snap.with_job(job);
    }
    for pool in crate::broker::ledger::pool_usage()? {
        snap = snap.with_pool(pool);
    }
    crate::broker::estimate::fill_snapshot(&mut snap, history.as_ref(), now_ms);
    Ok(snap)
}

/// The waiting tickets of this host's queue, by job and node, in the order a
/// node's `queue_position` counts them (the first is 1). An export ranks
/// the ones it shows among themselves, so no position counts a job it
/// withholds (docs/EXPORT_BOUNDARY.md, D7).
pub fn waiting_order() -> Result<Vec<(String, u32)>> {
    let entries = crate::broker::ledger::queue_entries()?;
    let mut seen = std::collections::BTreeSet::new();
    Ok(entries
        .iter()
        .filter(|e| e.state == QueueEntryState::Waiting)
        .map(|e| (e.job_id.clone(), e.node_idx))
        .filter(|key| seen.insert(key.clone()))
        .collect())
}

/// The duration history as it is. Nothing is created: without a history there
/// are no samples.
fn recorded_history() -> Result<Vec<DurationSample>> {
    let dir = crate::paths::locate_admission_state_dir()?.join(history::HISTORY_DIR);
    history::read_samples_at(&dir.join(history::DURATIONS_FILE))
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// The jobs `opts` selects from `all_jobs` (sorted by id, as
/// [`jobs::list_jobs`] returns them). The finished jobs `all` adds are the
/// last [`FINISHED_JOBS_SHOWN`] that `admit` keeps
/// ([`snapshot_admitted`]).
fn select_jobs(
    all_jobs: Vec<JobSummary>,
    opts: &SnapshotOptions,
    admit: &mut dyn FnMut(&str) -> Result<bool>,
) -> Result<Vec<JobSummary>> {
    if let Some(query) = &opts.job {
        let exact = all_jobs.iter().any(|j| j.id == *query);
        let mut matches: Vec<JobSummary> = all_jobs
            .into_iter()
            .filter(|j| {
                if exact {
                    j.id == *query
                } else {
                    jobs::is_job_id_prefix(query) && j.id.starts_with(query.as_str())
                }
            })
            .collect();
        return match matches.len() {
            1 => Ok(vec![matches.remove(0)]),
            0 => Err(TrainError::other(format!(
                "no job matches '{query}'. Run `blut jobs` to list."
            ))),
            n => {
                let ids: Vec<&str> = matches.iter().map(|j| j.id.as_str()).collect();
                Err(TrainError::other(format!(
                    "'{query}' is ambiguous ({n} matches): {}",
                    ids.join(", ")
                )))
            }
        };
    }
    let (mut out, finished): (Vec<JobSummary>, Vec<JobSummary>) =
        all_jobs.into_iter().partition(|j| j.state.is_live());
    if opts.all {
        let mut shown = Vec::new();
        for job in finished.into_iter().rev() {
            if shown.len() == FINISHED_JOBS_SHOWN {
                break;
            }
            if admit(&job.id)? {
                shown.push(job);
            }
        }
        out.extend(shown.into_iter().rev());
    }
    Ok(out)
}

/// The 1-based place of each waiting ledger ticket, keyed by job and node.
/// `queue_entries` lists the waiting tickets first, in queue order.
fn waiting_positions(entries: &[QueueEntry]) -> BTreeMap<(String, u32), u32> {
    let mut out = BTreeMap::new();
    let waiting = entries
        .iter()
        .filter(|e| e.state == QueueEntryState::Waiting);
    for (place, entry) in (1u32..).zip(waiting) {
        out.entry((entry.job_id.clone(), entry.node_idx))
            .or_insert(place);
    }
    out
}

/// Each ledger entry by job and node (a waiting ticket ahead of a lease of
/// the same node, as `queue_entries` lists them).
fn ledger_entries(entries: &[QueueEntry]) -> BTreeMap<(String, u32), &QueueEntry> {
    let mut out = BTreeMap::new();
    for entry in entries {
        out.entry((entry.job_id.clone(), entry.node_idx))
            .or_insert(entry);
    }
    out
}

/// The 0.4 scheduling facts of `job`'s nodes: the ticket metadata and the
/// critical path of each node's ledger entry, else the metadata the job's
/// `launch.json` recorded.
fn fill_sched(job: &mut QueueJob, jobs_dir: &Path, ledger: &BTreeMap<(String, u32), &QueueEntry>) {
    let launched = LaunchFacts::read(&jobs_dir.join(&job.job_id)).ticket;
    for node in &mut job.nodes {
        match ledger.get(&(job.job_id.clone(), node.idx)) {
            Some(entry) => {
                node.meta = entry.meta.clone();
                node.cp_ms = entry.cp_ms;
            }
            None => {
                node.meta = launched.clone().filter(|meta| !meta.is_empty());
            }
        }
    }
}

/// What `launch.json` says that the view shows, read leniently: a job
/// launched before it existed, or a record this reader cannot parse, gives
/// nothing.
#[derive(Debug, Default, Deserialize)]
struct LaunchFacts {
    #[serde(default)]
    class: Option<QueueClass>,
    /// What the job's tickets carry (0.4).
    #[serde(default)]
    ticket: Option<blut_types::sched::TicketMeta>,
}

impl LaunchFacts {
    fn read(job_dir: &Path) -> Self {
        let path = job_dir.join("launch.json");
        let Ok(body) = std::fs::read(&path) else {
            return Self::default();
        };
        serde_json::from_slice(&body).unwrap_or_else(|e| {
            tracing::warn!("{}: {e}", path.display());
            Self::default()
        })
    }
}

/// The submission time encoded in a `YYYYMMDD-HHMMSS-NNNNNNNNN` job id (unix
/// ms).
fn submitted_from_id(job_id: &str) -> Option<u64> {
    let secs = u64::try_from(jobs::job_id_unix(job_id)?).ok()?;
    let millis = job_id
        .get(16..19)
        .and_then(|digits| digits.parse::<u64>().ok())
        .unwrap_or(0);
    Some(secs * 1000 + millis)
}

fn job_state(state: JobState) -> JobQueueState {
    match state {
        JobState::Running => JobQueueState::Running,
        JobState::Queued => JobQueueState::Queued,
        JobState::Paused => JobQueueState::Paused,
        JobState::Done => JobQueueState::Done,
        JobState::Failed => JobQueueState::Failed,
        JobState::Cancelled => JobQueueState::Cancelled,
    }
}

/// One job of the snapshot.
fn read_job(
    jobs_dir: &Path,
    summary: &JobSummary,
    positions: &BTreeMap<(String, u32), u32>,
    history: &dyn HistorySource,
    now_ms: u64,
) -> QueueJob {
    let job_dir = jobs_dir.join(&summary.id);
    let class = LaunchFacts::read(&job_dir).class.unwrap_or_default();
    let mut job = QueueJob::new(summary.id.clone(), class, job_state(summary.state));
    let provenance = jobs::read_provenance_at(&job_dir).ok().flatten();
    job.submitted_unix_ms = submitted_from_id(&summary.id).or_else(|| {
        provenance
            .as_ref()
            .and_then(|p| u64::try_from(p.started_unix).ok())
            .map(|secs| secs * 1000)
    });
    let Some(plan) = PlanGraph::read_from(&job_dir) else {
        job.name = summary.output_name.clone();
        return job;
    };
    job.name = Some(plan.name.clone()).filter(|name| !name.is_empty());
    let lines = jobs::read_status_lines_at(&job_dir).unwrap_or_default();
    let observed = graph::fold_job(&plan, &lines);
    let statuses = node_statuses(&plan, &observed);
    let live = summary.state.is_live();
    let repo = provenance.and_then(|p| p.repo);
    for plan_node in &plan.nodes {
        let i = plan_node.idx;
        let (Some(obs), Some(&status), Ok(idx)) =
            (observed.get(i), statuses.get(i), u32::try_from(i))
        else {
            continue;
        };
        let mut state = node_state(status, &obs.holds);
        if !live && !is_finished(state) {
            // The job is over, so a node it never finished never will.
            state = NodeQueueState::Cancelled;
        }
        let mut node = QueueNode::new(idx, plan_node.stage_name.clone(), state);
        node.label = plan_node.label.clone();
        if matches!(state, NodeQueueState::Held | NodeQueueState::Paused) {
            node.held_by = obs.holds.clone();
        }
        node.elapsed_ms = elapsed_ms(obs, state, now_ms);
        let workload = plan_node
            .label
            .clone()
            .unwrap_or_else(|| plan_node.stage_name.clone());
        node.estimate = history.estimate(&EstimateKey::new(repo.clone(), workload));
        if state == NodeQueueState::Running
            && let Estimate::Known {
                median_ms,
                remaining_ms,
                ..
            } = &mut node.estimate
        {
            *remaining_ms = Some(median_ms.saturating_sub(node.elapsed_ms.unwrap_or(0)));
        }
        node.needs = plan_node.needs.clone();
        node.granted = obs.grant.clone();
        node.observed = obs.last_telemetry.as_ref().and_then(observed_usage);
        node.host = obs.host.clone();
        node.queue_position = positions.get(&(summary.id.clone(), idx)).copied();
        job.nodes.push(node);
    }
    job
}

fn is_terminal_good(status: NodeStatus) -> bool {
    matches!(status, NodeStatus::Done | NodeStatus::Skipped)
}

fn is_terminal_bad(status: NodeStatus) -> bool {
    matches!(
        status,
        NodeStatus::Killed | NodeStatus::Failed | NodeStatus::Pruned | NodeStatus::UpstreamFailed
    )
}

/// Every plan node's status: the folded one, else (no event names the node
/// yet) what its predecessors imply, as `blut dag` derives it: pruned under a
/// failed predecessor, not selected under an unselected one, ready when all
/// finished well, else pending.
fn node_statuses(plan: &PlanGraph, observed: &[NodeObservation]) -> Vec<NodeStatus> {
    let n = plan.nodes.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for edge in &plan.edges {
        if edge.from < n && edge.to < n {
            preds[edge.to].push(edge.from);
        }
    }
    for gate in &plan.condition_gates {
        if gate.condition < n && gate.target < n {
            preds[gate.target].push(gate.condition);
        }
    }
    let mut status = vec![NodeStatus::Pending; n];
    for node in &plan.nodes {
        let i = node.idx;
        if i >= n {
            continue;
        }
        status[i] = match observed.get(i).and_then(|o| o.status) {
            Some(s) => s,
            None if preds[i].iter().any(|&p| is_terminal_bad(status[p])) => NodeStatus::Pruned,
            None if preds[i]
                .iter()
                .any(|&p| status[p] == NodeStatus::NotSelected) =>
            {
                NodeStatus::NotSelected
            }
            None if preds[i].iter().all(|&p| is_terminal_good(status[p])) => NodeStatus::Ready,
            None => NodeStatus::Pending,
        };
    }
    status
}

/// The queue state of a node with this status and these current holds. A
/// node waiting with no hold waits for in-process permits, its turn: queued.
/// A pause hold makes it paused, any other hold held.
fn node_state(status: NodeStatus, holds: &[HoldReason]) -> NodeQueueState {
    match status {
        NodeStatus::Pending => NodeQueueState::Pending,
        NodeStatus::Ready => NodeQueueState::Queued,
        NodeStatus::Running => NodeQueueState::Running,
        NodeStatus::Blocked if holds.iter().any(|h| h.kind == HoldKind::Paused) => {
            NodeQueueState::Paused
        }
        NodeStatus::Blocked if !holds.is_empty() => NodeQueueState::Held,
        NodeStatus::Blocked => NodeQueueState::Queued,
        NodeStatus::Paused => NodeQueueState::Paused,
        NodeStatus::Done => NodeQueueState::Done,
        NodeStatus::Failed => NodeQueueState::Failed,
        NodeStatus::Skipped | NodeStatus::NotSelected => NodeQueueState::Skipped,
        NodeStatus::Killed => NodeQueueState::Cancelled,
        NodeStatus::Pruned | NodeStatus::UpstreamFailed => NodeQueueState::UpstreamFailed,
    }
}

/// Whether a node in `state` is finished.
fn is_finished(state: NodeQueueState) -> bool {
    !matches!(
        state,
        NodeQueueState::Pending
            | NodeQueueState::Queued
            | NodeQueueState::Held
            | NodeQueueState::Running
            | NodeQueueState::Paused
    )
}

/// How long the node has run, or ran. It counts from its admission (from its
/// begin when it was never admitted, so a held node shows how long it has
/// waited) to now while it is unfinished, and to its end once it finished.
/// Lines without `at_ms` (older writers) fall back to the elapsed time
/// `stage_end` records.
fn elapsed_ms(obs: &NodeObservation, state: NodeQueueState, now_ms: u64) -> Option<u64> {
    let start = obs.admit_at_ms.or(obs.begin_at_ms);
    if !is_finished(state) {
        return start.map(|s| now_ms.saturating_sub(s));
    }
    match (start, obs.end_at_ms) {
        (Some(s), Some(e)) => Some(e.saturating_sub(s)),
        _ => obs
            .elapsed_secs
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(|s| (s * 1000.0).round() as u64),
    }
}

/// The usage a node's last progress payload reports, `None` when it reports
/// none. Two shapes are read:
/// - a `telemetry` line naming the node, whose record is a gauge named
///   `cpu_pct`, `rss_bytes` or `gpu_mem_mib`, sampled at its `at_ms`;
/// - a `stage_step` update carrying any of those keys (the GPU sampler's
///   `gpu_gauge` carries `gpu_mem_mib`), sampled at its `wall_unix` seconds.
fn observed_usage(payload: &Value) -> Option<ObservedUsage> {
    let sampled = payload.get("at_ms").and_then(Value::as_u64).or_else(|| {
        payload
            .get("wall_unix")
            .and_then(Value::as_f64)
            .filter(|s| s.is_finite() && *s >= 0.0)
            .map(|s| (s * 1000.0).round() as u64)
    });
    let mut usage = ObservedUsage::new(sampled.unwrap_or(0));
    let reading = |v: &Value| v.as_f64().filter(|x| x.is_finite() && *x >= 0.0);
    if payload.get("kind").and_then(Value::as_str) == Some("telemetry") {
        if payload.get("telemetry").and_then(Value::as_str) != Some("gauge") {
            return None;
        }
        let value = payload.get("value").and_then(reading)?;
        match payload.get("name").and_then(Value::as_str)? {
            "cpu_pct" => usage.cpu_pct = Some(value as f32),
            "rss_bytes" => usage.rss_bytes = Some(value.round() as u64),
            "gpu_mem_mib" => usage.gpu_mem_mib = Some(value.round() as u64),
            _ => return None,
        }
        return Some(usage);
    }
    usage.cpu_pct = payload.get("cpu_pct").and_then(reading).map(|v| v as f32);
    usage.rss_bytes = payload
        .get("rss_bytes")
        .and_then(reading)
        .map(|v| v.round() as u64);
    usage.gpu_mem_mib = payload
        .get("gpu_mem_mib")
        .and_then(reading)
        .map(|v| v.round() as u64);
    (usage.cpu_pct.is_some() || usage.rss_bytes.is_some() || usage.gpu_mem_mib.is_some())
        .then_some(usage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obs(status: Option<NodeStatus>) -> NodeObservation {
        NodeObservation {
            status,
            ..NodeObservation::default()
        }
    }

    fn plan(n: usize, edges: &[(usize, usize)]) -> PlanGraph {
        let nodes: Vec<Value> = (0..n)
            .map(|i| json!({"idx": i, "stage_name": format!("s{i}"), "args_summary": ""}))
            .collect();
        let edges: Vec<Value> = edges
            .iter()
            .map(|(from, to)| json!({"from": from, "to": to}))
            .collect();
        serde_json::from_value(json!({"name": "p", "nodes": nodes, "edges": edges})).unwrap()
    }

    fn summary(id: String, state: JobState) -> JobSummary {
        JobSummary {
            id,
            state,
            pid: None,
            output_name: None,
            last_loss: None,
            last_step: None,
            final_loss: None,
        }
    }

    /// EMIT-2: the finished jobs `all` adds are the last
    /// [`FINISHED_JOBS_SHOWN`] the caller admits. Windowed before admission,
    /// a viewer saw the window less the withheld jobs in it: of the last 20
    /// finished jobs, every withheld one took a place, so the count shown
    /// fell by one for each, and an admitted job left the window as soon as
    /// 20 newer jobs finished, withheld or not.
    #[test]
    fn the_finished_window_counts_admitted_jobs_only() {
        // 30 finished jobs, every third withheld, and one live job.
        let mut jobs: Vec<JobSummary> = (0..30)
            .map(|i| summary(format!("20261201-0000{i:02}-000000001"), JobState::Done))
            .collect();
        jobs.push(summary(
            "20261201-010000-000000001".into(),
            JobState::Running,
        ));
        let withheld = |id: &str| {
            let n: u32 = id[13..15].parse().unwrap();
            n % 3 == 2
        };
        let opts = SnapshotOptions::new().with_all(true);
        let mut asked = Vec::new();
        let selected = select_jobs(jobs.clone(), &opts, &mut |id| {
            asked.push(id.to_string());
            Ok(!withheld(id))
        })
        .unwrap();
        let ids: Vec<&str> = selected.iter().map(|j| j.id.as_str()).collect();
        assert_eq!(ids[0], "20261201-010000-000000001", "the live job first");
        let finished = &ids[1..];
        assert_eq!(finished.len(), FINISHED_JOBS_SHOWN, "{finished:?}");
        assert!(finished.iter().all(|id| !withheld(id)), "{finished:?}");
        // The newest 20 admitted, in submission order: jobs 0 to 29 less the
        // withheld ones (2, 5, …, 29) are 20 jobs, the oldest of which is 0.
        let expected: Vec<String> = (0..30)
            .filter(|n| n % 3 != 2)
            .map(|n| format!("20261201-0000{n:02}-000000001"))
            .collect();
        assert_eq!(
            finished,
            expected.iter().map(String::as_str).collect::<Vec<_>>()
        );
        // Only finished jobs are asked about, newest first.
        assert_eq!(
            asked.first().map(String::as_str),
            Some("20261201-000029-000000001")
        );
        assert!(!asked.iter().any(|id| id == "20261201-010000-000000001"));

        // A local view admits every job: the last 20 finished, as before.
        let all = select_jobs(jobs, &opts, &mut |_| Ok(true)).unwrap();
        let finished: Vec<&str> = all[1..].iter().map(|j| j.id.as_str()).collect();
        let expected: Vec<String> = (10..30)
            .map(|n| format!("20261201-0000{n:02}-000000001"))
            .collect();
        assert_eq!(
            finished,
            expected.iter().map(String::as_str).collect::<Vec<_>>()
        );
    }

    #[test]
    fn unobserved_nodes_follow_their_predecessors() {
        let plan = plan(5, &[(0, 1), (1, 2), (3, 4)]);
        let observed = vec![
            obs(Some(NodeStatus::Done)),
            obs(None),
            obs(None),
            obs(Some(NodeStatus::Failed)),
            obs(None),
        ];
        assert_eq!(
            node_statuses(&plan, &observed),
            [
                NodeStatus::Done,
                NodeStatus::Ready,
                NodeStatus::Pending,
                NodeStatus::Failed,
                NodeStatus::Pruned,
            ]
        );
    }

    #[test]
    fn hold_kinds_decide_held_or_paused() {
        let ambient = HoldReason::new("load", HoldKind::Ambient);
        let paused = HoldReason::new("paused", HoldKind::Paused);
        assert_eq!(
            node_state(NodeStatus::Blocked, std::slice::from_ref(&ambient)),
            NodeQueueState::Held
        );
        assert_eq!(
            node_state(NodeStatus::Blocked, &[ambient, paused]),
            NodeQueueState::Paused
        );
        assert_eq!(node_state(NodeStatus::Blocked, &[]), NodeQueueState::Queued);
        assert_eq!(node_state(NodeStatus::Ready, &[]), NodeQueueState::Queued);
        assert_eq!(
            node_state(NodeStatus::Pruned, &[]),
            NodeQueueState::UpstreamFailed
        );
        assert_eq!(
            node_state(NodeStatus::Killed, &[]),
            NodeQueueState::Cancelled
        );
    }

    #[test]
    fn elapsed_counts_from_admission_else_begin() {
        let mut o = obs(Some(NodeStatus::Blocked));
        o.begin_at_ms = Some(1_000);
        assert_eq!(
            elapsed_ms(&o, NodeQueueState::Held, 5_000),
            Some(4_000),
            "a held node shows its wait"
        );
        o.admit_at_ms = Some(2_000);
        assert_eq!(elapsed_ms(&o, NodeQueueState::Running, 5_000), Some(3_000));
        o.end_at_ms = Some(4_500);
        assert_eq!(elapsed_ms(&o, NodeQueueState::Done, 9_000), Some(2_500));
        let mut legacy = obs(Some(NodeStatus::Done));
        legacy.elapsed_secs = Some(1.25);
        assert_eq!(
            elapsed_ms(&legacy, NodeQueueState::Done, 9_000),
            Some(1_250)
        );
        assert_eq!(elapsed_ms(&obs(None), NodeQueueState::Pending, 9_000), None);
    }

    #[test]
    fn usage_comes_from_gauges_and_step_updates() {
        let gauge = json!({"kind": "telemetry", "telemetry": "gauge", "name": "rss_bytes",
            "value": 2048.0, "node_idx": 0, "at_ms": 7});
        let usage = observed_usage(&gauge).unwrap();
        assert_eq!(
            (usage.rss_bytes, usage.cpu_pct, usage.sampled_unix_ms),
            (Some(2048), None, 7)
        );
        let other =
            json!({"kind": "telemetry", "telemetry": "gauge", "name": "loss", "value": 1.0});
        assert_eq!(observed_usage(&other), None);
        let counter =
            json!({"kind": "telemetry", "telemetry": "counter", "name": "rss_bytes", "value": 1});
        assert_eq!(observed_usage(&counter), None);
        let step = json!({"kind": "gpu_gauge", "wall_unix": 10, "gpu_util": 95.0,
            "gpu_mem_mib": 18000.0});
        let usage = observed_usage(&step).unwrap();
        assert_eq!(
            (usage.gpu_mem_mib, usage.sampled_unix_ms),
            (Some(18_000), 10_000)
        );
        assert_eq!(observed_usage(&json!({"step": 3, "loss": 0.5})), None);
        assert_eq!(observed_usage(&json!({"rss_bytes": -1.0})), None);
    }

    #[test]
    fn the_job_id_gives_the_submission_time() {
        assert_eq!(
            submitted_from_id("20261201-100000-123456789"),
            Some(1_796_119_200_123)
        );
        assert_eq!(submitted_from_id("job-1"), None);
    }

    #[test]
    fn waiting_tickets_are_numbered_in_queue_order() {
        let needs = blut_types::admission::ResourceNeeds::new();
        let mut leased = QueueEntry::new("a", 0, QueueClass::Batch, needs.clone(), 1);
        leased.state = QueueEntryState::Leased;
        let entries = vec![
            QueueEntry::new("b", 1, QueueClass::Ci, needs.clone(), 2),
            QueueEntry::new("c", 0, QueueClass::Batch, needs, 3),
            leased,
        ];
        let positions = waiting_positions(&entries);
        assert_eq!(positions.get(&("b".to_string(), 1)), Some(&1));
        assert_eq!(positions.get(&("c".to_string(), 0)), Some(&2));
        assert_eq!(positions.get(&("a".to_string(), 0)), None);
    }
}
