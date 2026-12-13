// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue traces and queue simulations (docs/HOST_SCHEDULING.md, section
//! S3-sim): the records `blut queue trace export` writes and `blut queue
//! simulate` replays, and the report the simulator prints.
//!
//! A trace is JSON lines: one [`TraceHeader`], then one [`TraceJob`] per
//! line, sorted by `(submit_ms, job_id)`. [`Trace::to_jsonl`] writes that
//! form and [`Trace::from_jsonl`] reads it back in any job order.
//!
//! wasm32-safe: no filesystem, clocks or threads.

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::admission::{QueueClass, ResourceNeeds};
use crate::history::DurationSample;
use crate::sched::TicketMeta;

/// Schema tag of an exported queue trace.
pub const TRACE_SCHEMA: &str = "blut.trace/v1";

/// Schema tag of a queue simulation report.
pub const SIM_SCHEMA: &str = "blut.queue-sim/v1";

// ── The trace ───────────────────────────────────────────────────────────

/// The first line of a trace: the host and the queue settings it ran under.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceHeader {
    /// Always [`TRACE_SCHEMA`].
    pub schema: String,
    /// The host the trace was recorded on.
    pub host: String,
    /// What the host can hand out (pools as slot counts, `gpu.min_vram_mib`
    /// the largest device's VRAM).
    pub capacity: ResourceNeeds,
    /// Capacity changes over time (for example the present and away
    /// profiles of presence). Each step holds from `from_ms` until the next;
    /// before the first, `capacity` holds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub capacity_profile: Vec<CapacityStep>,
    /// The time span the trace covers.
    pub window: TraceWindow,
    /// The `[queue]` table of `broker.toml` the host ran with, as JSON.
    /// `null` is an empty table: every key at its default.
    #[serde(default)]
    pub policy: serde_json::Value,
    /// Duration samples of runs that finished before the window, so causal
    /// estimates have history from the start.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history_seed: Vec<DurationSample>,
}

impl TraceHeader {
    /// A header for `host` with `capacity`, covering `from_ms..until_ms`,
    /// with the default `[queue]` table, no capacity changes and no history.
    pub fn new(
        host: impl Into<String>,
        capacity: ResourceNeeds,
        from_ms: u64,
        until_ms: u64,
    ) -> Self {
        Self {
            schema: TRACE_SCHEMA.to_string(),
            host: host.into(),
            capacity,
            capacity_profile: Vec::new(),
            window: TraceWindow { from_ms, until_ms },
            policy: serde_json::Value::Null,
            history_seed: Vec::new(),
        }
    }

    /// Set the `[queue]` table (as JSON).
    pub fn with_policy(mut self, policy: serde_json::Value) -> Self {
        self.policy = policy;
        self
    }

    /// Add a capacity step.
    pub fn with_capacity_step(mut self, step: CapacityStep) -> Self {
        self.capacity_profile.push(step);
        self
    }

    /// Set the history seed.
    pub fn with_history_seed(mut self, samples: Vec<DurationSample>) -> Self {
        self.history_seed = samples;
        self
    }
}

/// The capacity from `from_ms` until the next step.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapacityStep {
    /// When the step starts (unix ms).
    pub from_ms: u64,
    /// The capacity from then on.
    pub capacity: ResourceNeeds,
}

impl CapacityStep {
    /// `capacity` from `from_ms` on.
    pub fn new(from_ms: u64, capacity: ResourceNeeds) -> Self {
        Self { from_ms, capacity }
    }
}

/// A span of time (unix ms, `from_ms` included, `until_ms` excluded).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TraceWindow {
    /// The start.
    pub from_ms: u64,
    /// The end.
    pub until_ms: u64,
}

/// What a job does when one of its nodes fails.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OnFailure {
    /// Stop: withdraw every waiting ticket and start nothing more.
    #[default]
    FailFast,
    /// Go on with every node that does not depend on the failed one.
    KeepGoing,
}

fn is_fail_fast(v: &OnFailure) -> bool {
    *v == OnFailure::FailFast
}

/// One job of a trace.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceJob {
    /// The job id.
    pub job_id: String,
    /// When the job was submitted (unix ms): its root nodes file then.
    pub submit_ms: u64,
    /// Its queue class.
    pub class: QueueClass,
    /// Its ticket metadata (project, priority, supersede tag, `--after`).
    #[serde(default, skip_serializing_if = "TicketMeta::is_empty")]
    pub meta: TicketMeta,
    /// The repository it was launched from, which keys its estimates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// What it does when a node fails.
    #[serde(default, skip_serializing_if = "is_fail_fast")]
    pub on_failure: OnFailure,
    /// Its nodes.
    pub nodes: Vec<TraceNode>,
}

impl TraceJob {
    /// A job of `class` submitted at `submit_ms`, with no metadata and no
    /// nodes.
    pub fn new(job_id: impl Into<String>, submit_ms: u64, class: QueueClass) -> Self {
        Self {
            job_id: job_id.into(),
            submit_ms,
            class,
            meta: TicketMeta::default(),
            repo: None,
            on_failure: OnFailure::FailFast,
            nodes: Vec::new(),
        }
    }

    /// Set its metadata.
    pub fn with_meta(mut self, meta: TicketMeta) -> Self {
        self.meta = meta;
        self
    }

    /// Set its repository.
    pub fn with_repo(mut self, repo: impl Into<String>) -> Self {
        self.repo = Some(repo.into());
        self
    }

    /// Set what it does when a node fails.
    pub fn with_on_failure(mut self, on_failure: OnFailure) -> Self {
        self.on_failure = on_failure;
        self
    }

    /// Add a node.
    pub fn with_node(mut self, node: TraceNode) -> Self {
        self.nodes.push(node);
        self
    }
}

/// How a node ended in the record.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TraceOutcome {
    /// It ran and produced its output.
    #[default]
    Done,
    /// It ran and failed.
    Failed,
    /// It was cancelled while it ran.
    Cancelled,
    /// A cache hit: it never asked for admission and took no time.
    Cached,
    /// It never ran: a node it depends on failed.
    UpstreamFailed,
    /// It had not ended when the trace was exported.
    Incomplete,
}

impl TraceOutcome {
    /// The snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            TraceOutcome::Done => "done",
            TraceOutcome::Failed => "failed",
            TraceOutcome::Cancelled => "cancelled",
            TraceOutcome::Cached => "cached",
            TraceOutcome::UpstreamFailed => "upstream_failed",
            TraceOutcome::Incomplete => "incomplete",
        }
    }
}

fn is_done(v: &TraceOutcome) -> bool {
    *v == TraceOutcome::Done
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

/// One node of a trace job.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceNode {
    /// Its plan index.
    pub idx: u32,
    /// Its workload (label, else stage name), which keys its estimates.
    pub workload: String,
    /// What it asks the host for.
    pub needs: ResourceNeeds,
    /// The plan indices of the nodes it waits for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preds: Vec<u32>,
    /// How long it ran (ms), less the time it was paused.
    pub duration_ms: u64,
    /// Its declared hard timeout (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// How it ended.
    #[serde(default, skip_serializing_if = "is_done")]
    pub outcome: TraceOutcome,
    /// When the host admitted it in the record (unix ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit_ms: Option<u64>,
    /// How long it waited for admission in the record (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_ms: Option<u64>,
    /// How long it was paused in the record (ms).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub paused_ms: u64,
}

impl TraceNode {
    /// Node `idx` of `workload`, needing `needs`, that ran `duration_ms` and
    /// was done, with no predecessors and nothing recorded about its
    /// admission.
    pub fn new(
        idx: u32,
        workload: impl Into<String>,
        needs: ResourceNeeds,
        duration_ms: u64,
    ) -> Self {
        Self {
            idx,
            workload: workload.into(),
            needs,
            preds: Vec::new(),
            duration_ms,
            timeout_ms: None,
            outcome: TraceOutcome::Done,
            admit_ms: None,
            wait_ms: None,
            paused_ms: 0,
        }
    }

    /// Set its predecessors.
    pub fn with_preds(mut self, preds: Vec<u32>) -> Self {
        self.preds = preds;
        self
    }

    /// Set its hard timeout.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Set how it ended.
    pub fn with_outcome(mut self, outcome: TraceOutcome) -> Self {
        self.outcome = outcome;
        self
    }

    /// Set its recorded admission and wait.
    pub fn with_admitted(mut self, admit_ms: u64, wait_ms: u64) -> Self {
        self.admit_ms = Some(admit_ms);
        self.wait_ms = Some(wait_ms);
        self
    }

    /// Set its recorded paused time.
    pub fn with_paused_ms(mut self, paused_ms: u64) -> Self {
        self.paused_ms = paused_ms;
        self
    }
}

/// A whole trace: its header and its jobs, sorted by `(submit_ms, job_id)`,
/// each job's nodes by index.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// The header.
    pub header: TraceHeader,
    /// The jobs.
    pub jobs: Vec<TraceJob>,
}

impl Trace {
    /// A trace of `jobs` under `header`; the jobs and their nodes are sorted.
    pub fn new(header: TraceHeader, mut jobs: Vec<TraceJob>) -> Self {
        jobs.sort_by(|a, b| (a.submit_ms, &a.job_id).cmp(&(b.submit_ms, &b.job_id)));
        for job in &mut jobs {
            job.nodes.sort_by_key(|n| n.idx);
        }
        Self { header, jobs }
    }

    /// The JSON-lines form: the header, then one job per line, each line
    /// ending in a newline.
    pub fn to_jsonl(&self) -> Result<String, String> {
        let mut out = serde_json::to_string(&self.header).map_err(|e| e.to_string())?;
        out.push('\n');
        for job in &self.jobs {
            out.push_str(&serde_json::to_string(job).map_err(|e| e.to_string())?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Read the JSON-lines form. Blank lines are skipped; the jobs may come
    /// in any order and are sorted. A header of another schema, a line that
    /// does not parse, two jobs with one id, two nodes of a job with one
    /// index, or a node waiting for one its job does not have is an error
    /// naming the line.
    pub fn from_jsonl(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty());
        let Some((n, first)) = lines.next() else {
            return Err("empty trace: no header line".to_string());
        };
        let header: TraceHeader =
            serde_json::from_str(first).map_err(|e| format!("line {}: header: {e}", n + 1))?;
        if header.schema != TRACE_SCHEMA {
            return Err(format!(
                "line {}: schema `{}` is not {TRACE_SCHEMA}",
                n + 1,
                header.schema
            ));
        }
        let mut jobs = Vec::new();
        let mut ids = BTreeSet::new();
        for (n, line) in lines {
            let job: TraceJob =
                serde_json::from_str(line).map_err(|e| format!("line {}: job: {e}", n + 1))?;
            check_job(&job).map_err(|e| format!("line {}: job {}: {e}", n + 1, job.job_id))?;
            if !ids.insert(job.job_id.clone()) {
                return Err(format!("line {}: job {} appears twice", n + 1, job.job_id));
            }
            jobs.push(job);
        }
        Ok(Self::new(header, jobs))
    }
}

fn check_job(job: &TraceJob) -> Result<(), String> {
    let known: BTreeSet<u32> = job.nodes.iter().map(|n| n.idx).collect();
    if known.len() != job.nodes.len() {
        return Err("two nodes share an index".to_string());
    }
    for node in &job.nodes {
        if let Some(pred) = node.preds.iter().find(|p| !known.contains(p)) {
            return Err(format!(
                "node {} waits for node {pred}, which the job does not have",
                node.idx
            ));
        }
    }
    Ok(())
}

// ── The simulation report ───────────────────────────────────────────────

/// `blut queue simulate --json`: one run per policy replayed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimReport {
    /// Always [`SIM_SCHEMA`].
    pub schema: String,
    /// The host of the trace.
    pub host: String,
    /// Which estimates the policy saw: `causal`, `oracle` or `none`.
    pub estimates: String,
    /// One run per policy.
    pub runs: Vec<SimRun>,
}

impl SimReport {
    /// A report for `host` with no runs.
    pub fn new(host: impl Into<String>, estimates: impl Into<String>) -> Self {
        Self {
            schema: SIM_SCHEMA.to_string(),
            host: host.into(),
            estimates: estimates.into(),
            runs: Vec::new(),
        }
    }
}

/// Order statistics of a set of times (ms), by nearest rank.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TimeStats {
    /// How many values.
    pub count: u64,
    /// The median.
    pub p50_ms: u64,
    /// The 95th percentile.
    pub p95_ms: u64,
    /// The largest.
    pub max_ms: u64,
    /// The mean, rounded down.
    pub mean_ms: u64,
}

/// The waits of one class or one project.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WaitGroup {
    /// `class` or `project`.
    pub by: String,
    /// The class, or the project (`""` for none).
    pub name: String,
    /// From filing a ticket to its admission.
    pub wait: TimeStats,
}

/// Use of one resource dimension over the run.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DimUse {
    /// `cpu` (cores), `ram` (GiB), `gpu` (devices) or `pool.<name>` (slots).
    pub dim: String,
    /// Held amount × time, in unit-hours.
    pub resource_hours: f64,
    /// Held over available, from the first submission to the last end.
    pub utilisation: f64,
    /// The same, counted only while an unheld ticket waited.
    pub backlog_utilisation: f64,
    /// Free amount × time while an unheld ticket waited, in unit-hours.
    pub stranded_hours: f64,
}

/// Supersede over the run.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SupersedeUse {
    /// Jobs superseded.
    pub victims: u64,
    /// Recorded run time (ms) of superseded work that never ran.
    pub saved_ms: u64,
    /// Run time (ms) spent on superseded work before it was stopped.
    pub wasted_ms: u64,
}

/// Backfill over the run.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BackfillUse {
    /// Admissions ahead of unheld tickets.
    pub count: u64,
    /// Backfilled leases that held their needs past their bound
    /// (`backfill_overrun` records).
    pub overruns: u64,
}

/// The longest wait of one class against its starvation bound.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StarvationCheck {
    /// The class.
    pub class: QueueClass,
    /// Its longest wait (ms).
    pub max_wait_ms: u64,
    /// Its `[queue.max_wait]` bound, when set.
    pub bound_ms: Option<u64>,
    /// Whether the longest wait is within the bound (true without one).
    pub within: bool,
}

/// What the simulator did, for its cost bound and its causality check.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SimOps {
    /// Distinct event times processed.
    pub events: u64,
    /// Decision passes.
    pub passes: u64,
    /// Calls of the policy's `decide`.
    pub decide_calls: u64,
    /// History samples read for causal estimates.
    pub causal_reads: u64,
    /// Of those, samples that finished after the decision (always 0).
    pub causal_violations: u64,
}

/// One replay of a trace under one policy.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimRun {
    /// The objective (`fifo`, `wspt`, ...).
    pub policy: String,
    /// The backfill mode.
    pub backfill: String,
    /// Jobs replayed.
    pub jobs: u64,
    /// Nodes replayed.
    pub nodes: u64,
    /// Nodes admitted.
    pub admitted: u64,
    /// Nodes refused (needs above the capacity).
    pub refused: u64,
    /// Waits per class and per project.
    pub waits: Vec<WaitGroup>,
    /// From each job's submission to its last node's end.
    pub flow: TimeStats,
    /// From the first submission to the last end (ms).
    pub makespan_ms: u64,
    /// Use per resource dimension.
    pub resources: Vec<DimUse>,
    /// Supersede.
    pub supersede: SupersedeUse,
    /// Backfill.
    pub backfill_use: BackfillUse,
    /// Jain's fairness index over the projects' mean slowdowns (1 is fair).
    pub jain_fairness: f64,
    /// The longest wait per class against its bound.
    pub starvation: Vec<StarvationCheck>,
    /// How far each simulated admission fell from the recorded one (ms),
    /// over the nodes admitted in both; absent when the trace records none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admit_error: Option<TimeStats>,
    /// Nodes admitted in the record but not in the simulation, or the other
    /// way round.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub admit_unmatched: u64,
    /// The simulator's own counts.
    pub ops: SimOps,
    /// sha256 of the schedule: every node's job, index, admission, end and
    /// outcome, in job and index order.
    pub digest: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace() -> Trace {
        let header = TraceHeader::new("h", ResourceNeeds::new().with_cpu_millis(4000), 0, 10_000);
        let a = TraceJob::new("a", 5, QueueClass::Batch)
            .with_node(
                TraceNode::new(1, "test", ResourceNeeds::new().with_cpu_millis(1000), 10)
                    .with_preds(vec![0]),
            )
            .with_node(TraceNode::new(0, "build", ResourceNeeds::new(), 20));
        let b = TraceJob::new("b", 1, QueueClass::Ci);
        Trace::new(header, vec![a, b])
    }

    #[test]
    fn jobs_sort_by_submission_and_nodes_by_index() {
        let t = trace();
        let ids: Vec<&str> = t.jobs.iter().map(|j| j.job_id.as_str()).collect();
        assert_eq!(ids, ["b", "a"]);
        let idx: Vec<u32> = t.jobs[1].nodes.iter().map(|n| n.idx).collect();
        assert_eq!(idx, [0, 1]);
    }

    #[test]
    fn jsonl_round_trips_in_any_line_order() {
        let t = trace();
        let text = t.to_jsonl().unwrap();
        assert_eq!(text.lines().count(), 3);
        assert_eq!(Trace::from_jsonl(&text).unwrap(), t);
        let mut lines: Vec<&str> = text.lines().collect();
        lines.swap(1, 2);
        assert_eq!(Trace::from_jsonl(&lines.join("\n")).unwrap(), t);
    }

    #[test]
    fn bad_traces_name_the_line() {
        let text = trace().to_jsonl().unwrap();
        let other = text.replacen(TRACE_SCHEMA, "blut.trace/v9", 1);
        assert!(Trace::from_jsonl(&other).unwrap_err().contains("line 1"));
        let twice = format!("{text}{}", text.lines().nth(1).unwrap());
        assert!(
            Trace::from_jsonl(&twice)
                .unwrap_err()
                .contains("appears twice")
        );
        let dangling = text.replace("\"preds\":[0]", "\"preds\":[7]");
        assert!(Trace::from_jsonl(&dangling).unwrap_err().contains("node 7"));
        assert!(Trace::from_jsonl("").is_err());
    }
}
