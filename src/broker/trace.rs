// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue traces (0.4 scheduling track, docs/HOST_SCHEDULING.md, section
//! S3-sim): export what the host recorded as one trace (`blut queue trace
//! export`, schema `blut_types::trace::TRACE_SCHEMA`) for `broker::sim` to
//! replay.
//!
//! It reads, and never writes:
//! - each job directory: `plan.json` (nodes, labels, needs, edges),
//!   `status.jsonl` (begin, admission, pauses, end and outcome of each
//!   node), `launch.json` (class, ticket metadata, failure policy) and
//!   `provenance.json` (repository);
//! - the ledger's `events.jsonl` (and `events.jsonl.1`): a job's first
//!   `file` record gives its arrival, class and ticket metadata, as filed;
//! - `history/durations.jsonl`: the samples that ended before the window
//!   become the trace's history seed.
//!
//! A job arrives at its first `file` record, else at its first `stage_begin`
//! or `stage_skipped`, else at the time its id encodes. A node's duration is
//! from its admission (else its begin) to its end, less the time it was
//! paused; one still open at the export runs until then (`incomplete`).

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::admission::{NodeResources, QueueClass, ResourceNeeds};
use blut_types::sched::TicketMeta;
use blut_types::trace::{OnFailure, Trace, TraceHeader, TraceJob, TraceNode, TraceOutcome};
use serde::Deserialize;
use serde_json::Value;

use crate::config::broker::BrokerConfig;
use crate::framework::graph::{self, NodeStatus, PlanGraph};

/// Whether the ledger writes `file` and `withdraw` records to
/// `events.jsonl` (`blut_types::sched::EVENT_FILE`, `EVENT_WITHDRAW`). On
/// since S3-sim: [`export`] reads a job's arrival and ticket metadata from
/// its first `file` record.
pub(crate) const RECORD_FILE_EVENTS: bool = true;

/// What to export.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExportOptions {
    /// Only jobs that arrived at or after this time (unix ms).
    pub(crate) since_ms: Option<u64>,
    /// Only jobs that arrived before this time (unix ms).
    pub(crate) until_ms: Option<u64>,
    /// The capacity to record, instead of `[queue.capacity]` and the probe.
    pub(crate) capacity: Option<ResourceNeeds>,
}

/// A job's first `file` record.
#[derive(Debug, Clone)]
struct Filed {
    at_ms: u64,
    class: Option<QueueClass>,
    meta: Option<TicketMeta>,
}

/// `launch.json`, read leniently.
#[derive(Debug, Default, Deserialize)]
struct Launch {
    #[serde(default)]
    class: Option<QueueClass>,
    #[serde(default)]
    ticket: Option<TicketMeta>,
    #[serde(default)]
    failure_policy: Option<String>,
}

/// The trace of what `jobs_dir` and `admission_dir` record, under `cfg`'s
/// `[queue]` table, as of `now_ms`. Read-only.
pub(crate) fn export(
    cfg: &BrokerConfig,
    jobs_dir: &Path,
    admission_dir: &Path,
    opts: &ExportOptions,
    now_ms: u64,
) -> anyhow::Result<Trace> {
    let filed = filed_events(admission_dir);
    let mut ids: Vec<String> = match std::fs::read_dir(jobs_dir) {
        Ok(entries) => entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => anyhow::bail!("{}: {e}", jobs_dir.display()),
    };
    ids.sort();
    let until = opts.until_ms.unwrap_or(now_ms);
    let mut jobs = Vec::new();
    for id in ids {
        let Some(job) = export_job(&id, &jobs_dir.join(&id), filed.get(&id), until)? else {
            continue;
        };
        if opts.since_ms.is_some_and(|s| job.submit_ms < s) || job.submit_ms >= until {
            continue;
        }
        jobs.push(job);
    }
    let from = opts
        .since_ms
        .or_else(|| jobs.iter().map(|j| j.submit_ms).min())
        .unwrap_or(until);
    let capacity = opts.capacity.clone().unwrap_or_else(|| host_capacity(cfg));
    let policy =
        serde_json::to_value(&cfg.queue).map_err(|e| anyhow::anyhow!("[queue] as JSON: {e}"))?;
    let durations = admission_dir
        .join(super::history::HISTORY_DIR)
        .join(super::history::DURATIONS_FILE);
    let seed = if durations.exists() {
        super::history::read_samples_at(&durations)
            .map_err(|e| anyhow::anyhow!("{}: {e}", durations.display()))?
            .into_iter()
            .filter(|s| s.finished_unix_ms < from)
            .collect()
    } else {
        Vec::new()
    };
    let header = TraceHeader::new(crate::host_identity::hostname(), capacity, from, until)
        .with_policy(policy)
        .with_history_seed(seed);
    Ok(Trace::new(header, jobs))
}

/// The first `file` record of each job in `events.jsonl.1` and
/// `events.jsonl`. Lines that do not parse are skipped.
fn filed_events(admission_dir: &Path) -> BTreeMap<String, Filed> {
    let mut out: BTreeMap<String, Filed> = BTreeMap::new();
    for name in ["events.jsonl.1", "events.jsonl"] {
        let Ok(body) = std::fs::read_to_string(admission_dir.join(name)) else {
            continue;
        };
        for line in body.lines() {
            let Ok(event) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if event.get("event").and_then(Value::as_str) != Some(blut_types::sched::EVENT_FILE) {
                continue;
            }
            let (Some(job), Some(at_ms)) = (
                event.get("job_id").and_then(Value::as_str),
                event.get("at_ms").and_then(Value::as_u64),
            ) else {
                continue;
            };
            let seen = Filed {
                at_ms,
                class: event
                    .get("class")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok()),
                meta: event
                    .get("meta")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok()),
            };
            match out.get(job) {
                Some(first) if first.at_ms <= at_ms => {}
                _ => {
                    out.insert(job.to_string(), seen);
                }
            }
        }
    }
    out
}

/// What the status log says of a node beyond `fold_job`: its last
/// attempt's admission wait and paused time.
#[derive(Debug, Default, Clone, Copy)]
struct Extras {
    waited_ms: Option<u64>,
    paused_ms: u64,
}

fn extras(lines: &[String], n: usize) -> (Vec<Extras>, Option<u64>) {
    let mut out = vec![Extras::default(); n];
    let mut first_begin: Option<u64> = None;
    for line in lines {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = event.get("kind").and_then(Value::as_str).unwrap_or("");
        let at = event.get("at_ms").and_then(Value::as_u64);
        if matches!(kind, "stage_begin" | "stage_skipped")
            && let Some(at) = at
        {
            first_begin = Some(first_begin.map_or(at, |f| f.min(at)));
        }
        let Some(node) = event
            .get("node_idx")
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| out.get_mut(i))
        else {
            continue;
        };
        let field = |name| event.get(name).and_then(Value::as_u64);
        match kind {
            "stage_begin" => *node = Extras::default(),
            "stage_admitted" => node.waited_ms = field("waited_ms"),
            "stage_resumed" => {
                node.paused_ms = node
                    .paused_ms
                    .saturating_add(field("paused_ms").unwrap_or(0));
            }
            _ => {}
        }
    }
    (out, first_begin)
}

/// A grant as needs (devices, not their VRAM).
fn grant_needs(grant: &NodeResources) -> ResourceNeeds {
    let devices = u32::try_from(grant.gpu_devices.len()).unwrap_or(u32::MAX);
    let mut needs = ResourceNeeds::new()
        .with_cpu_millis(grant.cpu_millis)
        .with_ram_bytes(grant.ram_bytes)
        .with_gpu(devices, 0);
    for (pool, slots) in &grant.pools {
        needs = needs.with_pool(pool.clone(), *slots);
    }
    needs
}

/// One job of the trace; `None` without a readable `plan.json` or an
/// arrival time.
fn export_job(
    id: &str,
    dir: &Path,
    filed: Option<&Filed>,
    until_ms: u64,
) -> anyhow::Result<Option<TraceJob>> {
    let Some(plan) = PlanGraph::read_from(dir) else {
        return Ok(None);
    };
    let lines = crate::jobs::read_status_lines_at(dir)
        .map_err(|e| anyhow::anyhow!("{}: {e}", dir.display()))?;
    let observed = graph::fold_job(&plan, &lines);
    let (extras, first_begin) = extras(&lines, plan.nodes.len());
    let launch: Launch = std::fs::read(dir.join("launch.json"))
        .ok()
        .and_then(|body| serde_json::from_slice(&body).ok())
        .unwrap_or_default();
    let id_ms = crate::jobs::job_id_unix(id)
        .and_then(|s| u64::try_from(s).ok())
        .map(|s| s.saturating_mul(1000));
    let Some(submit_ms) = filed.map(|f| f.at_ms).or(first_begin).or(id_ms) else {
        return Ok(None);
    };
    let class = filed
        .and_then(|f| f.class)
        .or(launch.class)
        .unwrap_or_default();
    let meta = filed
        .and_then(|f| f.meta.clone())
        .or(launch.ticket)
        .unwrap_or_default();
    let on_failure = match launch.failure_policy.as_deref() {
        Some("continue_independent") => OnFailure::KeepGoing,
        _ => OnFailure::FailFast,
    };
    let repo = crate::jobs::read_provenance_at(dir)
        .ok()
        .flatten()
        .and_then(|p| p.repo);
    let mut preds: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let arcs = plan
        .edges
        .iter()
        .map(|e| (e.from, e.to))
        .chain(plan.condition_gates.iter().map(|g| (g.condition, g.target)));
    for (from, to) in arcs {
        if let Ok(from) = u32::try_from(from) {
            preds.entry(to).or_default().push(from);
        }
    }
    let mut job = TraceJob::new(id, submit_ms, class)
        .with_meta(meta)
        .with_on_failure(on_failure);
    if let Some(repo) = repo {
        job = job.with_repo(repo);
    }
    for node in &plan.nodes {
        let Ok(idx) = u32::try_from(node.idx) else {
            continue;
        };
        let seen = observed.get(node.idx).cloned().unwrap_or_default();
        let extra = extras.get(node.idx).copied().unwrap_or_default();
        let outcome = match seen.status {
            Some(NodeStatus::Done) => TraceOutcome::Done,
            Some(NodeStatus::Failed) => TraceOutcome::Failed,
            Some(NodeStatus::Killed) => TraceOutcome::Cancelled,
            Some(NodeStatus::Skipped) => TraceOutcome::Cached,
            Some(NodeStatus::UpstreamFailed | NodeStatus::Pruned | NodeStatus::NotSelected) => {
                TraceOutcome::UpstreamFailed
            }
            _ => TraceOutcome::Incomplete,
        };
        let start = match (seen.begin_at_ms, seen.admit_at_ms) {
            (Some(begin), Some(admit)) => Some(begin.max(admit)),
            (one, other) => one.or(other),
        };
        let duration_ms = match (outcome, start) {
            (TraceOutcome::Cached | TraceOutcome::UpstreamFailed, _) | (_, None) => 0,
            (_, Some(start)) => seen
                .end_at_ms
                .unwrap_or(until_ms)
                .saturating_sub(start)
                .saturating_sub(extra.paused_ms),
        };
        let needs = node
            .needs
            .clone()
            .or_else(|| seen.grant.as_ref().map(grant_needs))
            .unwrap_or_default();
        let workload = node
            .label
            .clone()
            .unwrap_or_else(|| node.stage_name.clone());
        let mut preds_of = preds.remove(&node.idx).unwrap_or_default();
        preds_of.sort_unstable();
        preds_of.dedup();
        let mut out = TraceNode::new(idx, workload, needs, duration_ms)
            .with_preds(preds_of)
            .with_outcome(outcome)
            .with_paused_ms(extra.paused_ms);
        out.admit_ms = seen.admit_at_ms;
        out.wait_ms = extra.waited_ms;
        job = job.with_node(out);
    }
    Ok(Some(job))
}

/// The capacity the ledger checks: `[queue.capacity]` overrides, else the
/// available parallelism, the probed RAM less `[queue.admission] reserve`
/// and the probed GPUs, plus every pool's slots (as `ledger::HostCapacity`
/// and `estimate::host_capacity` read it).
fn host_capacity(cfg: &BrokerConfig) -> ResourceNeeds {
    let over = cfg.queue.capacity();
    let snapshot = (over.ram_bytes.is_none() || over.gpu.is_none())
        .then(super::probe::ResourceSnapshot::probe);
    let cpu_millis = over.cpu_millis.unwrap_or_else(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        u32::try_from(cores.saturating_mul(1000)).unwrap_or(u32::MAX)
    });
    let ram_bytes = super::mem_admit::ram_capacity(
        over.ram_bytes,
        snapshot
            .as_ref()
            .map_or(0, |s| (s.mem_total_gb * (1u64 << 30) as f64) as u64),
        cfg.queue.admission().reserve,
    );
    let (gpus, max_vram) = match over.gpu {
        Some(n) => (n, u64::MAX),
        None => {
            let vram: Vec<u64> = snapshot
                .as_ref()
                .map(|s| {
                    s.gpus
                        .iter()
                        .map(|g| match g.vram_total_mib {
                            0 => u64::MAX,
                            mib => mib,
                        })
                        .collect()
                })
                .unwrap_or_default();
            (
                u32::try_from(vram.len()).unwrap_or(u32::MAX),
                vram.iter().copied().max().unwrap_or(u64::MAX),
            )
        }
    };
    let mut capacity = ResourceNeeds::new()
        .with_cpu_millis(cpu_millis)
        .with_ram_bytes(ram_bytes)
        .with_gpu(gpus, max_vram);
    for (name, pool) in cfg.pools.iter() {
        capacity = capacity.with_pool(name.to_string(), pool.slots);
    }
    capacity
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    /// A two-node job: `build` (admitted after a 500 ms wait, paused 1 s)
    /// then `test`, a cache hit; filed with a project and a priority.
    fn record(root: &Path) {
        let job = root.join("jobs/20261201-120000-000000001");
        write(
            &job.join("plan.json"),
            r#"{"name":"p","nodes":[
                {"idx":0,"stage_name":"command","args_summary":"","label":"build","needs":{"cpu_millis":2000}},
                {"idx":1,"stage_name":"test","args_summary":""}],
               "edges":[{"from":0,"to":1}]}"#,
        );
        write(
            &job.join("launch.json"),
            r#"{"schema":"blut.launch/v1","class":"batch","failure_policy":"continue_independent","code_identity":"00","host":"h"}"#,
        );
        write(
            &job.join("provenance.json"),
            r#"{"blut_build":"0","started_unix":1796126400,"repo":"https://example.org/o/r.git"}"#,
        );
        write(
            &job.join("status.jsonl"),
            concat!(
                r#"{"kind":"stage_begin","node_idx":0,"stage_name":"command","at_ms":1796126400100}"#,
                "\n",
                r#"{"kind":"stage_admitted","node_idx":0,"stage_name":"command","waited_ms":500,"at_ms":1796126400600}"#,
                "\n",
                r#"{"kind":"stage_paused","node_idx":0,"at_ms":1796126401600}"#,
                "\n",
                r#"{"kind":"stage_resumed","node_idx":0,"paused_ms":1000,"at_ms":1796126402600}"#,
                "\n",
                r#"{"kind":"stage_end","node_idx":0,"stage_name":"command","elapsed":{"secs":4,"nanos":0},"at_ms":1796126404600}"#,
                "\n",
                r#"{"kind":"stage_skipped","node_idx":1,"stage_name":"test","at_ms":1796126404700}"#,
                "\n"
            ),
        );
        write(
            &root.join("admission/events.jsonl"),
            concat!(
                r#"{"at_ms":1796126400100,"event":"file","job_id":"20261201-120000-000000001","node_idx":0,"class":"ci","meta":{"project":"github.com/o/r","priority":2}}"#,
                "\n",
                r#"{"at_ms":1796126400600,"event":"admit","job_id":"20261201-120000-000000001","node_idx":0}"#,
                "\n"
            ),
        );
    }

    #[test]
    fn a_recorded_job_becomes_a_trace_job() {
        let dir = tempfile::tempdir().unwrap();
        record(dir.path());
        let opts = ExportOptions {
            capacity: Some(ResourceNeeds::new().with_cpu_millis(8000)),
            ..ExportOptions::default()
        };
        let trace = export(
            &BrokerConfig::default(),
            &dir.path().join("jobs"),
            &dir.path().join("admission"),
            &opts,
            1_796_126_500_000,
        )
        .unwrap();
        assert_eq!(trace.header.window.from_ms, 1_796_126_400_100);
        assert_eq!(trace.header.capacity.cpu_millis, 8000);
        let job = &trace.jobs[0];
        assert_eq!(job.submit_ms, 1_796_126_400_100);
        assert_eq!(job.class, QueueClass::Ci, "the file record wins");
        assert_eq!(job.meta.priority, 2);
        assert_eq!(job.on_failure, OnFailure::KeepGoing);
        assert_eq!(job.repo.as_deref(), Some("https://example.org/o/r.git"));
        let build = &job.nodes[0];
        assert_eq!(build.workload, "build");
        assert_eq!(
            build.duration_ms, 3000,
            "4 s from admission less 1 s paused"
        );
        assert_eq!(build.admit_ms, Some(1_796_126_400_600));
        assert_eq!(build.wait_ms, Some(500));
        assert_eq!(build.paused_ms, 1000);
        let test = &job.nodes[1];
        assert_eq!(test.outcome, TraceOutcome::Cached);
        assert_eq!(test.preds, [0]);
        // The trace reads back.
        assert_eq!(
            Trace::from_jsonl(&trace.to_jsonl().unwrap()).unwrap(),
            trace
        );
    }

    #[test]
    fn the_window_selects_jobs_by_arrival() {
        let dir = tempfile::tempdir().unwrap();
        record(dir.path());
        let export_with = |since_ms, until_ms| {
            let opts = ExportOptions {
                since_ms,
                until_ms,
                capacity: Some(ResourceNeeds::new()),
            };
            export(
                &BrokerConfig::default(),
                &dir.path().join("jobs"),
                &dir.path().join("admission"),
                &opts,
                1_796_126_500_000,
            )
            .unwrap()
            .jobs
            .len()
        };
        assert_eq!(export_with(None, None), 1);
        assert_eq!(export_with(Some(1_796_126_400_101), None), 0);
        assert_eq!(export_with(None, Some(1_796_126_400_100)), 0);
    }

    #[test]
    fn file_records_are_on() {
        const { assert!(RECORD_FILE_EVENTS) };
    }
}
