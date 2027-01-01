// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Explains a run from the files its job already has: progress, what it used,
//! what went wrong. Written by package SA-diagnose (docs/EXPERIMENTS.md §9
//! "SA-diagnose").
//!
//! Everything here reads, and nothing changes a run: `KillOnNaN`, the early
//! stopping rules and retries stay where they are. The files:
//!
//! - `status.jsonl`: each node's `stage_begin`, `stage_end`, `stage_failed`,
//!   its steps (`StageStep` updates with a `step`: a CONTRACT §1 control line,
//!   a `BLUT_METRIC` line or a tqdm count) and the GPU sampler's `gpu_gauge`
//!   samples, each line stamped with `at_ms`;
//! - `logs/<idx>-<stage>/attempt-<n>/usage.json` and `stderr.log` of the
//!   newest attempt;
//! - `stages/<idx>-<stage>/out/blut-node.json`, which a node that wrote its
//!   outputs leaves;
//! - `trial.json`, for the node that trains.
//!
//! [`Watch`] puts them together with the experiment's board for
//! `blut exp watch` and `blut exp submit`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::BufRead as _;
use std::path::{Path, PathBuf};

use blut_types::experiment::view::{
    ArmRow, ArmStatus, CurvePoint, CurveSide, ExpBoard, TrialRow, TrialState,
};
use blut_types::experiment::{ExpRecord, Finding, FindingLevel, Measured, TrialOutcome};
use serde_json::Value;

use crate::error::Result;
use crate::exp::ledger::ExpLedger;
use crate::exp::view::{self, Sources, ViewOptions};
use crate::framework::control::StepMetrics;
use crate::framework::gpu_sampler::{STARVED_CONSECUTIVE, STARVED_UTIL_PCT};

/// The step times the median is taken over: the newest this many.
pub const STEP_WINDOW: usize = 50;

/// The first reports, which load data and compile, are not step times.
pub const WARMUP_REPORTS: usize = 2;

/// A run is stalled when no step came for this many times its usual step time…
pub const STALL_FACTOR: f64 = 20.0;

/// …and for at least this long, so a fast loop that pauses to save is not.
pub const STALL_FLOOR_MS: u64 = 30_000;

/// A live run with no step after this long gets `run.no_steps`.
pub const NO_STEPS_AFTER_MS: u64 = 300_000;

/// Update kinds that are not training steps.
const NOT_STEPS: &[&str] = &[
    "gpu_gauge",
    "gpu_starved",
    "eval",
    "saved",
    "done",
    "failed",
    "heartbeat",
];

/// How far a run is.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Progress {
    /// The last step it reported; within the epoch when `epoch_bar`.
    pub step: i64,
    /// The steps it will take; of the epoch when `epoch_bar`.
    pub total: Option<i64>,
    /// The count starts again every epoch, so it gives no time left.
    pub epoch_bar: bool,
    /// The epoch of a progress bar, from 1. `None` when the steps come from
    /// the program's own lines.
    pub epoch: Option<u32>,
    /// Median time per step.
    pub step_ms_p50: Option<f64>,
    /// Time from the start to the first step.
    pub first_step_ms: Option<u64>,
    /// Time left.
    pub eta_ms: Option<u64>,
    /// When the last step was reported (Unix ms).
    pub last_step_at_ms: Option<u64>,
    /// The last finite `loss` it reported.
    pub loss: Option<f64>,
}

impl Progress {
    /// `1200/3000`, `epoch 3, 120/469` or `step 1200`.
    pub fn text(&self) -> String {
        match (self.epoch.filter(|_| self.epoch_bar), self.total) {
            (Some(epoch), Some(total)) => format!("epoch {epoch}, {}/{total}", self.step),
            (Some(epoch), None) => format!("epoch {epoch}, step {}", self.step),
            (None, Some(total)) => format!("{}/{total}", self.step),
            (None, None) => format!("step {}", self.step),
        }
    }
}

/// How far node `node_idx` of the job at `job_dir` is. `None` before its
/// first step.
pub fn progress(job_dir: &Path, node_idx: u32) -> Option<Progress> {
    JobLog::read(job_dir).node(node_idx)?.progress()
}

/// What that node used and how fast it went. `None` when it never started.
pub fn measured(job_dir: &Path, node_idx: u32) -> Option<Measured> {
    measured_of(&JobLog::read(job_dir), job_dir, node_idx)
}

/// What went wrong in the job, or is worth knowing, now.
pub fn findings(job_dir: &Path) -> Vec<Finding> {
    findings_with(job_dir, &Limits::now())
}

/// What went wrong in the job, or is worth knowing, at `limits.now_ms` and
/// against its limits.
pub fn findings_with(job_dir: &Path, limits: &Limits) -> Vec<Finding> {
    findings_of(&JobLog::read(job_dir), job_dir, limits)
}

/// The time a job is judged at, and what it may take.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Limits {
    /// Now (Unix ms).
    pub now_ms: u64,
    /// The running time after which the trial is stopped.
    pub ceiling_ms: Option<u64>,
    /// What is left of the experiment's wall-time budget.
    pub budget_left_ms: Option<u64>,
}

impl Limits {
    /// Now, with no limits.
    pub fn now() -> Self {
        Self::at(now_unix_ms())
    }

    /// At `now_ms`, with no limits.
    pub fn at(now_ms: u64) -> Self {
        Self {
            now_ms,
            ..Self::default()
        }
    }

    /// Stopped after `ceiling_ms` of running; 0 is no limit.
    pub fn with_ceiling_ms(mut self, ceiling_ms: Option<u64>) -> Self {
        self.ceiling_ms = ceiling_ms.filter(|ms| *ms > 0);
        self
    }

    /// With `budget_left_ms` of the budget left.
    pub fn with_budget_left_ms(mut self, budget_left_ms: Option<u64>) -> Self {
        self.budget_left_ms = budget_left_ms;
        self
    }
}

// ── reading the files ──────────────────────────────────────────────

/// A job's `status.jsonl`, by node, for the newest attempt of each.
#[derive(Debug, Default)]
struct JobLog {
    nodes: BTreeMap<u32, NodeLog>,
}

#[derive(Debug, Default)]
struct NodeLog {
    stage: String,
    begun_at: Option<u64>,
    last_at: Option<u64>,
    end: Option<End>,
    reports: Vec<Report>,
    gauges: Vec<Gauge>,
    starved: bool,
    /// The first step with a non-finite value: its step and the key.
    non_finite: Option<(Option<i64>, String)>,
    loss: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
enum End {
    Done(u64),
    Failed { at: u64, error: String },
}

#[derive(Debug, Clone, Copy)]
struct Report {
    at_ms: Option<u64>,
    step: i64,
    total: Option<i64>,
    bar: bool,
}

#[derive(Debug, Clone, Copy)]
struct Gauge {
    util: Option<f64>,
    run_mem_mib: Option<f64>,
}

impl JobLog {
    /// `job_dir/status.jsonl`. A missing file or a line that does not parse
    /// gives what could be read.
    fn read(job_dir: &Path) -> Self {
        let mut log = Self::default();
        let Ok(file) = std::fs::File::open(job_dir.join("status.jsonl")) else {
            return log;
        };
        for line in std::io::BufReader::new(file).lines() {
            let Ok(line) = line else { break };
            if let Ok(event) = serde_json::from_str::<Value>(&line) {
                log.add(&event);
            }
        }
        log
    }

    fn add(&mut self, event: &Value) {
        let Some(idx) = event
            .get("node_idx")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
        else {
            return;
        };
        let at = event.get("at_ms").and_then(Value::as_u64);
        let kind = event.get("kind").and_then(Value::as_str).unwrap_or("");
        if kind == "stage_begin" {
            // A new attempt starts from nothing.
            self.nodes.insert(idx, NodeLog::default());
        }
        let node = self.nodes.entry(idx).or_default();
        if let Some(stage) = event.get("stage_name").and_then(Value::as_str) {
            node.stage = stage.to_string();
        }
        if at.is_some() {
            node.last_at = at;
        }
        match kind {
            "stage_begin" => node.begun_at = at,
            "stage_end" => node.end = Some(End::Done(at.unwrap_or(0))),
            "stage_failed" => {
                let error = event.get("error").and_then(Value::as_str).unwrap_or("");
                node.end = Some(End::Failed {
                    at: at.unwrap_or(0),
                    error: error.to_string(),
                });
            }
            "stage_step" => {
                if let Some(update) = event.get("update") {
                    node.step(update, at, idx);
                }
            }
            _ => {}
        }
    }

    fn node(&self, idx: u32) -> Option<&NodeLog> {
        self.nodes.get(&idx)
    }

    /// The node that trains: `trial.json`'s, else the one with the most steps.
    fn train_node(&self, job_dir: &Path) -> Option<u32> {
        model_node(job_dir).or_else(|| {
            self.nodes
                .iter()
                .filter(|(_, n)| !n.reports.is_empty())
                .max_by_key(|(_, n)| n.reports.len())
                .map(|(idx, _)| *idx)
        })
    }
}

impl NodeLog {
    fn step(&mut self, update: &Value, at_ms: Option<u64>, idx: u32) {
        let kind = update.get("kind").and_then(Value::as_str);
        match kind {
            Some("gpu_gauge") => {
                self.gauges.push(Gauge {
                    util: update.get("gpu_util").and_then(Value::as_f64),
                    run_mem_mib: update.get("run_mem_mib").and_then(Value::as_f64),
                });
                return;
            }
            Some("gpu_starved") => {
                self.starved = true;
                return;
            }
            _ => {}
        }
        let step = update.get("step").and_then(as_count);
        let metrics = StepMetrics {
            node_idx: idx,
            stage_name: &self.stage,
            update,
        };
        if self.non_finite.is_none() && metrics.has_non_finite() {
            self.non_finite = Some((step, non_finite_key(update)));
        }
        if let Some(loss) = update.get("loss").and_then(Value::as_f64) {
            self.loss = Some(loss);
        }
        if kind.is_some_and(|k| NOT_STEPS.contains(&k)) {
            return;
        }
        let Some(step) = step else { return };
        // What the engine makes of a tqdm count: exactly a step and a total.
        let bar = update
            .as_object()
            .is_some_and(|o| o.keys().all(|k| k == "step" || k == "total"));
        self.reports.push(Report {
            at_ms,
            step,
            total: update.get("total").and_then(as_count),
            bar,
        });
    }

    fn progress(&self) -> Option<Progress> {
        // A line that gives step and total itself wins over any bar.
        let with_total: Vec<Report> = self
            .reports
            .iter()
            .filter(|r| !r.bar && r.total.is_some())
            .copied()
            .collect();
        let (reports, is_bar) = if !with_total.is_empty() {
            (with_total, false)
        } else if self.reports.iter().any(|r| r.bar) {
            (
                self.reports.iter().filter(|r| r.bar).copied().collect(),
                true,
            )
        } else {
            (self.reports.clone(), false)
        };
        let reports = dedupe(&reports);
        let last = *reports.last()?;
        let restarts = if is_bar {
            reports.windows(2).filter(|w| w[1].step < w[0].step).count()
        } else {
            0
        };
        let epoch_bar = restarts > 0;
        let step_ms_p50 = step_ms_p50(&reports);
        let first_step_ms = match (self.begun_at, reports[0].at_ms) {
            (Some(begun), Some(first)) => Some(first.saturating_sub(begun)),
            _ => None,
        };
        let eta_ms = match (last.total, step_ms_p50, epoch_bar) {
            (Some(total), Some(p50), false) => {
                Some(((total - last.step).max(0) as f64 * p50).round() as u64)
            }
            _ => None,
        };
        Some(Progress {
            step: last.step,
            total: last.total,
            epoch_bar,
            epoch: is_bar.then(|| u32::try_from(restarts + 1).unwrap_or(u32::MAX)),
            step_ms_p50,
            first_step_ms,
            eta_ms,
            last_step_at_ms: last.at_ms,
            loss: self.loss,
        })
    }

    fn running_ms(&self, now_ms: u64) -> Option<u64> {
        let begun = self.begun_at?;
        let until = match &self.end {
            Some(End::Done(at) | End::Failed { at, .. }) => *at,
            None => now_ms,
        };
        Some(until.saturating_sub(begun))
    }

    fn util_mean(&self) -> Option<f64> {
        let utils: Vec<f64> = self.gauges.iter().filter_map(|g| g.util).collect();
        (!utils.is_empty()).then(|| utils.iter().sum::<f64>() / utils.len() as f64)
    }

    fn vram_peak_mib(&self) -> Option<f64> {
        self.gauges
            .iter()
            .filter_map(|g| g.run_mem_mib)
            .reduce(f64::max)
    }
}

/// A step or a total: a non-negative integer, also when written `120.0`.
fn as_count(v: &Value) -> Option<i64> {
    v.as_i64().filter(|n| *n >= 0).or_else(|| {
        v.as_f64()
            .filter(|f| f.fract() == 0.0 && *f >= 0.0 && *f < i64::MAX as f64)
            .map(|f| f as i64)
    })
}

/// The first key whose value is not finite, for the finding's sentence.
fn non_finite_key(update: &Value) -> String {
    let Some(obj) = update.as_object() else {
        return String::new();
    };
    obj.iter()
        .find(|(_, value)| {
            StepMetrics {
                node_idx: 0,
                stage_name: "",
                update: value,
            }
            .has_non_finite()
        })
        .map(|(key, _)| key.clone())
        .unwrap_or_default()
}

/// One report per step: a repeat of the same step (a validation line at that
/// step) adds nothing.
fn dedupe(reports: &[Report]) -> Vec<Report> {
    let mut out: Vec<Report> = Vec::with_capacity(reports.len());
    for r in reports {
        match out.last_mut() {
            Some(last) if last.step == r.step => {
                if r.total.is_some() {
                    last.total = r.total;
                }
            }
            _ => out.push(*r),
        }
    }
    out
}

/// The median time per step over the newest [`STEP_WINDOW`] reports, the
/// first [`WARMUP_REPORTS`] left out. A pair across an epoch restart counts
/// nothing.
fn step_ms_p50(reports: &[Report]) -> Option<f64> {
    let kept = reports.get(WARMUP_REPORTS..)?;
    let kept = &kept[kept.len().saturating_sub(STEP_WINDOW + 1)..];
    let mut times: Vec<f64> = kept
        .windows(2)
        .filter_map(|w| {
            let steps = w[1].step - w[0].step;
            let ms = w[1].at_ms?.checked_sub(w[0].at_ms?)?;
            (steps > 0).then_some(ms as f64 / steps as f64)
        })
        .collect();
    if times.is_empty() {
        return None;
    }
    times.sort_by(f64::total_cmp);
    let mid = times.len() / 2;
    Some(if times.len() % 2 == 1 {
        times[mid]
    } else {
        (times[mid - 1] + times[mid]) / 2.0
    })
}

/// The newest attempt's log directory of node `idx`.
fn attempt_dir(job_dir: &Path, idx: u32) -> Option<PathBuf> {
    let prefix = format!("{idx}-");
    let mut best: Option<(u32, PathBuf)> = None;
    for stage in std::fs::read_dir(job_dir.join("logs")).ok()?.flatten() {
        if !stage.file_name().to_string_lossy().starts_with(&prefix) {
            continue;
        }
        let Ok(attempts) = std::fs::read_dir(stage.path()) else {
            continue;
        };
        for attempt in attempts.flatten() {
            let name = attempt.file_name().to_string_lossy().into_owned();
            let Some(n) = name
                .strip_prefix("attempt-")
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            if best.as_ref().is_none_or(|(b, _)| n > *b) {
                best = Some((n, attempt.path()));
            }
        }
    }
    best.map(|(_, path)| path)
}

/// The nodes with a log directory.
fn logged_nodes(job_dir: &Path) -> BTreeSet<u32> {
    let Ok(entries) = std::fs::read_dir(job_dir.join("logs")) else {
        return BTreeSet::new();
    };
    entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.split_once('-')?.0.parse().ok()
        })
        .collect()
}

/// `usage.json` of an attempt.
#[derive(Debug, Default, Clone, Copy)]
struct Usage {
    peak_ram_bytes: Option<u64>,
    oom_kills: Option<u64>,
    exit_code: Option<i64>,
    wall_ms: Option<u64>,
}

fn usage(attempt: Option<&Path>) -> Option<Usage> {
    let body = std::fs::read(attempt?.join("usage.json")).ok()?;
    let v: Value = serde_json::from_slice(&body).ok()?;
    Some(Usage {
        peak_ram_bytes: v.get("peak_ram_bytes").and_then(Value::as_u64),
        oom_kills: v.get("oom_kills").and_then(Value::as_u64),
        exit_code: v.get("exit_code").and_then(Value::as_i64),
        wall_ms: v.get("wall_ms").and_then(Value::as_u64),
    })
}

/// The last 256 KiB of an attempt's `stderr.log`.
fn stderr_tail(attempt: Option<&Path>) -> Option<String> {
    use std::io::{Read as _, Seek as _, SeekFrom};
    const TAIL: u64 = 256 * 1024;
    let mut file = std::fs::File::open(attempt?.join("stderr.log")).ok()?;
    let len = file.metadata().ok()?.len();
    file.seek(SeekFrom::Start(len.saturating_sub(TAIL))).ok()?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// The node that trains: `trial.json`'s `model_node`.
fn model_node(job_dir: &Path) -> Option<u32> {
    crate::exp::marker::read_trial_marker(job_dir)
        .ok()
        .flatten()
        .and_then(|m| m.model_node)
}

/// Whether node `idx` left a `blut-node.json` beside its outputs.
fn described(job_dir: &Path, idx: u32) -> bool {
    let prefix = format!("{idx}-");
    let Ok(entries) = std::fs::read_dir(job_dir.join("stages")) else {
        return false;
    };
    entries.flatten().any(|e| {
        e.file_name().to_string_lossy().starts_with(&prefix)
            && e.path()
                .join("out")
                .join(blut_types::cookbook::NODE_OUTPUT_FILE)
                .is_file()
    })
}

fn measured_of(log: &JobLog, job_dir: &Path, idx: u32) -> Option<Measured> {
    let node = log.node(idx);
    let usage = usage(attempt_dir(job_dir, idx).as_deref());
    if node.is_none() && usage.is_none() {
        return None;
    }
    let wall_ms = usage
        .and_then(|u| u.wall_ms)
        .or_else(|| {
            let n = node?;
            Some(n.last_at?.saturating_sub(n.begun_at?))
        })
        .unwrap_or(0);
    let progress = node.and_then(NodeLog::progress);
    let steps_seen = node.map(|n| dedupe(&n.reports).len() as u64);
    Some(
        Measured::new(wall_ms)
            .with_vram_peak_mib(
                node.and_then(NodeLog::vram_peak_mib)
                    .map(|m| m.round() as u64),
            )
            .with_ram_peak_mib(usage.and_then(|u| u.peak_ram_bytes).map(|b| b >> 20))
            .with_first_step_ms(progress.as_ref().and_then(|p| p.first_step_ms))
            .with_step_ms_p50(progress.as_ref().and_then(|p| p.step_ms_p50))
            .with_steps_seen(steps_seen.filter(|n| *n > 0))
            .with_gpu_util_mean(node.and_then(NodeLog::util_mean)),
    )
}

// ── findings ───────────────────────────────────────────────────────

/// What stderr says, by pattern: the first row with a pattern in the text
/// gives the code. A failure no row names is `run.exception`.
const STDERR_PATTERNS: &[(&str, &[&str])] = &[
    (
        "run.cuda_oom",
        &[
            "CUDA out of memory",
            "OutOfMemoryError: CUDA",
            "torch.OutOfMemoryError",
            "torch.cuda.OutOfMemoryError",
            "CUBLAS_STATUS_ALLOC_FAILED",
            "RESOURCE_EXHAUSTED: Out of memory",
            "HIP out of memory",
        ],
    ),
    ("run.ram_oom", &["MemoryError", "std::bad_alloc"]),
];

/// What a node's stage error says when it exited 0 without its outputs
/// (`commands::node::stage`).
const NO_OUTPUT_ERROR: &str = "exited 0 but did not write output";

/// The codes whose fix is followed by submitting the arm again.
pub const RESUBMIT_CODES: &[&str] = &[
    "run.exception",
    "run.cuda_oom",
    "run.ram_oom",
    "run.nan",
    "run.no_output",
];

/// The code `stderr` gets from [`STDERR_PATTERNS`].
fn stderr_code(stderr: &str) -> Option<&'static str> {
    STDERR_PATTERNS
        .iter()
        .find(|(_, patterns)| patterns.iter().any(|p| stderr.contains(p)))
        .map(|(code, _)| *code)
}

/// One frame of a Python traceback.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Frame {
    path: String,
    line: u32,
    func: String,
}

impl Frame {
    /// The path as the person knows it: inside a code snapshot, relative to
    /// its tree.
    fn shown_path(&self) -> &str {
        match self.path.rfind("/tree/") {
            Some(i) => &self.path[i + "/tree/".len()..],
            None => &self.path,
        }
    }

    fn text(&self) -> String {
        format!(
            "{}, line {}, in {}",
            self.shown_path(),
            self.line,
            self.func
        )
    }

    /// A frame in an installed library or in Python itself.
    fn is_library(&self) -> bool {
        const LIBRARY: &[&str] = &[
            "site-packages",
            "dist-packages",
            "/lib/python",
            "/lib64/python",
            "/usr/lib/",
        ];
        self.path.starts_with('<') || LIBRARY.iter().any(|l| self.path.contains(l))
    }
}

/// The last traceback in `stderr`: its exception line and the last frame in
/// the project's own files.
fn traceback(stderr: &str) -> Option<(String, Option<Frame>)> {
    let lines: Vec<&str> = stderr.lines().collect();
    let start = lines.iter().rposition(|l| {
        l.trim_start()
            .starts_with("Traceback (most recent call last)")
    })?;
    let mut frames = Vec::new();
    let mut exception = None;
    for line in &lines[start + 1..] {
        if let Some(frame) = parse_frame(line) {
            frames.push(frame);
        } else if !line.starts_with([' ', '\t']) && !line.trim().is_empty() {
            exception = Some(line.trim().to_string());
        }
    }
    let own = frames.iter().rev().find(|f| !f.is_library()).cloned();
    Some((exception.unwrap_or_else(|| "an exception".to_string()), own))
}

/// `  File "x.py", line 54, in main`.
fn parse_frame(line: &str) -> Option<Frame> {
    let rest = line.trim_start().strip_prefix("File \"")?;
    let (path, rest) = rest.split_once('"')?;
    let rest = rest.trim_start().strip_prefix(", line ")?;
    let (number, func) = match rest.split_once(", in ") {
        Some((n, f)) => (n, f.trim()),
        None => (rest, "<module>"),
    };
    Some(Frame {
        path: path.to_string(),
        line: number.trim().parse().ok()?,
        func: func.to_string(),
    })
}

/// The last line of `text` with something on it.
fn last_line(text: &str) -> Option<String> {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_string)
}

/// `7.66 GiB` from torch's "has a total capacity of 7.66 GiB".
fn gpu_size(stderr: &str) -> Option<String> {
    const LEAD: &str = "total capacity of ";
    let rest = &stderr[stderr.find(LEAD)? + LEAD.len()..];
    let mut words = rest.split_whitespace();
    let number = words.next()?;
    let unit = words.next()?.trim_end_matches([',', '.', ';']);
    Some(format!("{number} {unit}"))
}

fn finding(code: &str, level: FindingLevel, title: String, fix: &str) -> Finding {
    Finding::new(code, level, title).with_fix(Some(fix.to_string()))
}

/// Where a failed node stopped: `failed at step 2900`, or `failed`.
fn failed_at(node: Option<&NodeLog>) -> String {
    match node.and_then(NodeLog::progress) {
        Some(p) => format!("failed at step {}", p.step),
        None => "failed".to_string(),
    }
}

/// ` (train_v2.py, line 54, in main)`, or nothing.
fn frame_note(own: Option<&Frame>) -> String {
    own.map_or_else(String::new, |f| format!(" ({})", f.text()))
}

/// Why node `idx` failed, from its status, usage and stderr.
fn failure(job_dir: &Path, idx: u32, node: Option<&NodeLog>) -> Option<Finding> {
    let attempt = attempt_dir(job_dir, idx);
    let usage = usage(attempt.as_deref());
    let detail = attempt.as_ref().map(|a| stderr_path(a));
    let error = match node.and_then(|n| n.end.as_ref()) {
        Some(End::Failed { error, .. }) => Some(error.as_str()),
        _ => None,
    };
    let exit_code = usage.and_then(|u| u.exit_code);
    let failed = error.is_some() || exit_code.is_some_and(|c| c != 0);

    if let Some((step, key)) = node.and_then(|n| n.non_finite.clone()) {
        let what = if key.is_empty() { "a value" } else { &key };
        let (at, before) = match step {
            Some(s) => (format!(" at step {s}"), format!("before step {s}")),
            None => (String::new(), "before that".to_string()),
        };
        return Some(
            finding(
                "run.nan",
                FindingLevel::Error,
                format!("{what} was not finite{at}; the run was stopped there"),
                &format!("look at the learning rate and the data {before}"),
            )
            .with_detail(detail),
        );
    }
    if usage.and_then(|u| u.oom_kills).is_some_and(|k| k > 0) {
        let peak = usage
            .and_then(|u| u.peak_ram_bytes)
            .map_or_else(|| "unknown".to_string(), |b| format!("{} MiB", b >> 20));
        return Some(
            finding(
                "run.ram_oom",
                FindingLevel::Error,
                format!("the kernel killed it at its RAM limit (peak {peak})"),
                "declare a larger `ram` need; a declared one is also retried with 1.5 times \
                 the RAM",
            )
            .with_detail(detail),
        );
    }
    let no_output = error.is_some_and(|e| e.contains(NO_OUTPUT_ERROR))
        || (error.is_some() && exit_code == Some(0) && !described(job_dir, idx));
    if no_output {
        return Some(finding(
            "run.no_output",
            FindingLevel::Error,
            error.unwrap_or_default().to_string(),
            "write to the folder given by --out ($BLUT_OUT_DIR), or say where the program \
             puts it with `from`",
        ));
    }
    if !failed {
        return None;
    }
    let text = stderr_tail(attempt.as_deref()).unwrap_or_default();
    let tb = traceback(&text);
    let own = tb.as_ref().and_then(|(_, f)| f.clone());
    let found = match stderr_code(&text) {
        Some("run.cuda_oom") => {
            let peak = node
                .and_then(NodeLog::vram_peak_mib)
                .map_or_else(|| "unknown".to_string(), |m| format!("{m:.0} MiB"));
            let size = gpu_size(&text).unwrap_or_else(|| "unknown".to_string());
            finding(
                "run.cuda_oom",
                FindingLevel::Error,
                format!(
                    "ran out of GPU memory: peak {peak}, the GPU has {size}{}",
                    frame_note(own.as_ref())
                ),
                "use a smaller batch, or declare a larger `vram` need",
            )
        }
        Some(code) => finding(
            code,
            FindingLevel::Error,
            format!("ran out of host memory{}", frame_note(own.as_ref())),
            "declare a larger `ram` need",
        ),
        None => {
            let file = own.as_ref().map_or("it", Frame::shown_path).to_string();
            let what = match tb {
                Some((exception, _)) => format!("{exception}{}", frame_note(own.as_ref())),
                None => last_line(&text)
                    .or_else(|| error.map(str::to_string))
                    .unwrap_or_else(|| {
                        exit_code.map_or_else(String::new, |c| format!("exit code {c}"))
                    }),
            };
            finding(
                "run.exception",
                FindingLevel::Error,
                format!("{}: {what}", failed_at(node)),
                &format!("fix {file}"),
            )
        }
    };
    Some(found.with_detail(detail))
}

fn findings_of(log: &JobLog, job_dir: &Path, limits: &Limits) -> Vec<Finding> {
    let mut idxs: BTreeSet<u32> = log.nodes.keys().copied().collect();
    idxs.extend(logged_nodes(job_dir));
    let model = model_node(job_dir);
    let mut out = Vec::new();
    for idx in idxs {
        let node = log.node(idx);
        let failure = failure(job_dir, idx, node);
        let failed = failure.is_some();
        out.extend(failure);

        // The rest is about the node that trains.
        let trains = match model {
            Some(m) => m == idx,
            None => node.is_some_and(|n| !n.reports.is_empty() || !n.gauges.is_empty()),
        };
        let Some(node) = node.filter(|_| trains) else {
            continue;
        };
        out.extend(training_findings(node, idx, model, failed, job_dir, limits));
    }
    out
}

/// `run.no_steps`, `run.gpu_idle`, `run.stalled` and `run.slow` of the node
/// that trains.
fn training_findings(
    node: &NodeLog,
    idx: u32,
    model: Option<u32>,
    failed: bool,
    job_dir: &Path,
    limits: &Limits,
) -> Vec<Finding> {
    let mut out = Vec::new();
    let live = node.end.is_none() && node.begun_at.is_some();
    let progress = node.progress();
    if progress.is_none() && !failed && model == Some(idx) {
        let ended = matches!(node.end, Some(End::Done(_)));
        let long = live
            && node
                .running_ms(limits.now_ms)
                .is_some_and(|ms| ms >= NO_STEPS_AFTER_MS);
        if ended || long {
            out.push(finding(
                "run.no_steps",
                FindingLevel::Note,
                "no step line was seen, so its progress and time left are unknown".to_string(),
                "print a line such as BLUT_METRIC {\"step\": 10, \"total\": 3000, \"loss\": 0.4}",
            ));
        }
    }
    let idle = node.starved
        || (node.gauges.len() >= STARVED_CONSECUTIVE as usize
            && node.util_mean().is_some_and(|m| m < STARVED_UTIL_PCT));
    if idle {
        out.push(finding(
            "run.gpu_idle",
            FindingLevel::Warn,
            format!(
                "GPU use stayed under {STARVED_UTIL_PCT:.0}% (mean {:.0}%)",
                node.util_mean().unwrap_or(0.0)
            ),
            "the data loader is the usual cause: more workers, or the data in memory",
        ));
    }
    let Some(progress) = progress.filter(|_| live) else {
        return out;
    };
    if let (Some(p50), Some(last)) = (progress.step_ms_p50, progress.last_step_at_ms) {
        let quiet = limits.now_ms.saturating_sub(last);
        let limit = ((p50 * STALL_FACTOR) as u64).max(STALL_FLOOR_MS);
        if quiet > limit {
            let log = attempt_dir(job_dir, idx)
                .map_or_else(|| "its stderr.log".to_string(), |a| stderr_path(&a));
            out.push(finding(
                "run.stalled",
                FindingLevel::Warn,
                format!(
                    "no step for {} after step {}, where a step takes {}",
                    duration(quiet),
                    progress.step,
                    step_time(p50)
                ),
                &format!("look at what it printed last: {log}"),
            ));
        }
    }
    if let Some(eta) = progress.eta_ms {
        let ran = node.running_ms(limits.now_ms).unwrap_or(0);
        let past_ceiling = limits
            .ceiling_ms
            .filter(|ceiling| ran + eta > *ceiling)
            .map(|ceiling| format!("its limit of {}", duration(ceiling)));
        let past_budget = limits
            .budget_left_ms
            .filter(|left| eta > *left)
            .map(|left| format!("the {} left in the budget", duration(left)));
        if let Some(what) = past_ceiling.or(past_budget) {
            out.push(finding(
                "run.slow",
                FindingLevel::Warn,
                format!(
                    "at {} it needs {} more, past {what}",
                    step_time(progress.step_ms_p50.unwrap_or(0.0)),
                    duration(eta)
                ),
                "take fewer steps, or allow it more time",
            ));
        }
    }
    out
}

fn stderr_path(attempt: &Path) -> String {
    attempt.join("stderr.log").display().to_string()
}

/// `3.3 ms/step` or `1.2 s/step`.
pub fn step_time(ms: f64) -> String {
    if ms < 1000.0 {
        format!("{ms:.1} ms/step")
    } else {
        format!("{:.1} s/step", ms / 1000.0)
    }
}

/// `6 s`, `4 min`, `2 h 5 min`.
pub fn duration(ms: u64) -> String {
    let s = ms / 1000;
    if s < 60 {
        format!("{s} s")
    } else if s < 3600 {
        format!("{} min", s / 60)
    } else if s % 3600 < 60 {
        format!("{} h", s / 3600)
    } else {
        format!("{} h {} min", s / 3600, (s % 3600) / 60)
    }
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ── watching ───────────────────────────────────────────────────────

/// What one look at an experiment found to print.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WatchFrame {
    /// Lines to print once and keep: finished seeds, findings, verdicts.
    pub once: Vec<String>,
    /// One line per live trial, to redraw.
    pub live: Vec<String>,
    /// Set when watching is over: 0 when every arm has its verdict, 1 when a
    /// trial failed.
    pub exit: Option<i32>,
}

/// What [`Watch::look`] saw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Looked {
    /// There is no such experiment the options show.
    NoExperiment,
    /// The experiment has no such arm.
    NoArm(String),
    /// What to print.
    Frame(WatchFrame),
}

/// Follows the trials of some arms until each arm has a verdict. It only
/// reads; it remembers what it printed, so that each finding and each
/// finished seed is printed once.
#[derive(Debug)]
pub struct Watch {
    exp: String,
    asked: Vec<String>,
    /// The arms, decided at the first look; with the verdict each had then,
    /// when it also had a trial running (a new one is waited for).
    arms: Option<BTreeMap<String, Option<String>>>,
    /// `(job id, code)` of each finding printed, and `trial id` of each seed.
    said: BTreeSet<(String, String)>,
    /// The job of each trial at the last look.
    jobs: HashMap<String, String>,
    /// `TrialStarted.ceiling_ms` by job.
    ceilings: HashMap<String, u64>,
    /// The champion's `loss` curve, by arm watched.
    champion_loss: HashMap<String, Vec<CurvePoint>>,
    failed: bool,
}

impl Watch {
    /// Watch `arms` of `exp`, or every arm with a trial to come when empty.
    pub fn new(exp: impl Into<String>, arms: Vec<String>) -> Self {
        Self {
            exp: exp.into(),
            asked: arms,
            arms: None,
            said: BTreeSet::new(),
            jobs: HashMap::new(),
            ceilings: HashMap::new(),
            champion_loss: HashMap::new(),
            failed: false,
        }
    }

    /// Look once, at `now_ms`.
    pub fn look(&mut self, src: &Sources, opts: &ViewOptions, now_ms: u64) -> Result<Looked> {
        let Some(board) = view::board(src, &self.exp, opts)? else {
            return Ok(Looked::NoExperiment);
        };
        if let Some(missing) = self
            .asked
            .iter()
            .find(|a| !board.arms.iter().any(|row| &row.arm == *a))
        {
            return Ok(Looked::NoArm(missing.clone()));
        }
        let arms = self
            .arms
            .get_or_insert_with(|| watched(&board, &self.asked))
            .clone();
        let mut frame = WatchFrame::default();
        if arms.is_empty() {
            frame
                .once
                .push(format!("nothing is running in {}", self.exp));
            frame.exit = Some(0);
            return Ok(Looked::Frame(frame));
        }
        self.read_ceilings(src, &board)?;
        let budget_left = board
            .budget
            .wall_ms_limit
            .map(|limit| limit.saturating_sub(board.budget.wall_ms_spent));
        let champion = board
            .experiment
            .champion
            .as_ref()
            .and_then(|c| c.arm.clone())
            .and_then(|name| board.arms.iter().find(|a| a.arm == name));
        let mut settled = 0;
        let mut open = false;
        for (name, verdict_before) in &arms {
            let Some(arm) = board.arms.iter().find(|a| &a.arm == name) else {
                continue;
            };
            if !self.champion_loss.contains_key(name) {
                let points = champion_loss(src, &self.exp, name, opts);
                if !points.is_empty() {
                    self.champion_loss.insert(name.clone(), points);
                }
            }
            for trial in &arm.trials {
                let pending =
                    self.trial(src, arm, trial, champion, now_ms, budget_left, &mut frame);
                open |= pending;
            }
            let new_verdict = arm
                .verdict
                .as_ref()
                .filter(|v| verdict_before.as_deref() != Some(v.verdict_id.as_str()));
            if let (Some(verdict), Some(headline)) = (new_verdict, arm.headline.as_ref()) {
                settled += 1;
                if self
                    .said
                    .insert(("verdict".to_string(), verdict.verdict_id.clone()))
                {
                    frame.once.extend(headline_lines(headline));
                }
            }
        }
        if settled == arms.len() {
            frame.exit = Some(i32::from(self.failed));
        } else if self.failed && !open {
            frame.exit = Some(1);
        }
        Ok(Looked::Frame(frame))
    }

    /// Print what is new about `trial`; true while more is to come of it.
    #[allow(clippy::too_many_arguments)]
    fn trial(
        &mut self,
        src: &Sources,
        arm: &ArmRow,
        trial: &TrialRow,
        champion: Option<&ArmRow>,
        now_ms: u64,
        budget_left: Option<u64>,
        frame: &mut WatchFrame,
    ) -> bool {
        let label = format!("{}.s{}", arm.arm, trial.seed);
        // The job the trial left, read once more for what it found at its end.
        if let Some(job) = &trial.job_id
            && let Some(before) = self.jobs.insert(trial.trial_id.clone(), job.clone())
            && &before != job
        {
            self.say_findings(src, &before, &label, &arm.arm, now_ms, budget_left, frame);
        }
        if let Some(job) = &trial.job_id {
            self.say_findings(src, job, &label, &arm.arm, now_ms, budget_left, frame);
        }
        if let Some(score) = trial.headline.as_ref().filter(|h| h.value.is_some()) {
            if self
                .said
                .insert(("seed".to_string(), trial.trial_id.clone()))
            {
                let mut line = format!("{label}  ");
                if let Some(ms) = trial.elapsed_ms {
                    line.push_str(&format!("{}   ", duration(ms)));
                }
                line.push_str(&format!(
                    "{} {}",
                    score.metric,
                    number(score.value.unwrap_or(f64::NAN))
                ));
                let theirs = champion
                    .filter(|c| c.arm != arm.arm)
                    .and_then(|c| c.trials.iter().find(|t| t.seed_index == trial.seed_index))
                    .and_then(|t| Some((t.seed, t.headline.as_ref()?.value?)));
                if let Some((seed, value)) = theirs {
                    line.push_str(&format!("   (champion seed {seed}: {})", number(value)));
                }
                frame.once.push(line);
            }
            return false;
        }
        if let Some(outcome) = &trial.outcome {
            if is_failure(outcome) {
                self.failed = true;
                if self
                    .said
                    .insert(("failed".to_string(), trial.trial_id.clone()))
                    && !self.said_any(trial.job_id.as_deref())
                {
                    frame
                        .once
                        .push(format!("{label}  {}", outcome_word(outcome)));
                }
                return false;
            }
            // Trained, and not scored yet.
            return true;
        }
        if matches!(
            trial.state,
            TrialState::Cancelled | TrialState::Refused | TrialState::Stopped
        ) {
            return false;
        }
        frame.live.push(self.live_line(src, &label, arm, trial));
        true
    }

    /// Whether a finding of `job` was printed.
    fn said_any(&self, job: Option<&str>) -> bool {
        job.is_some_and(|job| self.said.iter().any(|(j, _)| j == job))
    }

    #[allow(clippy::too_many_arguments)]
    fn say_findings(
        &mut self,
        src: &Sources,
        job: &str,
        label: &str,
        arm: &str,
        now_ms: u64,
        budget_left: Option<u64>,
        frame: &mut WatchFrame,
    ) {
        let limits = Limits::at(now_ms)
            .with_ceiling_ms(self.ceilings.get(job).copied())
            .with_budget_left_ms(budget_left);
        for f in findings_with(&src.jobs_dir.join(job), &limits) {
            if !self.said.insert((job.to_string(), f.code.clone())) {
                continue;
            }
            frame.once.push(format!("{label}  {}", f.title));
            if let Some(fix) = &f.fix {
                let line = if RESUBMIT_CODES.contains(&f.code.as_str()) {
                    format!("     {fix}, then: blut exp submit {} {arm}", self.exp)
                } else {
                    format!("     {fix}")
                };
                frame.once.push(line);
            }
        }
    }

    /// `conv.s0  train  1200/3000  loss 0.041 (champion 0.087 here)  3.3 ms/step  6 s left  gpu 71%  704 MiB`.
    fn live_line(&self, src: &Sources, label: &str, arm: &ArmRow, trial: &TrialRow) -> String {
        let mut parts = vec![label.to_string()];
        let job_dir = trial.job_id.as_ref().map(|j| src.jobs_dir.join(j));
        let log = job_dir.as_deref().map(JobLog::read);
        let node = match (&log, &job_dir) {
            (Some(log), Some(dir)) => log.train_node(dir).and_then(|idx| log.node(idx)),
            _ => None,
        };
        let progress = node.and_then(NodeLog::progress);
        let what = match (&trial.role, &progress) {
            (Some(role), _) => role_word(role),
            (None, Some(_)) => "running".to_string(),
            (None, None) => trial.state.as_str().replace('_', " "),
        };
        parts.push(what);
        let Some(progress) = progress else {
            if !trial.held_by.is_empty() {
                parts.push(format!("held: {}", trial.held_by.join(", ")));
            }
            if let Some(place) = trial.queue_position {
                parts.push(format!("#{place} in the queue"));
            }
            return parts.join("  ");
        };
        parts.push(progress.text());
        if let Some(loss) = progress.loss {
            let mut text = format!("loss {}", number(loss));
            // A step within an epoch is not the champion's step.
            let theirs = self
                .champion_loss
                .get(&arm.arm)
                .filter(|_| !progress.epoch_bar)
                .and_then(|points| points.iter().rfind(|p| p.step <= progress.step));
            if let Some(p) = theirs {
                text.push_str(&format!(" (champion {} here)", number(p.value)));
            }
            parts.push(text);
        }
        if let Some(p50) = progress.step_ms_p50 {
            parts.push(step_time(p50));
        }
        if let Some(eta) = progress.eta_ms {
            parts.push(format!("{} left", duration(eta)));
        }
        if let Some(gauge) = node.and_then(|n| n.gauges.last()) {
            if let Some(util) = gauge.util {
                parts.push(format!("gpu {util:.0}%"));
            }
            if let Some(mib) = gauge.run_mem_mib {
                parts.push(format!("{mib:.0} MiB"));
            }
        }
        parts.join("  ")
    }

    /// Read `TrialStarted.ceiling_ms` of the jobs not seen yet.
    fn read_ceilings(&mut self, src: &Sources, board: &ExpBoard) -> Result<()> {
        let unseen = board
            .arms
            .iter()
            .flat_map(|a| a.trials.iter())
            .filter_map(|t| t.job_id.as_ref())
            .any(|job| !self.ceilings.contains_key(job));
        if !unseen {
            return Ok(());
        }
        for record in ExpLedger::at(&src.exp_ledger).read()?.records {
            if let ExpRecord::TrialStarted(started) = record
                && started.experiment == self.exp
            {
                self.ceilings.insert(started.job_id, started.ceiling_ms);
            }
        }
        Ok(())
    }
}

/// The arms to watch, with the verdict each had when it also had a trial
/// running.
fn watched(board: &ExpBoard, asked: &[String]) -> BTreeMap<String, Option<String>> {
    board
        .arms
        .iter()
        .filter(|arm| {
            if asked.is_empty() {
                active(arm)
            } else {
                asked.contains(&arm.arm)
            }
        })
        .map(|arm| {
            let running = arm
                .trials
                .iter()
                .any(|t| t.outcome.is_none() && t.headline.is_none());
            let before = arm
                .verdict
                .as_ref()
                .filter(|_| running)
                .map(|v| v.verdict_id.clone());
            (arm.arm.clone(), before)
        })
        .collect()
}

/// An arm with a trial or a verdict to come.
fn active(arm: &ArmRow) -> bool {
    match arm.state {
        ArmStatus::Running | ArmStatus::Queued | ArmStatus::Scoring => true,
        ArmStatus::AwaitingApproval => true,
        ArmStatus::Scored => arm.verdict.is_none(),
        _ => false,
    }
}

/// The champion arm's `loss` curve beside `arm`'s.
fn champion_loss(src: &Sources, exp: &str, arm: &str, opts: &ViewOptions) -> Vec<CurvePoint> {
    let Ok(Some(curves)) = view::curves(src, exp, arm, Some("loss"), opts) else {
        return Vec::new();
    };
    curves
        .series
        .into_iter()
        .find(|s| s.side == CurveSide::Champion && !s.live)
        .map(|s| s.points)
        .unwrap_or_default()
}

/// The headline, each later line indented under its word, then the commands.
fn headline_lines(h: &blut_types::experiment::Headline) -> Vec<String> {
    let mut lines = h.line.lines();
    let mut out: Vec<String> = lines.next().map(str::to_string).into_iter().collect();
    out.extend(lines.map(|l| format!("     {l}")));
    out.extend(h.next.iter().map(|n| format!("     next: {n}")));
    out
}

/// Outcomes that mean the trial failed.
fn is_failure(outcome: &TrialOutcome) -> bool {
    matches!(
        outcome,
        TrialOutcome::Failed
            | TrialOutcome::Diverged
            | TrialOutcome::Oom
            | TrialOutcome::Lost
            | TrialOutcome::TimedOut
    )
}

fn outcome_word(outcome: &TrialOutcome) -> String {
    serde_json::to_value(outcome)
        .ok()
        .and_then(|v| v.as_str().map(|s| s.replace('_', " ")))
        .unwrap_or_else(|| "failed".to_string())
}

fn role_word(role: &blut_types::experiment::TrialRole) -> String {
    serde_json::to_value(role)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// A score or a loss: four significant digits.
fn number(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    let digits = if v == 0.0 {
        0
    } else {
        (3 - v.abs().log10().floor() as i32).clamp(0, 8)
    };
    let text = format!("{v:.*}", digits as usize);
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(at: u64, step: i64) -> Report {
        Report {
            at_ms: Some(at),
            step,
            total: None,
            bar: false,
        }
    }

    #[test]
    fn the_median_leaves_out_warmup_and_restarts() {
        // Two slow warm-up reports, then 10 ms a step, one restart.
        let reports = [
            report(0, 0),
            report(5_000, 10),
            report(5_100, 20),
            report(5_200, 30),
            report(5_300, 0),
            report(5_400, 10),
        ];
        assert_eq!(step_ms_p50(&reports), Some(10.0));
        assert_eq!(step_ms_p50(&reports[..2]), None);
    }

    #[test]
    fn a_traceback_names_its_last_own_frame() {
        let text = "Traceback (most recent call last):\n  File \"/x/code/ab/tree/train_v2.py\", \
                    line 54, in main\n    loss = f(x)\n  File \"/v/lib/python3.12/site-packages/torch/nn.py\", \
                    line 9, in forward\n    return g()\nRuntimeError: Expected 4D input\n";
        let (exception, own) = traceback(text).unwrap();
        assert_eq!(exception, "RuntimeError: Expected 4D input");
        assert_eq!(own.unwrap().text(), "train_v2.py, line 54, in main");
    }

    #[test]
    fn durations_and_numbers_read_plainly() {
        assert_eq!(duration(6_400), "6 s");
        assert_eq!(duration(240_000), "4 min");
        assert_eq!(duration(7_500_000), "2 h 5 min");
        assert_eq!(number(0.98712), "0.9871");
        assert_eq!(number(0.041), "0.041");
        assert_eq!(number(1200.0), "1200");
        assert_eq!(
            gpu_size("has a total capacity of 7.66 GiB of which"),
            Some("7.66 GiB".into())
        );
    }
}
