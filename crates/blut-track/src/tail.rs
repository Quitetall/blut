// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! One poll: route each run, open it in each sink, record the link, send
//! what is new, close it when it ended.
//!
//! Per (root run, sink), each poll:
//!
//! 1. routes the run: `RunStarted.track.mirror` when it names sinks, else
//!    every `[[track.route]]` that matches;
//! 2. opens the tracker run idempotently: the state's id, else the
//!    `tracker_linked` record, else a search by tag, else a new run. The
//!    first time a process touches an entry it reads the run's floor (latest
//!    step per key, params set, `blut.seq`) and skips what is at or below it;
//! 3. records the link with `blut exp link … --json`;
//! 4. sends params (once per key), identity tags and metric points, in
//!    batches within the sink's limits, each metric batch carrying the
//!    `blut.seq` tag of the last whole point in it;
//! 5. advances the cursor only after the sink accepted the batch;
//! 6. once the latest attempt has ended and the files are read to the end,
//!    sets the final status. A later attempt (`<job>~a2`) sets it running
//!    again and continues the same tracker run.
//!
//! Every call to a sink goes through [`deliver`](crate::sinks::deliver).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blut_types::track::TrackLine;
use serde_json::Value;

use crate::config::TrackConfig;
use crate::sinks::mlflow::{SEQ_TAG, sanitize_key};
use crate::sinks::{
    Batch, Custody, DeliverError, Floor, Limits, MetricOut, OpenRequest, RunStatus, Sink, deliver,
};
use crate::source::{self, Paths, Run, TrackItem, canonical_tenant};
use crate::state::{Entry, PollLock, State, key, now_unix};

/// The longest param value sent, in characters.
pub const PARAM_VALUE_MAX: usize = 6000;

/// What one poll is asked to do.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct PollOptions {
    /// Only this root run (and mirror it even if it is older than the state).
    pub only_run: Option<String>,
    /// Mirror runs older than the state too.
    pub backfill: bool,
}

impl PollOptions {
    /// Every run started since the state was made.
    pub fn new() -> Self {
        Self::default()
    }

    /// Only `root`.
    pub fn only(mut self, root: impl Into<String>) -> Self {
        self.only_run = Some(root.into());
        self
    }

    /// Older runs too.
    pub fn backfill(mut self, backfill: bool) -> Self {
        self.backfill = backfill;
        self
    }
}

/// What one poll did.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PollReport {
    /// Runs considered.
    pub runs: usize,
    /// (run, sink) pairs worked on.
    pub entries: usize,
    /// Metric points delivered.
    pub points: u64,
    /// Requests the sinks accepted.
    pub requests: u64,
    /// Pairs custody refused.
    pub refused: usize,
    /// Tracker runs closed.
    pub closed: usize,
    /// What failed, one line each.
    pub errors: Vec<String>,
}

/// A hook run after a sink accepted a batch and before the cursor moves.
/// An error aborts the poll there, as a crash would. For tests.
pub type AfterSend = Box<dyn FnMut(&str) -> Result<(), String>>;

/// What the tracker run holds, as this process knows it.
#[derive(Clone, Debug, Default)]
struct Known {
    steps: BTreeMap<String, i64>,
    seq: Option<u64>,
}

/// The poller: config, paths, sinks and what this process has learnt.
pub struct Poller {
    config: TrackConfig,
    paths: Paths,
    state_dir: PathBuf,
    sinks: BTreeMap<String, Box<dyn Sink>>,
    known: HashMap<String, Known>,
    after_send: Option<AfterSend>,
}

/// Where a batch leaves a file's cursor.
#[derive(Clone, Copy, Debug, Default)]
struct Mark {
    end: u64,
    seq: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum File {
    Params,
    Metrics,
}

impl Poller {
    /// A poller over `paths`, keeping its state in `state_dir`.
    pub fn new(config: TrackConfig, paths: Paths, state_dir: PathBuf) -> Result<Self, String> {
        let mut sinks: BTreeMap<String, Box<dyn Sink>> = BTreeMap::new();
        for spec in &config.track.sink {
            sinks.insert(
                spec.name().to_string(),
                crate::sinks::from_spec(spec, &state_dir)?,
            );
        }
        Ok(Self {
            config,
            paths,
            state_dir,
            sinks,
            known: HashMap::new(),
            after_send: None,
        })
    }

    /// Run `hook` after each accepted batch, before the cursor moves.
    pub fn after_send(mut self, hook: AfterSend) -> Self {
        self.after_send = Some(hook);
        self
    }

    /// The state directory.
    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    /// The sinks `run` goes to: its `[track] mirror` when that names any,
    /// else the sinks of every matching route, in config order.
    pub fn route(&self, run: &Run) -> Vec<String> {
        if !run.track.mirror.is_empty() {
            let mut out = Vec::new();
            for name in &run.track.mirror {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            return out;
        }
        let mut out: Vec<String> = Vec::new();
        for route in &self.config.track.route {
            if route.matches(&run.tenant, run.experiment.as_deref(), &run.recipe) {
                for sink in &route.sinks {
                    if !out.contains(sink) {
                        out.push(sink.clone());
                    }
                }
            }
        }
        out
    }

    /// One poll.
    pub fn poll_once(&mut self, options: &PollOptions) -> Result<PollReport, String> {
        let _lock = PollLock::acquire_within(&self.state_dir, Duration::from_secs(5))
            .map_err(|e| format!("lock {}: {e}", self.state_dir.display()))?
            .ok_or("another blut-track is polling this state")?;
        let mut state = match State::load(&self.state_dir)? {
            Some(state) => state,
            None => {
                let state = State::new(now_unix());
                state.save(&self.state_dir)?;
                state
            }
        };
        let ledger = source::read_run_ledger(&self.paths.run_ledger)?;
        let links = source::read_links(&self.paths.exp_ledger)?;
        let mut report = PollReport::default();
        for run in ledger.runs.values() {
            match &options.only_run {
                Some(only) if *only != run.root_run_uid => continue,
                Some(_) => {}
                None if !options.backfill && run.started_unix() < state.since_unix => continue,
                None => {}
            }
            report.runs += 1;
            for sink in self.route(run) {
                if !self.sinks.contains_key(&sink) {
                    report.errors.push(format!(
                        "{}: [track] mirror names unknown sink {sink:?}",
                        run.root_run_uid
                    ));
                    continue;
                }
                report.entries += 1;
                let k = key(&run.root_run_uid, &sink);
                match self.mirror(run, &sink, &links, &mut state, &mut report) {
                    Ok(()) => {
                        if let Some(entry) = state.entries.get_mut(&k) {
                            entry.last_error = None;
                        }
                    }
                    Err(Abort::Crash(e)) => return Err(e),
                    Err(Abort::Error(e)) => {
                        self.known.remove(&k);
                        state.entry(&run.root_run_uid, &sink).last_error = Some(e.clone());
                        report
                            .errors
                            .push(format!("{} -> {sink}: {e}", run.root_run_uid));
                    }
                }
                state.save(&self.state_dir)?;
            }
        }
        state.last_poll_unix = now_unix();
        state.save(&self.state_dir)?;
        Ok(report)
    }

    fn mirror(
        &mut self,
        run: &Run,
        sink_name: &str,
        links: &[blut_types::experiment::TrackerLinked],
        state: &mut State,
        report: &mut PollReport,
    ) -> Result<(), Abort> {
        let root = run.root_run_uid.as_str();
        let k = key(root, sink_name);
        let latest = run.latest().clone();
        {
            let entry = state.entry(root, sink_name);
            if entry.refused.is_some() {
                report.refused += 1;
                return Ok(());
            }
            if entry.closed_for.as_deref() == Some(latest.run_uid.as_str()) {
                return Ok(());
            }
        }
        if !plain_uid(root) {
            return Err(Abort::Error("the run uid is not a plain name".into()));
        }
        // The tenant, and the custody the engine recorded at launch: a run
        // that read restricted data stays on the box whatever its tenant.
        let custody = if run.job_id.is_empty()
            || run.job_id.starts_with('.')
            || run.job_id.contains(['/', '\\', '\0'])
        {
            // A job id that names no job directory: its custody is unknown.
            Custody::of_tenant(&run.tenant).restricted()
        } else {
            Custody::of_tenant(&run.tenant).with_job_marker(&self.paths.jobs_dir.join(&run.job_id))
        };
        let tenant = canonical_tenant(&run.tenant);
        let sink = self
            .sinks
            .get_mut(sink_name)
            .expect("checked by the caller");

        // 2. Open, or read the floor once per process.
        if state.entry(root, sink_name).external_id.is_none() {
            let known_id =
                source::linked_id(links, &tenant, root, sink_name).map(|l| l.external_id.clone());
            let request = OpenRequest {
                root_run_uid: root.to_string(),
                project: run.track.project.clone(),
                run_name: root.to_string(),
                tags: run_tags(run, &tenant),
                start_ms: run.started_unix().saturating_mul(1000),
                known_id,
            };
            match deliver(sink.as_mut(), &custody, |s, c| s.open(c, &request)) {
                Err(DeliverError::Refused) => {
                    state.entry(root, sink_name).refused = Some(DeliverError::Refused.to_string());
                    report.refused += 1;
                    return Ok(());
                }
                Err(DeliverError::Sink(e)) => return Err(Abort::Error(e)),
                Ok(opened) => {
                    let entry = state.entry(root, sink_name);
                    entry.external_id = Some(opened.external_id.clone());
                    entry.container_id = Some(opened.container_id.clone());
                    entry.url = opened.url.clone();
                    learn(&mut self.known, &k, entry, opened.floor);
                }
            }
            state.save(&self.state_dir).map_err(Abort::Error)?;
        } else if !self.known.contains_key(&k) {
            let id = state
                .entry(root, sink_name)
                .external_id
                .clone()
                .unwrap_or_default();
            match deliver(sink.as_mut(), &custody, |s, c| s.floor(c, &id)) {
                Err(DeliverError::Refused) => {
                    state.entry(root, sink_name).refused = Some(DeliverError::Refused.to_string());
                    report.refused += 1;
                    return Ok(());
                }
                Err(DeliverError::Sink(e)) => return Err(Abort::Error(e)),
                Ok(floor) => learn(&mut self.known, &k, state.entry(root, sink_name), floor),
            }
        }
        let external_id = state
            .entry(root, sink_name)
            .external_id
            .clone()
            .unwrap_or_default();

        // 3. Record the link.
        if !state.entry(root, sink_name).linked {
            let entry = state.entry(root, sink_name).clone();
            record_link(
                &self.config.track.blut,
                run,
                &latest.run_uid,
                sink.kind(),
                &tenant,
                &entry,
            )
            .map_err(Abort::Error)?;
            state.entry(root, sink_name).linked = true;
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }

        // A later attempt continues a closed run.
        if state.entry(root, sink_name).closed_for.is_some() {
            deliver(sink.as_mut(), &custody, |s, c| {
                s.set_status(c, &external_id, RunStatus::Running, None)
            })
            .map_err(|e| Abort::Error(e.to_string()))?;
            report.requests += 1;
            state.entry(root, sink_name).closed_for = None;
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }
        if state.entry(root, sink_name).attempt_tagged.as_deref() != Some(latest.run_uid.as_str()) {
            let batch = Batch {
                tags: vec![
                    ("blut.attempt_run_uid".into(), latest.run_uid.clone()),
                    ("blut.attempt".into(), latest.attempt.to_string()),
                ],
                ..Batch::default()
            };
            deliver(sink.as_mut(), &custody, |s, c| {
                s.send(c, &external_id, &batch)
            })
            .map_err(|e| Abort::Error(e.to_string()))?;
            report.requests += 1;
            state.entry(root, sink_name).attempt_tagged = Some(latest.run_uid.clone());
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }

        // 4–5. Params, then metrics.
        let track_dir = self.paths.track_dir(&run.job_id);
        let max = self.config.track.max_lines_per_poll;
        let mut exhausted = true;
        for file in [File::Params, File::Metrics] {
            let path = track_dir.join(match file {
                File::Params => "params.jsonl",
                File::Metrics => "metrics.jsonl",
            });
            let done = self.pump(
                &path,
                file,
                root,
                sink_name,
                &custody,
                &external_id,
                max,
                state,
                report,
            )?;
            exhausted &= done;
        }

        // 6. Close.
        if let Some((outcome, ended_unix)) = &latest.ended
            && exhausted
        {
            let sink = self.sinks.get_mut(sink_name).expect("checked");
            let status = RunStatus::of_outcome(outcome);
            deliver(sink.as_mut(), &custody, |s, c| {
                s.set_status(
                    c,
                    &external_id,
                    status,
                    Some(ended_unix.saturating_mul(1000)),
                )
            })
            .map_err(|e| Abort::Error(e.to_string()))?;
            report.requests += 1;
            report.closed += 1;
            state.entry(root, sink_name).closed_for = Some(latest.run_uid.clone());
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }
        Ok(())
    }

    /// Send what is new in one track file. `Ok(true)` once it is read to the
    /// end.
    #[allow(clippy::too_many_arguments)]
    fn pump(
        &mut self,
        path: &Path,
        file: File,
        root: &str,
        sink_name: &str,
        custody: &Custody,
        external_id: &str,
        max: usize,
        state: &mut State,
        report: &mut PollReport,
    ) -> Result<bool, Abort> {
        let k = key(root, sink_name);
        let offset = match file {
            File::Params => state.entry(root, sink_name).params_offset,
            File::Metrics => state.entry(root, sink_name).metrics_offset,
        };
        let items = source::read_track(path, offset, max).map_err(Abort::Error)?;
        let exhausted = items.len() < max;
        if items.is_empty() {
            return Ok(exhausted);
        }
        let limits = self.sinks[sink_name].limits();
        // Metric batches carry the `blut.seq` tag: keep room for it.
        let reserve = usize::from(file == File::Metrics);
        let mut batch = Batch::default();
        let mut points_in_batch = 0u64;
        let mut done = Mark {
            end: offset,
            seq: None,
        };
        for TrackItem { line, end } in items {
            let units = {
                let entry = state.entry(root, sink_name);
                let known = self.known.entry(k.clone()).or_default();
                units_of(line, entry, known, &batch)
            };
            let (units, seq) = units;
            for unit in units {
                if !fits(&batch, &unit, limits, reserve) {
                    self.flush(
                        &mut batch,
                        done,
                        &mut points_in_batch,
                        file,
                        root,
                        sink_name,
                        custody,
                        external_id,
                        state,
                        report,
                    )?;
                }
                match unit {
                    Unit::Metric(m) => batch.metrics.push(m),
                    Unit::Param(k, v) => batch.params.push((k, v)),
                    Unit::Tag(k, v) => batch.tags.push((k, v)),
                }
            }
            if seq.is_some() {
                points_in_batch += 1;
            }
            done = Mark {
                end,
                seq: seq.or(done.seq),
            };
        }
        self.flush(
            &mut batch,
            done,
            &mut points_in_batch,
            file,
            root,
            sink_name,
            custody,
            external_id,
            state,
            report,
        )?;
        Ok(exhausted)
    }

    /// Send `batch` and move the cursor to `mark`.
    #[allow(clippy::too_many_arguments)]
    fn flush(
        &mut self,
        batch: &mut Batch,
        mark: Mark,
        points: &mut u64,
        file: File,
        root: &str,
        sink_name: &str,
        custody: &Custody,
        external_id: &str,
        state: &mut State,
        report: &mut PollReport,
    ) -> Result<(), Abort> {
        let k = key(root, sink_name);
        if file == File::Metrics
            && let Some(seq) = mark.seq
            && !batch.metrics.is_empty()
        {
            batch.tags.push((SEQ_TAG.into(), seq.to_string()));
        }
        if !batch.is_empty() {
            let sink = self.sinks.get_mut(sink_name).expect("checked");
            deliver(sink.as_mut(), custody, |s, c| s.send(c, external_id, batch))
                .map_err(|e| Abort::Error(e.to_string()))?;
            report.requests += 1;
            if let Some(hook) = self.after_send.as_mut() {
                hook(&k).map_err(Abort::Crash)?;
            }
        }
        let entry = state.entry(root, sink_name);
        match file {
            File::Params => {
                if mark.end > entry.params_offset {
                    entry.params_offset = mark.end;
                }
                entry
                    .params_sent
                    .extend(batch.params.iter().map(|(k, _)| k.clone()));
            }
            File::Metrics => {
                if mark.end > entry.metrics_offset {
                    entry.metrics_offset = mark.end;
                }
                if let Some(seq) = mark.seq {
                    entry.last_seq = Some(entry.last_seq.map_or(seq, |s| s.max(seq)));
                    let known = self.known.entry(k).or_default();
                    known.seq = Some(known.seq.map_or(seq, |s| s.max(seq)));
                }
                entry.points_sent += *points;
                report.points += *points;
            }
        }
        state.save(&self.state_dir).map_err(Abort::Error)?;
        *batch = Batch::default();
        *points = 0;
        Ok(())
    }
}

/// Why a run's poll stopped.
enum Abort {
    /// It failed; the next poll retries.
    Error(String),
    /// The test hook stopped the whole poll, as a crash would.
    Crash(String),
}

/// One thing to send.
enum Unit {
    Metric(MetricOut),
    Param(String, String),
    Tag(String, String),
}

fn fits(batch: &Batch, unit: &Unit, limits: Limits, reserve: usize) -> bool {
    let total = batch.metrics.len() + batch.params.len() + batch.tags.len();
    if total + 1 + reserve > limits.total {
        return false;
    }
    match unit {
        Unit::Metric(_) => batch.metrics.len() < limits.metrics,
        Unit::Param(..) => batch.params.len() < limits.params,
        Unit::Tag(..) => batch.tags.len() + 1 + reserve <= limits.tags,
    }
}

/// Take what the tracker holds into the entry and this process's memory.
fn learn(known: &mut HashMap<String, Known>, k: &str, entry: &mut Entry, floor: Floor) {
    entry.params_sent.extend(floor.params);
    known.insert(
        k.to_string(),
        Known {
            steps: floor.steps,
            seq: floor.seq,
        },
    );
}

/// The units of one track line, and its `seq` when it is a metric point.
fn units_of(
    line: Option<TrackLine>,
    entry: &mut Entry,
    known: &mut Known,
    batch: &Batch,
) -> (Vec<Unit>, Option<u64>) {
    let mut out = Vec::new();
    match line {
        Some(TrackLine::Metric(p)) => {
            if known.seq.is_some_and(|floor| p.seq <= floor) {
                return (out, None);
            }
            let step = match p.step {
                Some(step) => {
                    entry.last_step = Some(step);
                    step
                }
                None => entry.last_step.unwrap_or(0),
            };
            for (name, value) in &p.values {
                let Some(value) = value.finite() else {
                    entry.values_skipped += 1;
                    continue;
                };
                let k = sanitize_key(&format!("{}/{name}", p.stage));
                if known.steps.get(&k).is_some_and(|floor| step <= *floor) {
                    entry.values_skipped += 1;
                    continue;
                }
                known.steps.insert(k.clone(), step);
                out.push(Unit::Metric(MetricOut {
                    key: k,
                    value,
                    timestamp_ms: i64::try_from(p.at_ms).unwrap_or(i64::MAX),
                    step,
                    seq: Some(p.seq),
                    epoch: p.epoch,
                }));
            }
            (out, Some(p.seq))
        }
        Some(TrackLine::Summary(s)) => {
            let step = entry.last_step.unwrap_or(0);
            for (name, value) in &s.values {
                let Some(value) = value.finite() else {
                    continue;
                };
                let k = sanitize_key(&format!("summary/{name}"));
                if known.steps.get(&k).is_some_and(|floor| step <= *floor) {
                    continue;
                }
                known.steps.insert(k.clone(), step);
                out.push(Unit::Metric(MetricOut {
                    key: k,
                    value,
                    timestamp_ms: i64::try_from(s.at_ms).unwrap_or(i64::MAX),
                    step,
                    seq: None,
                    epoch: None,
                }));
            }
            (out, None)
        }
        Some(TrackLine::Params(p)) => {
            for (name, value) in &p.params {
                let k = sanitize_key(name);
                if entry.params_sent.contains(&k) || batch.params.iter().any(|(b, _)| *b == k) {
                    continue;
                }
                if out
                    .iter()
                    .any(|u| matches!(u, Unit::Param(b, _) if *b == k))
                {
                    continue;
                }
                out.push(Unit::Param(k, param_text(value)));
            }
            (out, None)
        }
        Some(TrackLine::Identity(i)) => {
            let value = serde_json::to_value(&i.identity).unwrap_or(Value::Null);
            if let Value::Object(fields) = value {
                for (name, v) in fields {
                    let text = match v {
                        Value::String(s) => s,
                        Value::Array(items) => items
                            .iter()
                            .map(|x| x.as_str().map_or_else(|| x.to_string(), str::to_string))
                            .collect::<Vec<_>>()
                            .join(","),
                        other => other.to_string(),
                    };
                    out.push(Unit::Tag(
                        sanitize_key(&format!("blut.identity.{name}")),
                        truncate(&text, PARAM_VALUE_MAX),
                    ));
                }
            }
            (out, None)
        }
        Some(TrackLine::Gap(g)) => {
            out.push(Unit::Tag(
                "blut.track.gap_dropped".into(),
                g.dropped.to_string(),
            ));
            (out, None)
        }
        _ => (out, None),
    }
}

fn param_text(value: &Value) -> String {
    let text = match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    truncate(&text, PARAM_VALUE_MAX)
}

fn truncate(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// The tags a new tracker run is made with.
fn run_tags(run: &Run, tenant: &str) -> Vec<(String, String)> {
    let mut tags = vec![
        (
            crate::sinks::mlflow::RUN_UID_TAG.to_string(),
            run.root_run_uid.clone(),
        ),
        ("blut.tenant".into(), tenant.to_string()),
        ("blut.recipe".into(), run.recipe.clone()),
    ];
    let optional = [
        ("blut.intent", run.intent.clone()),
        ("blut.experiment", run.experiment.clone()),
        ("blut.arm", run.arm.clone()),
        ("blut.trial", run.trial.clone()),
        ("blut.seed", run.seed.map(|s| s.to_string())),
        ("blut.group", run.track.group.clone()),
    ];
    for (k, v) in optional {
        if let Some(v) = v {
            tags.push((k.to_string(), v));
        }
    }
    let mut seen = BTreeSet::new();
    for tag in &run.track.tags {
        let k = sanitize_key(&format!("blut.tag.{tag}"));
        if seen.insert(k.clone()) && tags.len() < 90 {
            tags.push((k, "true".into()));
        }
    }
    tags
}

/// Run `blut exp link … --json` for `entry`.
fn record_link(
    blut: &str,
    run: &Run,
    run_uid: &str,
    kind: &str,
    tenant: &str,
    entry: &Entry,
) -> Result<(), String> {
    let mut cmd = std::process::Command::new(blut);
    cmd.args(["exp", "link", "--run-uid", run_uid])
        .args(["--root-run-uid", &run.root_run_uid])
        .args(["--sink", &entry.sink])
        .args(["--sink-kind", kind])
        .args(["--external-id", entry.external_id.as_deref().unwrap_or("")])
        .args(["--tenant", tenant])
        .arg("--json")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
    if let Some(url) = &entry.url {
        cmd.args(["--url", url]);
    }
    if let Some(exp) = &run.experiment {
        cmd.args(["--experiment", exp]);
    }
    // ETXTBSY: a program just written (an update in progress) is briefly
    // busy; try a few times before calling it a failure.
    let mut tries = 0;
    let mut child = loop {
        match cmd.spawn() {
            Ok(child) => break child,
            Err(e) if e.raw_os_error() == Some(26) && tries < 10 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("run `{blut} exp link`: {e}")),
        }
    };
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("`{blut} exp link` timed out"));
            }
            Err(e) => return Err(format!("wait for `{blut} exp link`: {e}")),
        }
    };
    if status.success() {
        return Ok(());
    }
    let mut err = String::new();
    if let Some(mut stderr) = child.stderr.take() {
        use std::io::Read as _;
        let _ = stderr.by_ref().take(4096).read_to_string(&mut err);
    }
    let first = err.lines().next().unwrap_or("").trim();
    Err(format!("`{blut} exp link` failed ({status}): {first}"))
}

/// A run uid the sidecar searches for and passes on: letters, digits and
/// `- _ . ~`.
fn plain_uid(uid: &str) -> bool {
    !uid.is_empty()
        && uid.len() <= 256
        && uid
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinks::mlflow::LIMITS;

    fn metric(n: usize) -> Unit {
        Unit::Metric(MetricOut {
            key: format!("k{n}"),
            value: 1.0,
            timestamp_ms: 0,
            step: 0,
            seq: None,
            epoch: None,
        })
    }

    #[test]
    fn batches_stay_within_the_limits_and_keep_room_for_the_seq_tag() {
        let mut batch = Batch::default();
        let mut n = 0;
        while fits(&batch, &metric(n), LIMITS, 1) {
            if let Unit::Metric(m) = metric(n) {
                batch.metrics.push(m);
            }
            n += 1;
        }
        assert_eq!(batch.metrics.len(), 999, "one slot left for blut.seq");
        let mut batch = Batch::default();
        while fits(&batch, &Unit::Param("p".into(), "v".into()), LIMITS, 0) {
            batch.params.push(("p".into(), "v".into()));
        }
        assert_eq!(batch.params.len(), 100);
    }
}
