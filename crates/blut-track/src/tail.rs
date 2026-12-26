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
//! Every call to a sink goes through the custody chokepoint in
//! [`sinks`](crate::sinks): an off-box sink is reached only for a run whose
//! job `of_record` admits at that call, after what it sends was read, and
//! gets only what the export boundary lets a tracker hold. A run held at any
//! call is refused for the rest of this poll, its cursor where the last
//! accepted batch left it, and judged again the next; while the sweep's
//! validation is stale, the poller runs `blut export sweep --quick` at most
//! once per poll interval (O14).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blut_types::track::TrackLine;
use serde_json::Value;

use crate::config::TrackConfig;
use crate::sinks::custody::Sweeper;
use crate::sinks::mlflow::{SEQ_TAG, sanitize_key};
use crate::sinks::{
    ATTEMPT_TAG, Boundary, Custody, DeliverError, Floor, GAP_TAG, Limits, MetricOut, OpenRequest,
    PARAM_VALUE_MAX, ParamOut, ParamValue, Pending, RECIPE_TAG, RunStatus, Sink, TENANT_TAG, Words,
    deliver, deliver_floor, deliver_open, deliver_status,
};
use crate::source::{self, Paths, Run, TrackItem, canonical_tenant};
use crate::state::{Entry, PollLock, State, key, now_unix};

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
    /// The recipes the routes name: the vocabulary of `blut.recipe`.
    recipes: Words,
    /// `blut export sweep --quick` from a held run, once per poll interval.
    sweeper: Sweeper,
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
        let recipes = Words::new(
            config
                .track
                .route
                .iter()
                .filter_map(|route| route.recipe.clone()),
        );
        let sweeper = Sweeper::new(
            &config.track.blut,
            Duration::from_secs(config.track.poll_secs.max(1)),
        );
        Ok(Self {
            config,
            paths,
            state_dir,
            sinks,
            known: HashMap::new(),
            after_send: None,
            recipes,
            sweeper,
        })
    }

    /// Whether the configured `blut` runs `export sweep` (R2.11): what to
    /// tell the owner when it does not.
    pub fn check_sweeper(&self) -> Result<(), String> {
        self.sweeper.check()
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
                    Err(Abort::Refused) => {
                        // What was read and not sent is read again, against
                        // the sink's floor, once the run is admitted.
                        self.known.remove(&k);
                        let entry = state.entry(&run.root_run_uid, &sink);
                        entry.refused = Some(DeliverError::Refused.to_string());
                        entry.last_error = None;
                        report.refused += 1;
                    }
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

    /// The custody of `run`, judged at each off-box call. A run held from
    /// an off-box sink while the sweep's validation is stale runs the sweep,
    /// when it is due.
    fn custody_of(&mut self, run: &Run, off_box: bool) -> Custody {
        if run.job_id.is_empty()
            || run.job_id.starts_with('.')
            || run.job_id.contains(['/', '\\', '\0'])
        {
            // A job id that names no job directory: its custody is unknown.
            return Custody::held();
        }
        let custody = Custody::of_run(
            &run.root_run_uid,
            &run.tenant,
            &self.paths.jobs_dir.join(&run.job_id),
            &self.paths.data_dir,
            self.recipes.clone(),
        )
        .judging_names_with(&self.config.track.blut);
        if off_box
            && !custody.allows_off_box()
            && (custody.awaits_sweep()
                || !crate::sinks::custody::validation_fresh(&self.paths.data_dir))
        {
            self.sweeper.run(Instant::now());
        }
        custody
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
        if state.entry(root, sink_name).closed_for.as_deref() == Some(latest.run_uid.as_str()) {
            return Ok(());
        }
        if !plain_uid(root) {
            return Err(Abort::Error("the run uid is not a plain name".into()));
        }
        // The job's custody, by its v2 record (§9). An off-box sink is
        // refused this poll unless the job is admitted, here and again at
        // each call; the next poll judges it again.
        let off_box = self.sinks[sink_name].boundary() == Boundary::OffBox;
        let custody = self.custody_of(run, off_box);
        if off_box && !custody.allows_off_box() {
            return Err(Abort::Refused);
        }
        state.entry(root, sink_name).refused = None;
        // An entry written on the other side of the boundary is started
        // again: the bridge's records for this side are another set, and a
        // run mirrored locally had no off-box filter.
        let entry = state.entry(root, sink_name);
        if entry.off_box != Some(off_box) {
            if entry.off_box.is_some() || entry.external_id.is_some() {
                *entry = crate::state::Entry {
                    root_run_uid: root.to_string(),
                    sink: sink_name.to_string(),
                    ..crate::state::Entry::default()
                };
                self.known.remove(&k);
            }
            entry.off_box = Some(off_box);
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }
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
            let opened = deliver_open(sink.as_mut(), &custody, &request)?;
            let entry = state.entry(root, sink_name);
            entry.external_id = Some(opened.external_id.clone());
            entry.container_id = Some(opened.container_id.clone());
            entry.url = opened.url.clone();
            learn(&mut self.known, &k, entry, opened.floor);
            state.save(&self.state_dir).map_err(Abort::Error)?;
        } else if !self.known.contains_key(&k) {
            let id = state
                .entry(root, sink_name)
                .external_id
                .clone()
                .unwrap_or_default();
            let floor = deliver_floor(sink.as_mut(), &custody, &id)?;
            learn(&mut self.known, &k, state.entry(root, sink_name), floor);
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
            deliver_status(
                sink.as_mut(),
                &custody,
                &external_id,
                RunStatus::Running,
                None,
            )?;
            report.requests += 1;
            state.entry(root, sink_name).closed_for = None;
            state.save(&self.state_dir).map_err(Abort::Error)?;
        }
        if state.entry(root, sink_name).attempt_tagged.as_deref() != Some(latest.run_uid.as_str()) {
            let batch = Pending {
                tags: vec![
                    ("blut.attempt_run_uid".into(), latest.run_uid.clone()),
                    (ATTEMPT_TAG.into(), latest.attempt.to_string()),
                ],
                ..Pending::default()
            };
            deliver(sink.as_mut(), &custody, &external_id, &batch)?;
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
            deliver_status(
                sink.as_mut(),
                &custody,
                &external_id,
                status,
                Some(ended_unix.saturating_mul(1000)),
            )?;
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
        // An off-box sink is sent keys as they are, so a key that is no
        // `Name` is dropped rather than made into one.
        let off_box = self.sinks[sink_name].boundary() == Boundary::OffBox;
        // Metric batches carry the `blut.seq` tag: keep room for it.
        let reserve = usize::from(file == File::Metrics);
        let mut batch = Pending::default();
        let mut points_in_batch = 0u64;
        let mut done = Mark {
            end: offset,
            seq: None,
        };
        for TrackItem { line, end } in items {
            let units = {
                let entry = state.entry(root, sink_name);
                let known = self.known.entry(k.clone()).or_default();
                units_of(line, entry, known, &batch, off_box)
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
                    Unit::Param(p) => batch.params.push(p),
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

    /// Send `batch` and move the cursor to `mark`. A refused batch leaves
    /// the cursor where it is.
    #[allow(clippy::too_many_arguments)]
    fn flush(
        &mut self,
        batch: &mut Pending,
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
            deliver(sink.as_mut(), custody, external_id, batch)?;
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
                    .extend(batch.params.iter().map(|p| p.key.clone()));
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
        *batch = Pending::default();
        *points = 0;
        Ok(())
    }
}

/// Why a run's poll stopped.
enum Abort {
    /// The custody chokepoint refused an off-box call; the next poll judges
    /// the run again.
    Refused,
    /// It failed; the next poll retries.
    Error(String),
    /// The test hook stopped the whole poll, as a crash would.
    Crash(String),
}

impl From<DeliverError> for Abort {
    fn from(error: DeliverError) -> Self {
        match error {
            DeliverError::Refused => Self::Refused,
            // What was read and not sent is read again at the next poll.
            unjudged @ DeliverError::Unjudged(_) => Self::Error(unjudged.to_string()),
            DeliverError::Sink(e) => Self::Error(e),
        }
    }
}

/// One thing to send.
enum Unit {
    Metric(MetricOut),
    Param(ParamOut),
    Tag(String, String),
}

fn fits(batch: &Pending, unit: &Unit, limits: Limits, reserve: usize) -> bool {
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
/// For an `off_box` sink a metric or param key is left as it is, for the
/// chokepoint to judge; a loopback sink's keys are made MLflow-safe.
fn units_of(
    line: Option<TrackLine>,
    entry: &mut Entry,
    known: &mut Known,
    batch: &Pending,
    off_box: bool,
) -> (Vec<Unit>, Option<u64>) {
    let key_of = |key: String| if off_box { key } else { sanitize_key(&key) };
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
                let k = key_of(format!("{}/{name}", p.stage));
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
                    restricted: p.restricted,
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
                let k = key_of(format!("summary/{name}"));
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
                    restricted: s.restricted,
                }));
            }
            (out, None)
        }
        Some(TrackLine::Params(p)) => {
            for (name, value) in &p.params {
                let k = key_of(name.clone());
                if entry.params_sent.contains(&k) || batch.params.iter().any(|b| b.key == k) {
                    continue;
                }
                if out
                    .iter()
                    .any(|u| matches!(u, Unit::Param(b) if b.key == k))
                {
                    continue;
                }
                out.push(Unit::Param(ParamOut {
                    key: k,
                    value: ParamValue::of(value),
                    restricted: p.restricted,
                }));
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
            out.push(Unit::Tag(GAP_TAG.into(), g.dropped.to_string()));
            (out, None)
        }
        _ => (out, None),
    }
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
        (TENANT_TAG.into(), tenant.to_string()),
        (RECIPE_TAG.into(), run.recipe.clone()),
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
    use std::sync::{Arc, Mutex};

    use blut_types::trust::VerdictWord;

    use super::*;
    use crate::sinks::fixture::{JOB, World, held_cases};
    use crate::sinks::mlflow::LIMITS;
    use crate::sinks::{Batch, Cleared, Opened};

    /// What a fake tracker was asked.
    #[derive(Clone, Debug, PartialEq)]
    enum Call {
        Open(OpenRequest),
        Send(Batch),
        Status,
    }

    struct Fake {
        name: String,
        boundary: Boundary,
        calls: Arc<Mutex<Vec<Call>>>,
    }

    impl Sink for Fake {
        fn name(&self) -> &str {
            &self.name
        }
        fn kind(&self) -> &'static str {
            "mlflow"
        }
        fn boundary(&self) -> Boundary {
            self.boundary
        }
        fn limits(&self) -> Limits {
            LIMITS
        }
        fn open(&mut self, _: &Cleared, request: &OpenRequest) -> Result<Opened, String> {
            self.calls.lock().unwrap().push(Call::Open(request.clone()));
            Ok(Opened {
                external_id: "run1".into(),
                container_id: "1".into(),
                url: None,
                floor: Floor::default(),
                created: true,
            })
        }
        fn floor(&mut self, _: &Cleared, _: &str) -> Result<Floor, String> {
            Ok(Floor::default())
        }
        fn send(&mut self, _: &Cleared, _: &str, batch: &Batch) -> Result<(), String> {
            self.calls.lock().unwrap().push(Call::Send(batch.clone()));
            Ok(())
        }
        fn set_status(
            &mut self,
            _: &Cleared,
            _: &str,
            _: RunStatus,
            _: Option<i64>,
        ) -> Result<(), String> {
            self.calls.lock().unwrap().push(Call::Status);
            Ok(())
        }
    }

    /// A poller over `w` with a loopback sink `local` and an off-box sink
    /// `remote`; `blut` is the program it runs.
    struct Rig {
        poller: Poller,
        local: Arc<Mutex<Vec<Call>>>,
        remote: Arc<Mutex<Vec<Call>>>,
    }

    impl Rig {
        fn new(w: &World, blut: &str) -> Self {
            let config = TrackConfig::parse(&format!(
                "[track]\nblut = {blut:?}\n\n\
                 [[track.sink]]\nname = \"local\"\nkind = \"mlflow\"\nurl = \"http://127.0.0.1:1\"\n\n\
                 [[track.sink]]\nname = \"remote\"\nkind = \"mlflow\"\nurl = \"http://192.0.2.1:9\"\n\n\
                 [[track.route]]\nname = \"all\"\nsinks = [\"remote\", \"local\"]\nrecipe = \"train\"\n"
            ))
            .unwrap();
            let env = |name: &str| match name {
                "BLUT_TRAIN_DATA_DIR" => Some(w.data().into_os_string()),
                "BLUT_TRAIN_JOBS_DIR" => Some(w.jobs().into_os_string()),
                _ => None,
            };
            let paths = Paths::from_env(&env, None).unwrap();
            let mut poller = Poller::new(config, paths, w.td.path().join("state")).unwrap();
            let local = Arc::new(Mutex::new(Vec::new()));
            let remote = Arc::new(Mutex::new(Vec::new()));
            for (name, boundary, calls) in [
                ("local", Boundary::Local, &local),
                ("remote", Boundary::OffBox, &remote),
            ] {
                poller.sinks.insert(
                    name.into(),
                    Box::new(Fake {
                        name: name.into(),
                        boundary,
                        calls: calls.clone(),
                    }),
                );
            }
            Self {
                poller,
                local,
                remote,
            }
        }

        fn poll(&mut self) -> PollReport {
            self.poller
                .poll_once(&PollOptions::new().backfill(true))
                .unwrap()
        }

        fn remote(&self) -> Vec<Call> {
            self.remote.lock().unwrap().clone()
        }

        fn local(&self) -> Vec<Call> {
            self.local.lock().unwrap().clone()
        }
    }

    fn append(path: &Path, line: &Value) {
        use std::io::Write as _;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(file, "{line}").unwrap();
    }

    /// The run `job` of `research/dev` in `w`'s run ledger, with a point and
    /// `params` in its track files.
    fn run(w: &World, job: &str, params: Value) {
        append(
            &w.data().join("run-ledger.jsonl"),
            &serde_json::json!({
                "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": job,
                "recipe": "train", "intent": "probe", "started_unix": 1,
                "tenant": "research/dev", "experiment": "lr", "arm": "warmup", "seed": 3,
                "identity": {"blut_job_id": job}, "track": {"tags": ["ward7"]},
            }),
        );
        let track = w.job(job).join("track");
        append(
            &track.join("metrics.jsonl"),
            &serde_json::json!({
                "kind": "metric", "v": 1, "seq": 1, "at_ms": 1001, "node_idx": 0,
                "stage": "train", "step": 1, "source": "metric",
                "values": {"loss": 0.5, "patient Alice": 1.0}, "restricted": false,
            }),
        );
        append(
            &track.join("params.jsonl"),
            &serde_json::json!({"kind": "params", "at_ms": 1, "origin": "trainer",
                                "params": params, "restricted": false}),
        );
    }

    /// E6, G8: each way the sidecar cannot be sure a job is open keeps its
    /// run off the remote tracker; the loopback one still mirrors it. An
    /// Open v2 job's run reaches both.
    #[test]
    fn of_record_in_each_sidecar() {
        for (case, w, job) in held_cases() {
            run(&w, job, serde_json::json!({"lr": 0.001}));
            let mut rig = Rig::new(&w, &w.engine());
            let report = rig.poll();
            assert!(report.errors.is_empty(), "{case}: {:?}", report.errors);
            assert_eq!(report.refused, 1, "{case}");
            assert!(rig.remote().is_empty(), "{case}");
            assert!(matches!(rig.local().first(), Some(Call::Open(_))), "{case}");
        }
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        run(&w, JOB, serde_json::json!({"lr": 0.001}));
        let mut rig = Rig::new(&w, &w.engine());
        let report = rig.poll();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.refused, 0);
        let Some(Call::Open(open)) = rig.remote().first().cloned() else {
            panic!("{:?}", rig.remote())
        };
        assert_eq!(
            open.tags,
            vec![
                (
                    crate::sinks::mlflow::RUN_UID_TAG.to_string(),
                    JOB.to_string()
                ),
                (TENANT_TAG.to_string(), "research/dev".to_string()),
                (RECIPE_TAG.to_string(), "train".to_string()),
            ]
        );
        // A held run is judged again each poll: revoked, it stops.
        w.revoke(JOB);
        append(
            &w.job(JOB).join("track/metrics.jsonl"),
            &serde_json::json!({"kind": "metric", "v": 1, "seq": 2, "at_ms": 1002,
                                "node_idx": 0, "stage": "train", "step": 2,
                                "source": "metric", "values": {"loss": 0.4},
                                "restricted": false}),
        );
        let sent = rig.remote().len();
        assert_eq!(rig.poll().refused, 1);
        assert_eq!(rig.remote().len(), sent);
    }

    /// Params through the poller: an off-box tracker gets the keys that are
    /// `Name`s with values that are numbers, booleans or the job's recorded
    /// tokens; the loopback tracker gets every param.
    #[test]
    fn mlflow_params() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        run(
            &w,
            JOB,
            serde_json::json!({
                "lr": 0.001, "optimizer": "adamw", "flag": true,
                "data path": "adamw", "opt2": "sgd", "note": "patient Alice",
                "subject": "ward7-alice-20261224", "nested": {"a": 1},
            }),
        );
        let mut rig = Rig::new(&w, &w.engine());
        let report = rig.poll();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let params = |calls: Vec<Call>| {
            let mut params: Vec<(String, String)> = calls
                .into_iter()
                .filter_map(|call| match call {
                    Call::Send(batch) => Some(batch.params),
                    _ => None,
                })
                .flatten()
                .collect();
            params.sort();
            params
        };
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(
            params(rig.remote()),
            [
                pair("flag", "true"),
                pair("lr", "0.001"),
                pair("optimizer", "adamw")
            ]
        );
        assert_eq!(params(rig.local()).len(), 8);
        // Metrics: `Name` keys only; the identity and free tags stay here.
        let remote = format!("{:?}", rig.remote());
        for text in ["patient", "Alice", "ward7", "probe", "warmup", "identity"] {
            assert!(!remote.contains(text), "{text} in {remote}");
        }
        assert!(remote.contains("train/loss"));
    }

    /// The keys an off-box or loopback tracker was sent, sorted: metric
    /// names and parameter keys.
    fn keys_sent(calls: Vec<Call>) -> Vec<String> {
        let mut keys: Vec<String> = calls
            .into_iter()
            .filter_map(|call| match call {
                Call::Send(batch) => Some(
                    batch
                        .metrics
                        .into_iter()
                        .map(|m| m.key)
                        .chain(batch.params.into_iter().map(|(k, _)| k))
                        .collect::<Vec<_>>(),
                ),
                _ => None,
            })
            .flatten()
            .collect();
        keys.sort();
        keys
    }

    /// The project each `open` asked for.
    fn projects(calls: Vec<Call>) -> Vec<Option<String>> {
        calls
            .into_iter()
            .filter_map(|call| match call {
                Call::Open(request) => Some(request.project),
                _ => None,
            })
            .collect()
    }

    /// An Open run of `w` whose ledger names the project `project`, with
    /// points `loss` and `ward7` and params `lr` and `WARD7_lr`.
    fn named_run(w: &World, project: Option<&str>) {
        append(
            &w.data().join("run-ledger.jsonl"),
            &serde_json::json!({
                "kind": "run_started", "schema": "blut.run-ledger/v1", "run_uid": JOB,
                "recipe": "train", "intent": "probe", "started_unix": 1,
                "tenant": "research/dev", "identity": {"blut_job_id": JOB},
                "track": {"project": project},
            }),
        );
        let track = w.job(JOB).join("track");
        append(
            &track.join("metrics.jsonl"),
            &serde_json::json!({
                "kind": "metric", "v": 1, "seq": 1, "at_ms": 1001, "node_idx": 0,
                "stage": "train", "step": 1, "source": "metric",
                "values": {"loss": 0.5, "ward7": 0.25}, "restricted": false,
            }),
        );
        append(
            &track.join("params.jsonl"),
            &serde_json::json!({"kind": "params", "at_ms": 1, "origin": "trainer",
                                "params": {"lr": 0.001, "WARD7_lr": 0.5},
                                "restricted": false}),
        );
    }

    /// Owner decision 2026-12-26: a metric name, a parameter key or a
    /// project leaves only once the engine judged it (`blut export names`,
    /// the rule every export holds a chosen name to): an open name is sent,
    /// one holding a withheld record's spelling (`ward7`, in any case) is
    /// dropped, with its value. The loopback tracker gets every name.
    #[test]
    fn a_name_leaves_only_once_the_engine_lets_it() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        named_run(&w, Some("ward7_study"));
        let mut rig = Rig::new(&w, &w.engine());
        let report = rig.poll();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(keys_sent(rig.remote()), ["lr", "train/loss"]);
        assert_eq!(projects(rig.remote()), [None]);
        assert_eq!(
            keys_sent(rig.local()),
            ["WARD7_lr", "lr", "train/loss", "train/ward7"]
        );
        assert_eq!(projects(rig.local()), [Some("ward7_study".to_string())]);
        let mut asked = w.names_asked();
        asked.sort();
        asked.dedup();
        assert_eq!(
            asked,
            ["WARD7_lr", "lr", "train/loss", "train/ward7", "ward7_study"]
        );
        let remote = format!("{:?}", rig.remote()).to_lowercase();
        assert!(!remote.contains("ward7"), "{remote}");
    }

    /// Owner decision 2026-12-26: with no verdict from the engine (a CLI
    /// that is not there, fails, answers nothing, or answers another
    /// schema), an off-box tracker is sent nothing at all: no run, no name,
    /// no number, whether or not the run names a project (a run that opens
    /// with no name to judge still waits for an answer). The poll says why,
    /// and keeps what it read for the next one, which sends it once the
    /// engine answers.
    #[cfg(unix)]
    #[test]
    fn a_missing_verdict_sends_nothing() {
        use std::os::unix::fs::PermissionsExt as _;
        // Each CLI but the missing one does every other command (`exp link`
        // for the loopback sink) as the engine would.
        let cases: [(&str, Option<&str>); 4] = [
            ("a CLI that is not there", None),
            (
                "a CLI that fails",
                Some(
                    "[ \"$2\" = names ] && { echo 'no such command: names' >&2; exit 2; }; exit 0",
                ),
            ),
            ("a CLI that answers nothing", Some("exit 0")),
            (
                "a CLI that answers another schema",
                Some(
                    "[ \"$2\" = names ] && echo '{\"schema\":\"blut.other/v1\",\"open\":[\"lr\"]}'; exit 0",
                ),
            ),
        ];
        for ((case, body), project) in cases
            .into_iter()
            .flat_map(|case| [(case, Some("ward7_study")), (case, None)])
        {
            let case = format!("{case}, project {project:?}");
            let w = World::new();
            w.v2_job(JOB, "research/dev", VerdictWord::Open);
            named_run(&w, project);
            let cli = w.td.path().join("cli");
            if let Some(body) = body {
                std::fs::write(&cli, format!("#!/bin/sh\n{body}\n")).unwrap();
                std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            let mut rig = Rig::new(&w, &cli.display().to_string());
            let report = rig.poll();
            assert!(rig.remote().is_empty(), "{case}: {:?}", rig.remote());
            assert!(
                report
                    .errors
                    .iter()
                    .any(|e| e.contains("remote") && e.contains("the engine gave no verdict")),
                "{case}: {:?}",
                report.errors
            );
            if body.is_some() {
                assert_eq!(
                    keys_sent(rig.local()),
                    ["WARD7_lr", "lr", "train/loss", "train/ward7"],
                    "{case}"
                );
            }
            // Once the engine answers, what was held is sent.
            let mut rig = Rig::new(&w, &w.engine());
            let report = rig.poll();
            assert!(report.errors.is_empty(), "{case}: {:?}", report.errors);
            assert_eq!(keys_sent(rig.remote()), ["lr", "train/loss"], "{case}");
        }
    }

    /// Owner decision 2026-12-26: a job whose custody is not open off the
    /// box sends nothing off it (no run, no name, no number, no metadata),
    /// and its names are not even put to the engine: a Restricted verdict,
    /// and each way the sidecar cannot be sure a job is open (no record,
    /// a legacy job, a revoked log, a stale validation).
    #[test]
    fn a_job_not_open_off_the_box_sends_nothing() {
        let restricted = World::new();
        restricted.v2_job(JOB, "research/dev", VerdictWord::Restricted);
        let cases = std::iter::once(("a Restricted verdict", restricted, JOB))
            .chain(held_cases())
            .collect::<Vec<_>>();
        for (case, w, job) in cases {
            run(&w, job, serde_json::json!({"lr": 0.001}));
            let mut rig = Rig::new(&w, &w.engine());
            let report = rig.poll();
            assert_eq!(report.refused, 1, "{case}");
            assert!(rig.remote().is_empty(), "{case}: {:?}", rig.remote());
            assert!(w.names_asked().is_empty(), "{case}: {:?}", w.names_asked());
            assert!(!rig.local().is_empty(), "{case}");
        }
    }

    /// EMIT-S1: a record drawn from a line marked restricted, or written
    /// before the engine kept the mark, never reaches an off-box tracker,
    /// whatever it is (a point, a summary, params); the loopback tracker
    /// still gets it. An unmarked record of the same run leaves.
    #[test]
    fn a_marked_record_stays_on_the_box() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        run(&w, JOB, serde_json::json!({"lr": 0.001}));
        let track = w.job(JOB).join("track");
        let metrics = track.join("metrics.jsonl");
        append(
            &metrics,
            &serde_json::json!({"kind": "metric", "v": 1, "seq": 2, "at_ms": 1002,
                                "node_idx": 0, "stage": "train", "step": 2, "source": "metric",
                                "values": {"marked": 0.25}, "restricted": true}),
        );
        append(
            &metrics,
            &serde_json::json!({"kind": "metric", "v": 1, "seq": 3, "at_ms": 1003,
                                "node_idx": 0, "stage": "train", "step": 3, "source": "metric",
                                "values": {"unjudged": 0.5}}),
        );
        append(
            &metrics,
            &serde_json::json!({"kind": "summary", "at_ms": 1004, "node_idx": 0,
                                "stage": "train", "values": {"best": 0.75},
                                "restricted": true}),
        );
        append(
            &track.join("params.jsonl"),
            &serde_json::json!({"kind": "params", "at_ms": 2, "origin": "trainer",
                                "params": {"secret_lr": 0.5}, "restricted": true}),
        );
        append(
            &track.join("params.jsonl"),
            &serde_json::json!({"kind": "params", "at_ms": 3, "origin": "trainer",
                                "params": {"old_lr": 0.5}}),
        );
        let mut rig = Rig::new(&w, &w.engine());
        let report = rig.poll();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        let sent = |calls: Vec<Call>| {
            let mut keys: Vec<String> = calls
                .into_iter()
                .filter_map(|call| match call {
                    Call::Send(batch) => Some(
                        batch
                            .metrics
                            .into_iter()
                            .map(|m| m.key)
                            .chain(batch.params.into_iter().map(|(k, _)| k))
                            .collect::<Vec<_>>(),
                    ),
                    _ => None,
                })
                .flatten()
                .collect();
            keys.sort();
            keys
        };
        assert_eq!(sent(rig.remote()), ["lr", "train/loss"]);
        assert_eq!(
            sent(rig.local()),
            [
                "lr",
                "old_lr",
                "secret_lr",
                "summary/best",
                "train/loss",
                "train/marked",
                "train/patient Alice",
                "train/unjudged",
            ]
        );
    }

    /// AL-S1: a JSON string is never a number or a boolean, however it
    /// reads. An identifier logged as a string (an MRN, a date of birth, a
    /// phone number, a long digit run, "true") leaves only as one of the
    /// job's recorded tokens, which an id-shaped word never is. A real JSON
    /// number or boolean still leaves.
    #[test]
    fn a_string_param_that_reads_as_a_number_is_not_one() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let digits = "9".repeat(300);
        run(
            &w,
            JOB,
            serde_json::json!({
                "mrn": "00012345", "dob": "19700101", "nhs": "+4857773456",
                "tel": "+15551234567", "long": digits, "small": "12", "neg": "-3",
                "exp": "1e5", "flag": "true", "lr": 0.001, "big": 1e300, "on": true,
            }),
        );
        let mut rig = Rig::new(&w, &w.engine());
        assert!(rig.poll().errors.is_empty());
        let sent: Vec<(String, String)> = rig
            .remote()
            .into_iter()
            .filter_map(|call| match call {
                Call::Send(batch) => Some(batch.params),
                _ => None,
            })
            .flatten()
            .collect();
        let keys: BTreeSet<&str> = sent.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, BTreeSet::from(["big", "lr", "on"]), "{sent:?}");
        let remote = format!("{:?}", rig.remote());
        for text in [
            "00012345",
            "19700101",
            "4857773456",
            "15551234567",
            "999999999",
        ] {
            assert!(!remote.contains(text), "{text} in {remote}");
        }
    }

    /// AL-S2: custody is judged at each off-box call, after the lines it
    /// sends were read. A job revoked between two batches of one poll gets
    /// no further batch, and the cursor of the batch it did not get stays
    /// where it was; the loopback tracker still gets every batch.
    #[test]
    fn a_revocation_between_batches_stops_the_next_batch() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        run(&w, JOB, serde_json::json!({"lr": 0.001}));
        let job_dir = w.job(JOB);
        let mut revoked = false;
        let mut rig = Rig::new(&w, &w.engine());
        rig.poller.after_send = Some(Box::new(move |k: &str| {
            if !revoked && k.ends_with(" remote") {
                crate::sinks::fixture::revoke_dir(&job_dir);
                revoked = true;
            }
            Ok(())
        }));
        let report = rig.poll();
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.refused, 1);
        let remote = rig.remote();
        assert!(
            !remote
                .iter()
                .any(|call| matches!(call, Call::Send(batch) if !batch.metrics.is_empty())),
            "{remote:?}"
        );
        let state = State::load(&rig.poller.state_dir).unwrap().unwrap();
        let entry = &state.entries[&key(JOB, "remote")];
        assert!(entry.params_offset > 0);
        assert_eq!(entry.metrics_offset, 0, "the held batch is read again");
        assert!(entry.refused.is_some());
        assert!(
            rig.local()
                .iter()
                .any(|call| matches!(call, Call::Send(batch) if !batch.metrics.is_empty()))
        );
    }

    /// O14 for the tracker: a run held from an off-box sink while the
    /// validation is stale runs `blut export sweep --quick` at most once per
    /// poll interval.
    #[cfg(unix)]
    #[test]
    fn a_held_sidecar_runs_sweep_quick_at_most_once_per_interval() {
        use std::os::unix::fs::PermissionsExt as _;
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::write(w.registry(), b"registry, changed").unwrap();
        run(&w, JOB, serde_json::json!({"lr": 0.001}));
        let calls = w.td.path().join("calls");
        let cli = w.td.path().join("blut");
        std::fs::write(
            &cli,
            format!(
                "#!/bin/sh\n[ \"$2\" = names ] && exec '{}' \"$@\"\n\
                 [ \"$1\" = export ] && echo \"$@\" >> '{}'\nexit 0\n",
                w.engine(),
                calls.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut rig = Rig::new(&w, &cli.display().to_string());
        for _ in 0..3 {
            assert_eq!(rig.poll().refused, 1);
        }
        assert_eq!(
            std::fs::read_to_string(&calls).unwrap(),
            "export sweep --quick\n"
        );
        // Re-validated, the run leaves without another sweep.
        w.validate();
        let report = rig.poll();
        assert_eq!(report.refused, 0);
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(), 1);
    }

    fn metric(n: usize) -> Unit {
        Unit::Metric(MetricOut {
            key: format!("k{n}"),
            value: 1.0,
            timestamp_ms: 0,
            step: 0,
            seq: None,
            epoch: None,
            restricted: false,
        })
    }

    #[test]
    fn batches_stay_within_the_limits_and_keep_room_for_the_seq_tag() {
        let mut batch = Pending::default();
        let mut n = 0;
        while fits(&batch, &metric(n), LIMITS, 1) {
            if let Unit::Metric(m) = metric(n) {
                batch.metrics.push(m);
            }
            n += 1;
        }
        assert_eq!(batch.metrics.len(), 999, "one slot left for blut.seq");
        let mut batch = Pending::default();
        let p = || ParamOut {
            key: "p".into(),
            value: ParamValue::Text("v".into()),
            restricted: false,
        };
        while fits(&batch, &Unit::Param(p()), LIMITS, 0) {
            batch.params.push(p());
        }
        assert_eq!(batch.params.len(), 100);
    }
}
