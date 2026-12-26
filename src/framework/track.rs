// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The built-in tracker (package EX-track-store): the variables the engine
//! sets for every process of a stage, and the store of the lines a trainer
//! prints (CONTRACT.md §9 to §11).
//!
//! # The store
//!
//! One writer per job, started beside the status writer and finished with it
//! (`start_job`, `finish_job`). It owns `<job dir>/track/metrics.jsonl`
//! (metric points, summaries and the gap line) and `<job dir>/track/params.jsonl`
//! (parameters and identity). Both are append-only.
//!
//! - Nothing is created until the first metric, params, summary or identity
//!   line: a job whose stages print none has no `track/` directory, and so no
//!   parameter records.
//! - Lines reach the writer's own thread through a bounded channel
//!   ([`CHANNEL_CAPACITY`]). A full channel blocks the stage's output pump, so
//!   the trainer's stdout is slowed and nothing is dropped. (The status
//!   broadcast is lossy by design; the track file is not.)
//! - It flushes every [`FLUSH_INTERVAL`] or [`FLUSH_LINES`] records, and when
//!   the job ends.
//! - `seq` numbers the job's metric points in file order; a `plan resume`
//!   continues from the last one in the file. Points carry `attempt`, the
//!   resume attempt, from 2.
//! - [`ENV_TRACK_MAX_MB`] (default [`DEFAULT_TRACK_MAX_MB`]) caps both files
//!   together. Past it nothing more is recorded, and one `gap` line, written
//!   when the job ends, says how many records were left out.
//!
//! # Parameters
//!
//! When the store is created it first writes one `engine` params record per
//! plan node, for runs only: a job that holds a trial marker, or whose
//! `BLUT_RUN_UID` has a `RunStarted` in the run ledger (`recipe run`, `plan
//! run`, a trial's train job). A bare `blut run` and a preflight's smoke run
//! get none. Keys are `<stage>.<dotted>`, plus `blut.recipe` and `blut.class`.
//! The `node` and `node_gpu` stages give the program's own arguments
//! (`node.args.*`), its code id (`node.code`) and its environment snapshot id
//! (`node.env`); every other stage gives its arguments without `env` and
//! `env_pass`, so no variable's value is ever recorded.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, mpsc};
use std::time::{Duration, Instant};

use blut_types::track::{
    ENV_NODE_IDX, ENV_RUN_DIR, ENV_STAGE_NAME, ENV_TRACK, GapRecord, ParamOrigin, ParamRecord,
    TrackLine, TrackStamp, TrainerLine, classify_line,
};
use serde_json::{Map, Value};

use crate::framework::status::StageEvent;

/// The directory of a job's track files.
pub const TRACK_DIR: &str = "track";
/// Metric points, summaries and the gap line.
pub const METRICS_FILE: &str = "metrics.jsonl";
/// Parameters and identity.
pub const PARAMS_FILE: &str = "params.jsonl";
/// The size cap of a job's track files, in MiB.
pub const ENV_TRACK_MAX_MB: &str = "BLUT_TRACK_MAX_MB";
/// [`ENV_TRACK_MAX_MB`] when it is unset or unreadable.
pub const DEFAULT_TRACK_MAX_MB: u64 = 2048;
/// Records the writer's channel holds before a stage's output pump waits.
pub const CHANNEL_CAPACITY: usize = 8192;
/// The longest a record waits in the writer's buffer.
pub const FLUSH_INTERVAL: Duration = Duration::from_millis(250);
/// The most records the writer buffers.
pub const FLUSH_LINES: usize = 256;
/// The least time between two progress-bar `StageStep`s of one node.
pub const BAR_INTERVAL: Duration = Duration::from_secs(1);

/// Takes a stage's output lines, and holds the environment the engine gives its
/// processes.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct MetricSink {
    env: Arc<Vec<(String, String)>>,
    /// Where recorded lines go. `None` records nothing.
    writer: Option<Arc<TrackWriter>>,
    /// The node the lines come from. `None` sends no `StageStep`.
    node: Option<Arc<NodeTrack>>,
}

/// What a sink knows about its node.
#[derive(Debug)]
struct NodeTrack {
    stamp: Arc<TrackStamp>,
    status: tokio::sync::broadcast::Sender<StageEvent>,
    /// When this node's progress bar last went out as a `StageStep`.
    last_bar: Mutex<Option<Instant>>,
    /// Whether a malformed line has been logged.
    warned: AtomicBool,
}

/// What [`MetricSink::feed_line`] did with a line.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Fed {
    /// Nothing: it is ordinary output.
    Passthrough,
    /// It was recorded, or it was progress and went out as a `StageStep`.
    Consumed,
    /// A control line (CONTRACT §1). It already went out as a `StageStep` and
    /// was recorded; it is returned so the stage can read what it says. The
    /// stage must not send it again.
    Status(serde_json::Value),
    /// It is the trainer's own error report.
    Error(serde_json::Value),
}

impl MetricSink {
    /// A sink for a stage's unit test: no variables, and nothing is recorded.
    pub fn for_test() -> Self {
        Self::default()
    }

    /// The variables the engine sets for a process of this stage. They are set
    /// last, so nothing a plan declares can replace one.
    pub fn run_env(&self) -> &[(String, String)] {
        &self.env
    }

    /// Offer one whole line of the process's output, without its newline.
    ///
    /// - A control line or a `BLUT_METRIC` line goes out as a `StageStep`, as
    ///   written, and is recorded as a metric point when it has values;
    /// - a progress bar goes out as a `StageStep` `{step, total}`, at most once
    ///   every [`BAR_INTERVAL`], and is not recorded;
    /// - a `BLUT_PARAMS`, `BLUT_SUMMARY` or `BLUT_IDENTITY` line is recorded;
    /// - every record carries the line's `data_class` mark as `restricted`
    ///   (docs/EXPORT_BOUNDARY.md §9): it is kept for local views, and no
    ///   export draws from it;
    /// - a `BLUT_ERROR` line is returned;
    /// - anything else, a malformed `BLUT_` line included, passes through.
    ///
    /// It blocks while the job's writer is [`CHANNEL_CAPACITY`] records
    /// behind.
    pub fn feed_line(&self, line: &str) -> Fed {
        match classify_line(line) {
            TrainerLine::Status(obj) => {
                let update = Value::Object(obj.clone());
                self.step(update.clone());
                self.record(TrainerLine::Status(obj));
                Fed::Status(update)
            }
            TrainerLine::Metric(obj) => {
                self.step(Value::Object(obj.clone()));
                self.record(TrainerLine::Metric(obj));
                Fed::Consumed
            }
            TrainerLine::Tqdm { current, total } => {
                if self.bar_due() {
                    self.step(serde_json::json!({ "step": current, "total": total }));
                }
                Fed::Consumed
            }
            line @ (TrainerLine::Params { .. }
            | TrainerLine::Summary { .. }
            | TrainerLine::Identity { .. }) => {
                self.record(line);
                Fed::Consumed
            }
            TrainerLine::Error(obj) => Fed::Error(Value::Object(obj)),
            TrainerLine::Malformed { prefix, reason } => {
                if let Some(node) = &self.node
                    && !node.warned.swap(true, Ordering::Relaxed)
                {
                    tracing::warn!(
                        "node {} ({}): a {prefix} line could not be read ({reason}); \
                         it is kept as output. Later ones are not reported.",
                        node.stamp.node_idx,
                        node.stamp.stage
                    );
                }
                Fed::Passthrough
            }
            _ => Fed::Passthrough,
        }
    }

    /// Send `update` as this node's `StageStep`. Lossy, as every step is.
    fn step(&self, update: Value) {
        if let Some(node) = &self.node {
            let _ = node.status.send(StageEvent::StageStep {
                node_idx: node.stamp.node_idx,
                stage_name: node.stamp.stage.clone(),
                update,
            });
        }
    }

    /// Whether this node's progress bar may go out now; if so, note it.
    fn bar_due(&self) -> bool {
        let Some(node) = &self.node else {
            return false;
        };
        let mut last = node
            .last_bar
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = Instant::now();
        if last.is_some_and(|at| now.duration_since(at) < BAR_INTERVAL) {
            return false;
        }
        *last = Some(now);
        true
    }

    /// Hand `line` to the job's writer, waiting while its channel is full.
    fn record(&self, line: TrainerLine) {
        if let (Some(writer), Some(node)) = (&self.writer, &self.node) {
            writer.send(Msg::Line {
                stamp: node.stamp.clone(),
                at_ms: now_ms(),
                line: Box::new(line),
            });
        }
    }
}

// ── the per-node sink and environment ───────────────────────────────

/// The sink of node `node_idx` (stage `stage`, attempt directory `run_dir`) of
/// the job in `job_dir`. Its processes get the job's variables `job_env`, then
/// `BLUT_TRACK=1`, `BLUT_NODE_IDX`, `BLUT_STAGE_NAME` and `BLUT_RUN_DIR`. Its
/// lines go to the job's writer when one was started ([`start_job`]), and its
/// steps to `status`.
pub(crate) fn node_sink(
    job_dir: &Path,
    job_env: &[(String, String)],
    node_idx: u32,
    stage: &str,
    run_dir: &Path,
    status: tokio::sync::broadcast::Sender<StageEvent>,
) -> MetricSink {
    let mut env: Vec<(String, String)> = job_env.to_vec();
    for (name, value) in [
        (ENV_TRACK, "1".to_string()),
        (ENV_NODE_IDX, node_idx.to_string()),
        (ENV_STAGE_NAME, stage.to_string()),
        (ENV_RUN_DIR, run_dir.to_string_lossy().into_owned()),
    ] {
        env.retain(|(n, _)| n != name);
        env.push((name.to_string(), value));
    }
    let stamp = TrackStamp::new(node_idx, stage).with_attempt(resume_attempt(job_env));
    MetricSink {
        env: Arc::new(env),
        writer: registered(job_dir),
        node: Some(Arc::new(NodeTrack {
            stamp: Arc::new(stamp),
            status,
            last_bar: Mutex::new(None),
            warned: AtomicBool::new(false),
        })),
    }
}

/// The `plan resume` attempt `job_env` names: `n` of a `BLUT_RUN_UID` that
/// ends in `~a<n>`.
fn resume_attempt(job_env: &[(String, String)]) -> Option<u32> {
    let uid = env_value(job_env, crate::run_facts::ENV_RUN_UID)?;
    let (_, n) = uid.rsplit_once("~a")?;
    n.parse().ok().filter(|n| *n > 1)
}

fn env_value<'a>(env: &'a [(String, String)], name: &str) -> Option<&'a str> {
    env.iter()
        .rev()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

// ── the job's writer ────────────────────────────────────────────────

/// The writers of the jobs this process runs, by job directory. A node finds
/// its job's here: the executor's per-node state has no place for it.
static JOBS: LazyLock<Mutex<HashMap<PathBuf, Arc<TrackWriter>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn jobs() -> std::sync::MutexGuard<'static, HashMap<PathBuf, Arc<TrackWriter>>> {
    JOBS.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn registered(job_dir: &Path) -> Option<Arc<TrackWriter>> {
    jobs().get(job_dir).cloned()
}

/// Start the writer of the job in `job_dir`, whose processes get `job_env`.
/// `engine_params` are written when the store is created, if the job is a run
/// (see the module docs). Nothing is created on disk yet.
pub(crate) fn start_job(
    job_dir: &Path,
    job_env: &[(String, String)],
    engine_params: Vec<ParamRecord>,
) {
    let cap_mb = std::env::var(ENV_TRACK_MAX_MB)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_TRACK_MAX_MB);
    start_job_capped(
        job_dir,
        job_env,
        engine_params,
        cap_mb.saturating_mul(1 << 20),
    );
}

/// [`start_job`] with a cap of `cap_bytes`.
fn start_job_capped(
    job_dir: &Path,
    job_env: &[(String, String)],
    engine_params: Vec<ParamRecord>,
    cap_bytes: u64,
) {
    let writer = TrackWriter::spawn(Store::new(job_dir, cap_bytes, job_env, engine_params));
    let previous = jobs().insert(job_dir.to_path_buf(), Arc::new(writer));
    if let Some(previous) = previous {
        previous.finish();
    }
}

/// Flush and stop the writer of the job in `job_dir`. Lines fed after this
/// are not recorded. Blocks until the files are written.
pub(crate) fn finish_job(job_dir: &Path) {
    let writer = jobs().remove(job_dir);
    if let Some(writer) = writer {
        writer.finish();
    }
}

/// The `engine` params records of a plan: one per node, given as its index,
/// stage and arguments. `recipe` is the plan's name and `class` its queue
/// class.
pub(crate) fn engine_params<'a>(
    recipe: &str,
    class: &str,
    nodes: impl IntoIterator<Item = (u32, &'a str, &'a Value)>,
) -> Vec<ParamRecord> {
    let at_ms = now_ms();
    nodes
        .into_iter()
        .map(|(node_idx, stage, args)| {
            let mut params = BTreeMap::new();
            flatten_into(&mut params, stage, &node_projection(stage, args));
            params.insert("blut.recipe".to_string(), Value::from(recipe));
            params.insert("blut.class".to_string(), Value::from(class));
            // What the engine launched, not a trainer line: nothing marks it.
            ParamRecord::new(at_ms, ParamOrigin::Engine, params)
                .with_node_idx(Some(node_idx))
                .with_stage(Some(stage.to_string()))
                .with_restricted(false)
        })
        .collect()
}

/// What of a node's arguments is recorded. `node` and `node_gpu`: the
/// program's own arguments, the code id and the environment snapshot id.
/// Every other stage: its arguments without `env` and `env_pass`, which name
/// variables and hold their values.
fn node_projection(stage: &str, args: &Value) -> Value {
    use blut_types::cookbook::{NODE_GPU_STAGE, NODE_STAGE};
    let Some(obj) = args.as_object() else {
        return args.clone();
    };
    if stage == NODE_STAGE || stage == NODE_GPU_STAGE {
        let mut kept = Map::new();
        for key in ["args", "code", "env"] {
            if let Some(value) = obj.get(key) {
                kept.insert(key.to_string(), value.clone());
            }
        }
        return Value::Object(kept);
    }
    let mut kept = obj.clone();
    kept.remove("env");
    kept.remove("env_pass");
    Value::Object(kept)
}

/// Put `value` into `out` under `prefix`, objects flattened to dotted names.
/// An empty object gives nothing; arrays and scalars are kept whole.
fn flatten_into(out: &mut BTreeMap<String, Value>, prefix: &str, value: &Value) {
    match value {
        Value::Object(obj) => {
            for (key, inner) in obj {
                flatten_into(out, &format!("{prefix}.{key}"), inner);
            }
        }
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

enum Msg {
    Line {
        stamp: Arc<TrackStamp>,
        at_ms: u64,
        line: Box<TrainerLine>,
    },
    Finish,
}

/// Writes one job's track files on a thread of its own.
#[derive(Debug)]
pub(crate) struct TrackWriter {
    tx: mpsc::SyncSender<Msg>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl TrackWriter {
    fn spawn(mut store: Store) -> Self {
        let (tx, rx) = mpsc::sync_channel(CHANNEL_CAPACITY);
        let thread = std::thread::Builder::new()
            .name("blut-track".into())
            .spawn(move || store.run(&rx))
            .map_err(|e| tracing::warn!("track writer: cannot start its thread: {e}"))
            .ok();
        Self {
            tx,
            thread: Mutex::new(thread),
        }
    }

    /// Queue `msg`, waiting while the channel is full. A finished writer
    /// drops it.
    fn send(&self, msg: Msg) {
        let _ = self.tx.send(msg);
    }

    /// Write what is queued, then stop.
    fn finish(&self) {
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(thread) = thread {
            self.send(Msg::Finish);
            if thread.join().is_err() {
                tracing::warn!("track writer: its thread panicked");
            }
        }
    }
}

/// Which file a record goes to.
#[derive(Clone, Copy)]
enum TrackFile {
    Metrics,
    Params,
}

/// The writer thread's state.
struct Store {
    dir: PathBuf,
    job_dir: PathBuf,
    cap_bytes: u64,
    job_env: Vec<(String, String)>,
    /// Written when the store is created, if the job is a run.
    engine_params: Vec<ParamRecord>,
    created: bool,
    metrics: Option<std::io::BufWriter<std::fs::File>>,
    params: Option<std::io::BufWriter<std::fs::File>>,
    next_seq: u64,
    written: u64,
    dropped: u64,
    buffered: usize,
    failed: bool,
}

impl Store {
    fn new(
        job_dir: &Path,
        cap_bytes: u64,
        job_env: &[(String, String)],
        engine_params: Vec<ParamRecord>,
    ) -> Self {
        Self {
            dir: job_dir.join(TRACK_DIR),
            job_dir: job_dir.to_path_buf(),
            cap_bytes,
            job_env: job_env.to_vec(),
            engine_params,
            created: false,
            metrics: None,
            params: None,
            next_seq: 0,
            written: 0,
            dropped: 0,
            buffered: 0,
            failed: false,
        }
    }

    fn run(&mut self, rx: &mpsc::Receiver<Msg>) {
        let mut due: Option<Instant> = None;
        loop {
            let msg = match due {
                Some(at) => match rx.recv_timeout(at.saturating_duration_since(Instant::now())) {
                    Ok(msg) => Some(msg),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                },
                None => match rx.recv() {
                    Ok(msg) => Some(msg),
                    Err(_) => break,
                },
            };
            match msg {
                Some(Msg::Finish) => break,
                Some(Msg::Line { stamp, at_ms, line }) => {
                    self.take(&stamp, at_ms, &line);
                    if self.buffered >= FLUSH_LINES {
                        self.flush();
                        due = None;
                    } else if self.buffered > 0 && due.is_none() {
                        due = Some(Instant::now() + FLUSH_INTERVAL);
                    }
                }
                None => {
                    self.flush();
                    due = None;
                }
            }
        }
        self.end();
    }

    /// Record one line.
    fn take(&mut self, stamp: &TrackStamp, at_ms: u64, line: &TrainerLine) {
        if self.failed {
            return;
        }
        if !self.created {
            // Only a line that gives a record creates the store.
            let mut probe = 0;
            if line.to_track(stamp, at_ms, &mut probe).is_none() {
                return;
            }
            self.create();
            if self.failed {
                return;
            }
        }
        let Some(record) = line.to_track(stamp, at_ms, &mut self.next_seq) else {
            return;
        };
        let file = match record {
            TrackLine::Params(_) | TrackLine::Identity(_) => TrackFile::Params,
            _ => TrackFile::Metrics,
        };
        self.write(file, &record, false);
    }

    /// Create `track/`, find where `seq` continues, and write the engine's
    /// params when the job is a run.
    fn create(&mut self) {
        self.created = true;
        if let Err(e) = std::fs::create_dir_all(&self.dir) {
            let dir = self.dir.clone();
            return self.fail(&dir, &e);
        }
        let metrics = self.dir.join(METRICS_FILE);
        self.next_seq = last_seq(&metrics).map_or(0, |seq| seq.saturating_add(1));
        // A run that died mid-line left a torn last line: end it, so the next
        // record starts a line of its own.
        for name in [METRICS_FILE, PARAMS_FILE] {
            let path = self.dir.join(name);
            if let Err(e) = end_torn_line(&path) {
                return self.fail(&path, &e);
            }
        }
        self.written = [METRICS_FILE, PARAMS_FILE]
            .iter()
            .filter_map(|name| std::fs::metadata(self.dir.join(name)).ok())
            .map(|meta| meta.len())
            .sum();
        let params = std::mem::take(&mut self.engine_params);
        if !params.is_empty() && is_run(&self.job_dir, &self.job_env) {
            for record in params {
                self.write(TrackFile::Params, &TrackLine::Params(record), false);
            }
        }
    }

    /// Append `record` unless the cap is reached (`forced` ignores the cap).
    fn write(&mut self, file: TrackFile, record: &TrackLine, forced: bool) {
        if self.failed {
            return;
        }
        let mut line = match serde_json::to_string(record) {
            Ok(line) => line,
            Err(e) => {
                tracing::warn!("track writer: cannot encode a record: {e}");
                return;
            }
        };
        line.push('\n');
        let len = line.len() as u64;
        if !forced && self.written.saturating_add(len) > self.cap_bytes {
            self.dropped += 1;
            return;
        }
        let path = self.dir.join(match file {
            TrackFile::Metrics => METRICS_FILE,
            TrackFile::Params => PARAMS_FILE,
        });
        let slot = match file {
            TrackFile::Metrics => &mut self.metrics,
            TrackFile::Params => &mut self.params,
        };
        if slot.is_none() {
            match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
            {
                Ok(f) => *slot = Some(std::io::BufWriter::with_capacity(64 * 1024, f)),
                Err(e) => return self.fail(&path, &e),
            }
        }
        if let Some(w) = slot
            && let Err(e) = w.write_all(line.as_bytes())
        {
            return self.fail(&path, &e);
        }
        self.written = self.written.saturating_add(len);
        self.buffered += 1;
    }

    fn flush(&mut self) {
        for (slot, name) in [
            (&mut self.metrics, METRICS_FILE),
            (&mut self.params, PARAMS_FILE),
        ] {
            if let Some(w) = slot
                && let Err(e) = w.flush()
            {
                tracing::warn!("track writer: flush {name}: {e}");
            }
        }
        self.buffered = 0;
    }

    /// The job is done: say what the cap left out, and flush.
    fn end(&mut self) {
        if self.dropped > 0 {
            let reason = format!(
                "the track files reached {ENV_TRACK_MAX_MB} ({} bytes); later records were not kept",
                self.cap_bytes
            );
            let gap = GapRecord::new(now_ms(), self.dropped, reason);
            self.write(TrackFile::Metrics, &TrackLine::Gap(gap), true);
        }
        self.flush();
    }

    fn fail(&mut self, path: &Path, e: &std::io::Error) {
        tracing::warn!(
            "track writer: {}: {e}; nothing more is recorded for this job",
            path.display()
        );
        self.failed = true;
    }
}

/// Whether the job in `job_dir`, whose processes get `job_env`, is a run whose
/// parameters are recorded: not a preflight, and either a trial's job or a
/// launch the run ledger started.
fn is_run(job_dir: &Path, job_env: &[(String, String)]) -> bool {
    if env_value(job_env, blut_types::cookbook::ENV_SMOKE) == Some("1") {
        return false;
    }
    if job_dir
        .join(crate::exp::marker::TRIAL_MARKER_FILE)
        .is_file()
    {
        return true;
    }
    let Some(uid) = env_value(job_env, crate::run_facts::ENV_RUN_UID) else {
        return false;
    };
    let Ok(path) = crate::run_ledger::RunLedger::default_path() else {
        return false;
    };
    if !path.is_file() {
        return false;
    }
    crate::run_ledger::RunLedger::at(path)
        .read()
        .map(|read| {
            read.records.iter().any(|record| {
                matches!(record, crate::run_ledger::Record::RunStarted { .. })
                    && record.run_uid() == uid
            })
        })
        .unwrap_or(false)
}

/// Append a newline to `path` when it does not end in one.
fn end_torn_line(path: &Path) -> std::io::Result<()> {
    let mut file = match std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)
    {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::Start(len - 1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    if last[0] != b'\n' {
        file.write_all(b"\n")?;
    }
    Ok(())
}

/// The `seq` of the last metric point in `path`, read from its end.
fn last_seq(path: &Path) -> Option<u64> {
    let mut file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut window: u64 = 64 * 1024;
    loop {
        let start = len.saturating_sub(window);
        file.seek(SeekFrom::Start(start)).ok()?;
        let mut tail = Vec::new();
        file.read_to_end(&mut tail).ok()?;
        // A window that starts mid-file starts mid-line: skip to the first
        // whole line.
        let body = if start > 0 {
            let at = tail
                .iter()
                .position(|b| *b == b'\n')
                .map_or(tail.len(), |i| i + 1);
            &tail[at..]
        } else {
            &tail[..]
        };
        let found = body
            .split(|b| *b == b'\n')
            .rev()
            .filter_map(|line| serde_json::from_slice::<TrackLine>(line).ok())
            .find_map(|record| match record {
                TrackLine::Metric(point) => Some(point.seq),
                _ => None,
            });
        if found.is_some() || start == 0 {
            return found;
        }
        window = window.saturating_mul(4);
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ── readers ─────────────────────────────────────────────────────────

/// Every record in the track files of `job_dir`: `metrics.jsonl`, then
/// `params.jsonl`, each in file order. Lines that do not read are skipped.
pub(crate) fn read_records(job_dir: &Path) -> Vec<TrackLine> {
    let dir = job_dir.join(TRACK_DIR);
    let mut records = Vec::new();
    for name in [METRICS_FILE, PARAMS_FILE] {
        let Ok(body) = std::fs::read(dir.join(name)) else {
            continue;
        };
        records.extend(
            body.split(|b| *b == b'\n')
                .filter(|line| !line.is_empty())
                .filter_map(|line| serde_json::from_slice::<TrackLine>(line).ok()),
        );
    }
    records
}

/// The last value of each metric the trainer of `job_dir` summed up its run
/// with. Finite numbers only: a name whose last value is not finite is left
/// out.
pub(crate) fn summary_values(job_dir: &Path) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for record in read_records(job_dir) {
        if let TrackLine::Summary(summary) = record {
            for (name, value) in summary.values {
                match value.finite() {
                    Some(x) => out.insert(name, x),
                    None => out.remove(&name),
                };
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::track::MetricPoint;
    use tokio::sync::broadcast;

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    fn records(dir: &Path, name: &str) -> Vec<TrackLine> {
        std::fs::read_to_string(dir.join(TRACK_DIR).join(name))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    }

    fn points(dir: &Path) -> Vec<MetricPoint> {
        records(dir, METRICS_FILE)
            .into_iter()
            .filter_map(|r| match r {
                TrackLine::Metric(p) => Some(p),
                _ => None,
            })
            .collect()
    }

    fn sink(
        dir: &Path,
        job_env: &[(String, String)],
        status: broadcast::Sender<StageEvent>,
    ) -> MetricSink {
        node_sink(dir, job_env, 0, "command", &dir.join("run"), status)
    }

    /// Lossless: 200k metric lines through a capacity-16 broadcast that
    /// nobody drains. The broadcast lags; the track file has every point.
    #[test]
    fn every_point_is_kept_while_the_broadcast_lags() {
        let dir = tempfile::tempdir().unwrap();
        let (tx, mut rx) = broadcast::channel(16);
        start_job(dir.path(), &[], Vec::new());
        let sink = sink(dir.path(), &[], tx);
        const N: u64 = 200_000;
        for i in 0..N {
            let fed = sink.feed_line(&format!("BLUT_METRIC {{\"step\":{i},\"loss\":0.5}}"));
            assert_eq!(fed, Fed::Consumed);
        }
        finish_job(dir.path());
        assert!(
            matches!(
                rx.try_recv(),
                Err(broadcast::error::TryRecvError::Lagged(n)) if n > 0
            ),
            "the broadcast lagged"
        );
        let points = points(dir.path());
        assert_eq!(points.len() as u64, N);
        assert!(points.windows(2).all(|w| w[1].seq == w[0].seq + 1));
        assert_eq!(points[0].seq, 0);
        assert_eq!(points.last().unwrap().step, Some(N as i64 - 1));
    }

    /// The same through the job's real status hub and writer: status.jsonl
    /// records a `StepGap`, and the track file still has every point.
    #[test]
    fn status_jsonl_shows_a_gap_and_the_track_file_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        const N: u64 = 50_000;
        rt.block_on(async {
            let (hub, lifecycle) = crate::framework::status::StatusHub::new();
            let writer =
                crate::framework::status::spawn_status_writer_checked(&hub, lifecycle, dir.path())
                    .unwrap();
            start_job(dir.path(), &[], Vec::new());
            let sink = sink(dir.path(), &[], hub.broadcast_sender());
            // No await between the lines: the status writer cannot drain the
            // broadcast while they are fed, as a busy runtime would not.
            for i in 0..N {
                sink.feed_line(&format!("BLUT_METRIC {{\"step\":{i},\"loss\":0.25}}"));
            }
            drop(sink);
            drop(hub);
            writer.await.unwrap().unwrap();
        });
        finish_job(dir.path());
        let status = std::fs::read_to_string(dir.path().join("status.jsonl")).unwrap();
        assert!(
            status.lines().any(|l| l.contains("\"step_gap\"")),
            "status.jsonl has a StepGap"
        );
        let points = points(dir.path());
        assert_eq!(points.len() as u64, N);
        assert!(points.windows(2).all(|w| w[1].seq > w[0].seq));
    }

    #[test]
    fn a_resumed_job_continues_seq_and_stamps_its_attempt() {
        let dir = tempfile::tempdir().unwrap();
        let track = dir.path().join(TRACK_DIR);
        std::fs::create_dir_all(&track).unwrap();
        let earlier = TrackLine::Metric(
            MetricPoint::new(41, 1, 0, "command", blut_types::track::MetricSource::Metric)
                .with_values(BTreeMap::from([(
                    "loss".to_string(),
                    blut_types::track::MetricValue::new(1.0),
                )])),
        );
        let mut body = serde_json::to_string(&earlier).unwrap();
        body.push('\n');
        // A torn last line from a crash is skipped and ended.
        body.push_str("{\"kind\":\"metric\",\"seq\":99");
        std::fs::write(track.join(METRICS_FILE), body).unwrap();

        let job_env = env(&[("BLUT_RUN_UID", "job~a2"), ("BLUT_JOB_ID", "job")]);
        start_job(dir.path(), &job_env, Vec::new());
        let (tx, _rx) = broadcast::channel(16);
        sink(dir.path(), &job_env, tx).feed_line("BLUT_METRIC {\"step\":7,\"loss\":0.1}");
        finish_job(dir.path());
        let body = std::fs::read_to_string(track.join(METRICS_FILE)).unwrap();
        assert_eq!(body.lines().count(), 3, "the torn line was ended: {body}");
        let points = points(dir.path());
        assert_eq!(points.len(), 2);
        let last = points.last().unwrap();
        assert_eq!(last.seq, 42);
        assert_eq!(last.attempt, Some(2));
    }

    #[test]
    fn a_tiny_cap_writes_one_gap_line() {
        let dir = tempfile::tempdir().unwrap();
        start_job_capped(dir.path(), &[], Vec::new(), 300);
        let (tx, _rx) = broadcast::channel(16);
        let sink = sink(dir.path(), &[], tx);
        for i in 0..50 {
            sink.feed_line(&format!("BLUT_METRIC {{\"step\":{i},\"loss\":0.5}}"));
        }
        finish_job(dir.path());
        let all = records(dir.path(), METRICS_FILE);
        let gaps: Vec<&GapRecord> = all
            .iter()
            .filter_map(|r| match r {
                TrackLine::Gap(g) => Some(g),
                _ => None,
            })
            .collect();
        assert_eq!(gaps.len(), 1, "{all:?}");
        assert!(matches!(all.last(), Some(TrackLine::Gap(_))));
        let kept = all.len() as u64 - 1;
        assert!(kept >= 1, "points under the cap are kept");
        assert_eq!(gaps[0].dropped + kept, 50);
    }

    #[test]
    fn output_without_track_lines_creates_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let params = engine_params(
            "r",
            "batch",
            [(0, "command", &serde_json::json!({"argv": ["true"]}))],
        );
        std::fs::write(dir.path().join(crate::exp::marker::TRIAL_MARKER_FILE), "{}").unwrap();
        start_job(dir.path(), &[], params);
        let (tx, mut rx) = broadcast::channel(64);
        let sink = sink(dir.path(), &[], tx);
        assert_eq!(sink.feed_line("hello"), Fed::Passthrough);
        assert_eq!(sink.feed_line("BLUT_CONTRACT 1"), Fed::Passthrough);
        assert_eq!(sink.feed_line("BLUT_METRIC {not json"), Fed::Passthrough);
        assert_eq!(sink.feed_line("BLUT_METRIC {\"step\":3}"), Fed::Consumed);
        assert!(matches!(
            sink.feed_line("BLUT_ERROR {\"message\":\"boom\"}"),
            Fed::Error(_)
        ));
        assert_eq!(
            sink.feed_line(" 42%|████      | 42/100 [00:05<00:07, 8.40it/s]\r"),
            Fed::Consumed
        );
        finish_job(dir.path());
        assert!(!dir.path().join(TRACK_DIR).exists());
        // The value-less metric line still went out as a step, and the bar.
        let mut steps = Vec::new();
        while let Ok(StageEvent::StageStep { update, .. }) = rx.try_recv() {
            steps.push(update);
        }
        assert_eq!(
            steps,
            vec![
                serde_json::json!({"step": 3}),
                serde_json::json!({"step": 42, "total": 100}),
            ]
        );
    }

    #[test]
    fn a_progress_bar_goes_out_at_most_once_a_second() {
        let dir = tempfile::tempdir().unwrap();
        let (tx, mut rx) = broadcast::channel(4096);
        let sink = sink(dir.path(), &[], tx);
        let start = Instant::now();
        for i in 1..=1000 {
            sink.feed_line(&format!("{i}/1000 [00:01<00:00]"));
        }
        let elapsed = start.elapsed();
        let mut steps = 0;
        while rx.try_recv().is_ok() {
            steps += 1;
        }
        let bound = elapsed.as_secs() + 1;
        assert!(
            steps >= 1 && steps as u64 <= bound,
            "{steps} steps in {elapsed:?}"
        );
    }

    #[test]
    fn a_status_line_is_a_step_a_point_and_returned() {
        let dir = tempfile::tempdir().unwrap();
        start_job(dir.path(), &[], Vec::new());
        let (tx, mut rx) = broadcast::channel(16);
        let sink = sink(dir.path(), &[], tx);
        let line = r#"{"kind":"step","step":5,"total":10,"loss":NaN,"lr":0.1,"vram_mb":3}"#;
        let fed = sink.feed_line(line);
        let Fed::Status(update) = fed else {
            panic!("{fed:?}")
        };
        assert_eq!(update["loss"], "nan");
        assert!(matches!(
            rx.try_recv(),
            Ok(StageEvent::StageStep { node_idx: 0, .. })
        ));
        finish_job(dir.path());
        let points = points(dir.path());
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].step, Some(5));
        assert_eq!(points[0].total, Some(10));
        assert!(!points[0].values.contains_key("total"));
    }

    #[test]
    fn summary_values_keep_the_last_finite_value() {
        let dir = tempfile::tempdir().unwrap();
        start_job(dir.path(), &[], Vec::new());
        let (tx, _rx) = broadcast::channel(16);
        let sink = sink(dir.path(), &[], tx);
        sink.feed_line(r#"BLUT_SUMMARY {"best":0.5,"final":1.0}"#);
        sink.feed_line(r#"BLUT_SUMMARY {"best":0.9,"final":NaN,"loss":Infinity}"#);
        finish_job(dir.path());
        assert_eq!(
            summary_values(dir.path()),
            BTreeMap::from([("best".to_string(), 0.9)])
        );
    }

    #[test]
    fn engine_params_never_hold_variables() {
        let command = serde_json::json!({
            "node_id": "a",
            "argv": ["train", "--lr", "0.1"],
            "cwd": "/work",
            "env": {"API_TOKEN": "s3cr3t-sentinel"},
            "env_pass": ["HOME"],
            "nested": {"depth": 2, "empty": {}},
        });
        let node = serde_json::json!({
            "v": 1, "id": "cb/train", "code": "code-1", "env": "env-1",
            "run": ["python", "train.py"], "args": {"lr": 0.01, "model": {"width": 8}},
            "env_pass": ["WANDB_API_KEY"], "seed": 3,
        });
        let records = engine_params(
            "plan-a",
            "batch",
            [(0, "command", &command), (1, "node", &node)],
        );
        assert_eq!(records.len(), 2);
        let keys = |r: &ParamRecord| r.params.keys().cloned().collect::<Vec<_>>();
        assert_eq!(
            keys(&records[0]),
            [
                "blut.class",
                "blut.recipe",
                "command.argv",
                "command.cwd",
                "command.nested.depth",
                "command.node_id",
            ]
        );
        assert_eq!(
            keys(&records[1]),
            [
                "blut.class",
                "blut.recipe",
                "node.args.lr",
                "node.args.model.width",
                "node.code",
                "node.env",
            ]
        );
        assert_eq!(records[0].node_idx, Some(0));
        assert_eq!(records[1].stage.as_deref(), Some("node"));
        assert_eq!(records[0].origin, ParamOrigin::Engine);
        let text = serde_json::to_string(&records).unwrap();
        assert!(!text.contains("s3cr3t-sentinel") && !text.contains("HOME"));
    }

    /// Engine params are written for a trial's job, not for a smoke run, and
    /// never without a track line.
    #[test]
    fn engine_params_are_written_for_runs_only() {
        let args = serde_json::json!({"argv": ["true"]});
        let run = |job_env: &[(String, String)], trial: bool| {
            let dir = tempfile::tempdir().unwrap();
            if trial {
                std::fs::write(dir.path().join(crate::exp::marker::TRIAL_MARKER_FILE), "{}")
                    .unwrap();
            }
            let params = engine_params("r", "batch", [(0, "command", &args)]);
            start_job(dir.path(), job_env, params);
            let (tx, _rx) = broadcast::channel(16);
            sink(dir.path(), job_env, tx).feed_line(r#"BLUT_PARAMS {"lr":0.1}"#);
            finish_job(dir.path());
            records(dir.path(), PARAMS_FILE)
                .into_iter()
                .filter_map(|r| match r {
                    TrackLine::Params(p) => Some(p.origin),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&[], true), [ParamOrigin::Engine, ParamOrigin::Trainer]);
        assert_eq!(
            run(&env(&[("BLUT_SMOKE", "1")]), true),
            [ParamOrigin::Trainer]
        );
        assert_eq!(run(&[], false), [ParamOrigin::Trainer]);
    }

    #[test]
    fn the_node_env_names_the_node_and_wins() {
        let dir = tempfile::tempdir().unwrap();
        let job_env = env(&[("BLUT_RUN_UID", "j"), ("BLUT_TRACK", "0")]);
        let (tx, _rx) = broadcast::channel(16);
        let sink = node_sink(dir.path(), &job_env, 3, "train", Path::new("/r/3"), tx);
        let got: BTreeMap<&str, &str> = sink
            .run_env()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        assert_eq!(
            got,
            BTreeMap::from([
                ("BLUT_NODE_IDX", "3"),
                ("BLUT_RUN_DIR", "/r/3"),
                ("BLUT_RUN_UID", "j"),
                ("BLUT_STAGE_NAME", "train"),
                ("BLUT_TRACK", "1"),
            ])
        );
        // No writer was started for this job: lines are not recorded.
        sink.feed_line("BLUT_METRIC {\"loss\":1}");
        assert!(!dir.path().join(TRACK_DIR).exists());
    }
}
