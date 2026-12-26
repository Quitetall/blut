// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! blut-metrics (ADR 0097) — the telemetry sidecar's pure core.
//!
//! Ingests the engine's `status.jsonl` telemetry records ([`blut_types::telemetry`]),
//! aggregates them, and renders an OpenMetrics scrape body; separately it
//! reconstructs spans for an OTLP forwarder. Everything here is I/O-free and
//! synchronous so it is testable without a socket — the binary owns the
//! listener and the collector connection, which is the whole reason this code
//! lives outside the engine (ADR 0034/0083).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use blut_types::cloud::{Ident, Name, Vocabulary};
use blut_types::telemetry::{Label, SpanContext, SpanStatus, TelemetryRecord};
use blut_types::trust::SidecarJob;

/// Histogram bucket upper bounds in seconds. Fixed rather than configurable:
/// a scrape endpoint whose buckets change between restarts produces
/// un-comparable time series, which is worse than imperfect resolution.
pub const DURATION_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0, 1800.0,
];

/// Identity of one time series: metric name plus its sorted label set.
/// Labels are sorted so two records with the same labels in a different order
/// land on the SAME series instead of silently forking one metric into two.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SeriesKey {
    name: String,
    labels: Vec<(String, String)>,
}

impl SeriesKey {
    fn new(name: &str, labels: &[Label]) -> Self {
        let mut labels: Vec<(String, String)> = labels
            .iter()
            .map(|l| (l.name.clone(), l.value.clone()))
            .collect();
        labels.sort();
        Self {
            name: name.to_string(),
            labels,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Histogram {
    /// Cumulative counts per `DURATION_BUCKETS` index.
    buckets: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Histogram {
    fn observe(&mut self, seconds: f64) {
        if self.buckets.is_empty() {
            self.buckets = vec![0; DURATION_BUCKETS.len()];
        }
        for (idx, bound) in DURATION_BUCKETS.iter().enumerate() {
            if seconds <= *bound {
                self.buckets[idx] += 1;
            }
        }
        self.sum += seconds;
        self.count += 1;
    }
}

/// A span reconstructed from a `SpanEnd` record.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub ctx: SpanContext,
    pub name: String,
    pub end_unix_nanos: u64,
    pub duration_nanos: u64,
    pub status: SpanStatus,
}

/// Aggregated telemetry state. Feed it lines; render a scrape body.
#[derive(Debug, Default)]
pub struct MetricStore {
    counters: BTreeMap<SeriesKey, u64>,
    gauges: BTreeMap<SeriesKey, f64>,
    histograms: BTreeMap<SeriesKey, Histogram>,
    spans: Vec<Span>,
    /// Lines that parsed as JSON but were not telemetry — the stream is shared
    /// with stage events, so this is expected traffic, not an error rate.
    skipped: u64,
}

impl MetricStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingest one `status.jsonl` line. Non-telemetry lines are counted and
    /// skipped: the sidecar tails a stream it shares with stage events, and a
    /// newer engine may emit variants this build does not know.
    pub fn ingest_line(&mut self, line: &str) {
        match TelemetryRecord::from_line(line) {
            Some(record) => self.ingest(record),
            None => self.skipped += 1,
        }
    }

    pub fn ingest(&mut self, record: TelemetryRecord) {
        match record {
            TelemetryRecord::Counter {
                name,
                value,
                labels,
            } => {
                let key = SeriesKey::new(name.as_str(), &labels);
                // Counters are CUMULATIVE: take the max so an out-of-order or
                // replayed line can never walk a counter backwards, which
                // Prometheus would read as a counter reset.
                let slot = self.counters.entry(key).or_insert(0);
                *slot = (*slot).max(value);
            }
            TelemetryRecord::Gauge {
                name,
                value,
                labels,
            } => {
                self.gauges
                    .insert(SeriesKey::new(name.as_str(), &labels), value);
            }
            TelemetryRecord::Duration {
                name,
                seconds,
                labels,
            } => {
                self.histograms
                    .entry(SeriesKey::new(name.as_str(), &labels))
                    .or_default()
                    .observe(seconds);
            }
            TelemetryRecord::SpanStart { .. } => {
                // A start alone carries no duration; SpanEnd is self-contained
                // (ADR 0097) so a tail beginning mid-stream still exports.
            }
            TelemetryRecord::SpanEnd {
                ctx,
                name,
                end_unix_nanos,
                duration_nanos,
                status,
            } => self.spans.push(Span {
                ctx,
                name,
                end_unix_nanos,
                duration_nanos,
                status,
            }),
            _ => self.skipped += 1,
        }
    }

    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Take the accumulated spans, leaving the store empty — the forwarder
    /// drains so a span is exported at most once.
    pub fn drain_spans(&mut self) -> Vec<Span> {
        std::mem::take(&mut self.spans)
    }

    /// Render an OpenMetrics exposition body.
    ///
    /// OpenMetrics requires the `# EOF` terminator and names a COUNTER family
    /// without its `_total` sample suffix, so `blut_x_total` is exposed as
    /// family `blut_x` with sample `blut_x_total`. Getting that wrong makes an
    /// otherwise-valid body rejected wholesale by a strict parser.
    pub fn render_openmetrics(&self) -> String {
        let mut out = String::new();
        for (key, value) in &self.counters {
            let family = key.name.strip_suffix("_total").unwrap_or(&key.name);
            out.push_str(&format!("# TYPE {family} counter\n"));
            out.push_str(&format!(
                "{}_total{} {}\n",
                family,
                render_labels(&key.labels),
                value
            ));
        }
        for (key, value) in &self.gauges {
            out.push_str(&format!("# TYPE {} gauge\n", key.name));
            out.push_str(&format!(
                "{}{} {}\n",
                key.name,
                render_labels(&key.labels),
                render_float(*value)
            ));
        }
        for (key, hist) in &self.histograms {
            out.push_str(&format!("# TYPE {} histogram\n", key.name));
            for (idx, bound) in DURATION_BUCKETS.iter().enumerate() {
                let count = hist.buckets.get(idx).copied().unwrap_or(0);
                out.push_str(&format!(
                    "{}_bucket{} {}\n",
                    key.name,
                    render_labels_with(&key.labels, Some(("le", &render_float(*bound)))),
                    count
                ));
            }
            // The +Inf bucket is MANDATORY and must equal the total count.
            out.push_str(&format!(
                "{}_bucket{} {}\n",
                key.name,
                render_labels_with(&key.labels, Some(("le", "+Inf"))),
                hist.count
            ));
            out.push_str(&format!(
                "{}_sum{} {}\n",
                key.name,
                render_labels(&key.labels),
                render_float(hist.sum)
            ));
            out.push_str(&format!(
                "{}_count{} {}\n",
                key.name,
                render_labels(&key.labels),
                hist.count
            ));
        }
        out.push_str("# EOF\n");
        out
    }
}

/// `record` as the scrape may show it of the admitted `job`, or `None`.
fn admit(record: TelemetryRecord, job: &SidecarJob, stages: &Stages) -> Option<TelemetryRecord> {
    use blut_types::cloud::Label as Word;
    let named =
        |name: &blut_types::telemetry::MetricName| Name::<Ident>::parse(name.as_str()).is_some();
    let labels = |labels: Vec<Label>| -> Option<Vec<Label>> {
        let stage = labels
            .iter()
            .filter(|label| label.name == "stage")
            .find_map(|label| Word::lookup(stages, &label.value));
        let mut out = vec![Label::new("job", job.id())?];
        if let Some(stage) = stage {
            out.push(Label::new("stage", stage.as_str())?);
        }
        Some(out)
    };
    match record {
        TelemetryRecord::Counter {
            name,
            value,
            labels: l,
        } if named(&name) => Some(TelemetryRecord::Counter {
            name,
            value,
            labels: labels(l)?,
        }),
        TelemetryRecord::Gauge {
            name,
            value,
            labels: l,
        } if named(&name) => Some(TelemetryRecord::Gauge {
            name,
            value,
            labels: labels(l)?,
        }),
        TelemetryRecord::Duration {
            name,
            seconds,
            labels: l,
        } if named(&name) => Some(TelemetryRecord::Duration {
            name,
            seconds,
            labels: labels(l)?,
        }),
        TelemetryRecord::SpanEnd {
            ctx,
            name,
            end_unix_nanos,
            duration_nanos,
            status,
        } if Word::lookup(stages, &name).is_some() => Some(TelemetryRecord::SpanEnd {
            ctx,
            name,
            end_unix_nanos,
            duration_nanos,
            status,
        }),
        _ => None,
    }
}

fn render_labels(labels: &[(String, String)]) -> String {
    render_labels_with(labels, None)
}

fn render_labels_with(labels: &[(String, String)], extra: Option<(&str, &str)>) -> String {
    if labels.is_empty() && extra.is_none() {
        return String::new();
    }
    let mut parts: Vec<String> = labels
        .iter()
        .map(|(n, v)| format!("{n}=\"{}\"", escape_label_value(v)))
        .collect();
    if let Some((n, v)) = extra {
        parts.push(format!("{n}=\"{}\"", escape_label_value(v)));
    }
    format!("{{{}}}", parts.join(","))
}

/// Escape per the exposition format: backslash, double-quote, and newline.
/// Unescaped, a label value containing `"` would terminate the value early and
/// corrupt every following sample in the body.
fn escape_label_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

/// Format a float the way the exposition format expects, including the special
/// values (`+Inf` / `-Inf` / `NaN`) that a plain `{}` would render wrongly.
fn render_float(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "+Inf".to_string()
        } else {
            "-Inf".to_string()
        }
    } else {
        format!("{value}")
    }
}

/// The stages the operator names (`--stage`): the vocabulary of the `stage`
/// label.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stages(BTreeSet<String>);

impl Stages {
    /// The vocabulary of `stages`.
    pub fn new<I: IntoIterator<Item = String>>(stages: I) -> Self {
        Self(stages.into_iter().collect())
    }
}

impl Vocabulary for Stages {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

/// The engine's data directory, which holds the sweep's
/// `custody-validated.json`, by the engine's `blut::paths::data_dir` rule
/// (as blut-notify and blut-track read it): `$BLUT_TRAIN_DATA_DIR` (or
/// `$LAMU_TRAIN_DATA_DIR`) when it is set, else
/// `<data_local>/blut/train-data`, or the pre-0.4
/// `<data_local>/lamu/train-data` while only that exists. `None` when there
/// is neither a variable nor a `data_local`.
pub fn data_dir_from(
    env: &dyn Fn(&str) -> Option<std::ffi::OsString>,
    data_local: Option<PathBuf>,
) -> Option<PathBuf> {
    let own = env("BLUT_TRAIN_DATA_DIR");
    if own.as_ref().is_some_and(|v| !v.is_empty()) {
        return own.map(PathBuf::from);
    }
    if let Some(dir) = env("LAMU_TRAIN_DATA_DIR").or(own) {
        return Some(PathBuf::from(dir));
    }
    let base = data_local?;
    let (new, legacy) = (base.join("blut/train-data"), base.join("lamu/train-data"));
    let exists = |path: &Path| std::fs::symlink_metadata(path).is_ok();
    Some(if !exists(&new) && exists(&legacy) {
        legacy
    } else {
        new
    })
}

/// The job whose `status.jsonl` is at `status`, when
/// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record)
/// admits it (docs/EXPORT_BOUNDARY.md §9), with the sweep's validation in
/// `data_dir`.
pub fn status_job(status: &Path, data_dir: &Path) -> Option<SidecarJob> {
    custody::of_job(status.parent()?, data_dir).job().cloned()
}

/// What one scrape pass read: the telemetry each admitted job's status file
/// holds, as the scrape may show it. It is shown only through
/// [`Pass::store`], which judges each job again (EMIT-S6): a job revoked
/// after the pass read it is not shown, however long the next pass takes.
#[derive(Clone, Debug, Default)]
pub struct Pass {
    data_dir: PathBuf,
    jobs: Vec<Scraped>,
}

/// One admitted job's telemetry in a [`Pass`].
#[derive(Clone, Debug)]
struct Scraped {
    dir: PathBuf,
    job: SidecarJob,
    records: Vec<TelemetryRecord>,
    skipped: u64,
}

impl Pass {
    /// A store of the telemetry of every job of the pass that
    /// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record)
    /// admits now, as the same job.
    pub fn store(&self) -> MetricStore {
        let mut store = MetricStore::new();
        for scraped in &self.jobs {
            let now = custody::of_job(&scraped.dir, &self.data_dir);
            if now.job() != Some(&scraped.job) {
                continue;
            }
            store.skipped += scraped.skipped;
            for record in &scraped.records {
                store.ingest(record.clone());
            }
        }
        store
    }

    /// [`Self::store`]'s OpenMetrics body.
    pub fn render_openmetrics(&self) -> String {
        self.store().render_openmetrics()
    }

    /// [`Self::store`]'s spans.
    pub fn spans(&self) -> Vec<Span> {
        self.store().spans
    }
}

/// What the scrape endpoint serves.
pub trait Exposition: Send + 'static {
    /// The OpenMetrics body, as of now.
    fn render_openmetrics(&self) -> String;
}

impl Exposition for MetricStore {
    fn render_openmetrics(&self) -> String {
        MetricStore::render_openmetrics(self)
    }
}

impl Exposition for Pass {
    fn render_openmetrics(&self) -> String {
        Pass::render_openmetrics(self)
    }
}

/// `line` of the admitted `job` as the scrape may show it
/// (docs/EXPORT_BOUNDARY.md §8): a series keeps only the `job` label and,
/// when its value is one of `stages`, the `stage` label, and is skipped when
/// its name is not a `Name`; a span is skipped unless its name is one of
/// `stages`; a restricted line is skipped. `None` when it is skipped.
fn admitted_record(job: &SidecarJob, stages: &Stages, line: &str) -> Option<TelemetryRecord> {
    line_exportable(line)
        .then(|| TelemetryRecord::from_line(line))
        .flatten()
        .and_then(|record| admit(record, job, stages))
}

/// One scrape pass: the telemetry of each status file whose job is admitted
/// (docs/EXPORT_BOUNDARY.md §8). The job is judged after its status file is
/// read, so a job revoked while the pass reads it is not scraped, and again
/// whenever the pass is shown ([`Pass::store`]). A series is labelled with
/// the job, and with its stage when the stage is one of `stages`; every
/// other label is dropped, and so is a series whose name is not a `Name`, a
/// span whose name is not a stage, and a restricted line. A job held while
/// the validation is stale, or does not cover it, runs `sweeper`, when it is
/// due, and is judged again after it.
pub fn scrape_pass(
    statuses: &[PathBuf],
    data_dir: &Path,
    stages: &Stages,
    sweeper: Option<&mut custody::Sweeper>,
) -> Pass {
    scrape_with(statuses, data_dir, stages, sweeper, &mut |status| {
        std::fs::read_to_string(status).ok()
    })
}

/// [`scrape_pass`], reading each status file with `read`.
fn scrape_with(
    statuses: &[PathBuf],
    data_dir: &Path,
    stages: &Stages,
    mut sweeper: Option<&mut custody::Sweeper>,
    read: &mut dyn FnMut(&Path) -> Option<String>,
) -> Pass {
    let mut pass = Pass {
        data_dir: data_dir.to_path_buf(),
        jobs: Vec::new(),
    };
    for status in statuses {
        let Some(text) = read(status) else {
            continue;
        };
        let record = status.parent().map(|dir| custody::of_job(dir, data_dir));
        let mut job = record.as_ref().and_then(|record| record.job().cloned());
        if job.is_none()
            && (record
                .as_ref()
                .is_some_and(blut_types::trust::RecordCustody::awaits_sweep)
                || !custody::validation_fresh(data_dir))
            && sweeper
                .as_deref_mut()
                .is_some_and(|sweeper| sweeper.run(Instant::now()))
        {
            job = status_job(status, data_dir);
        }
        let (Some(job), Some(dir)) = (job, status.parent()) else {
            continue;
        };
        let mut scraped = Scraped {
            dir: dir.to_path_buf(),
            job,
            records: Vec::new(),
            skipped: 0,
        };
        for line in text.lines() {
            match admitted_record(&scraped.job, stages, line) {
                Some(record) => scraped.records.push(record),
                None => scraped.skipped += 1,
            }
        }
        pass.jobs.push(scraped);
    }
    pass
}

/// How the sidecar reads a job's custody: by
/// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record) over
/// its v2 record, its log, its tenant marker and the sweep's
/// `custody-validated.json`; and from a held job, `blut export sweep
/// --quick` at most once per interval (O14).
pub mod custody {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use blut_types::trust::{
        CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA, CustodyFile, CustodyValidated, FileRead,
        JobCustody, RecordCustody, StatIdentity, StatRead,
    };

    /// How long one `blut export sweep --quick` may run.
    pub const SWEEP_TIMEOUT: Duration = Duration::from_secs(30);

    /// The stat identity of `path` (following a link), as the sweep records
    /// it: device, inode, size and mtime in nanoseconds.
    pub fn stat(path: &Path) -> StatRead {
        match std::fs::metadata(path) {
            Ok(metadata) => identity(&metadata).map_or(StatRead::Unreadable, StatRead::Found),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => StatRead::Missing,
            Err(_) => StatRead::Unreadable,
        }
    }

    #[cfg(unix)]
    fn identity(metadata: &std::fs::Metadata) -> Option<StatIdentity> {
        use std::os::unix::fs::MetadataExt as _;
        Some(StatIdentity {
            dev: metadata.dev(),
            ino: metadata.ino(),
            size: metadata.len(),
            mtime_ns: metadata
                .mtime()
                .checked_mul(1_000_000_000)?
                .checked_add(metadata.mtime_nsec())?,
        })
    }

    /// No stat identity off unix: every validation is stale, so every job
    /// is held.
    #[cfg(not(unix))]
    fn identity(_: &std::fs::Metadata) -> Option<StatIdentity> {
        None
    }

    /// The custody of the job whose directory is `job_dir` (its name is the
    /// job id), with the validation in `data_dir`.
    pub fn of_job(job_dir: &Path, data_dir: &Path) -> RecordCustody {
        let job_id = job_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let mut read =
            |file: CustodyFile| FileRead::of(std::fs::read_to_string(file.path(job_dir, data_dir)));
        JobCustody::of_record(job_id, &mut read, &stat)
    }

    /// Whether `<data_dir>/custody-validated.json` reads, names a store file
    /// and still matches every file it names.
    pub fn validation_fresh(data_dir: &Path) -> bool {
        let Ok(text) = std::fs::read_to_string(data_dir.join(CUSTODY_VALIDATED)) else {
            return false;
        };
        let Ok(validated) = serde_json::from_str::<CustodyValidated>(&text) else {
            return false;
        };
        validated.schema == CUSTODY_VALIDATED_SCHEMA
            && !validated.files.is_empty()
            && validated
                .files
                .iter()
                .all(|file| match (stat(&file.path), file.stat) {
                    (StatRead::Found(now), Some(then)) => now == then,
                    // Missing or empty when validated (an empty `-wal`
                    // holds no frames).
                    (StatRead::Found(now), None) => now.size == 0,
                    (StatRead::Missing, None) => true,
                    _ => false,
                })
    }

    /// `<cli> export sweep --quick`, at most once per `interval` (O14). A
    /// sweep that cannot start, fails or is killed at its timeout is
    /// reported on stderr, and kept as [`Sweeper::last_failure`]: the jobs
    /// it would have validated stay held (R2.11).
    #[derive(Clone, Debug)]
    pub struct Sweeper {
        cli: PathBuf,
        interval: Duration,
        timeout: Duration,
        last: Option<Instant>,
        failure: Option<String>,
    }

    impl Sweeper {
        /// A sweeper that runs `cli` at most once per `interval`.
        pub fn new(cli: impl Into<PathBuf>, interval: Duration) -> Self {
            Self {
                cli: cli.into(),
                interval,
                timeout: SWEEP_TIMEOUT,
                last: None,
                failure: None,
            }
        }

        /// The same sweeper, waiting at most `timeout` for a sweep.
        pub fn timeout(mut self, timeout: Duration) -> Self {
            self.timeout = timeout;
            self
        }

        /// Whether a sweep may run at `now`.
        pub fn due(&self, now: Instant) -> bool {
            self.last
                .is_none_or(|last| now.saturating_duration_since(last) >= self.interval)
        }

        /// Why the last sweep did not complete: `None` when it did, or
        /// none ran.
        pub fn last_failure(&self) -> Option<&str> {
            self.failure.as_deref()
        }

        /// Whether the CLI runs `export sweep` at all (an older `blut` on
        /// the `PATH` has none): `<cli> export sweep --help` succeeds
        /// within the timeout. What to tell the owner when it does not.
        pub fn check(&self) -> Result<(), String> {
            match run(&self.cli, &["export", "sweep", "--help"], self.timeout) {
                Ok(()) => Ok(()),
                Err(error) => Err(format!(
                    "`{} export sweep` does not run ({error}): every job stays held from \
                     off-box sinks until a CLI that has it validates the stores (name one \
                     with the sidecar's CLI option)",
                    self.cli.display()
                )),
            }
        }

        /// Run the sweep when it is due at `now`, and wait for it at most
        /// the timeout ([`SWEEP_TIMEOUT`] unless set). Whether it ran.
        pub fn run(&mut self, now: Instant) -> bool {
            if !self.due(now) {
                return false;
            }
            self.last = Some(now);
            self.failure = run(&self.cli, &["export", "sweep", "--quick"], self.timeout).err();
            if let Some(failure) = &self.failure {
                eprintln!(
                    "custody: `{} export sweep --quick` {failure}; the held jobs stay held",
                    self.cli.display()
                );
            }
            true
        }
    }

    /// Run `cli args`, waiting at most `timeout`: why it did not succeed.
    /// Its stderr's last line says why it failed.
    fn run(cli: &Path, args: &[&str], timeout: Duration) -> Result<(), String> {
        use std::io::Read as _;
        let mut command = std::process::Command::new(cli);
        command
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());
        // ETXTBSY: a program just written (an update in progress) is
        // briefly busy; try a few times.
        let mut tries = 0;
        let mut child = loop {
            match command.spawn() {
                Ok(child) => break child,
                Err(error) if error.raw_os_error() == Some(26) && tries < 10 => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(error) => return Err(format!("could not start: {error}")),
            }
        };
        // Drained as it is written, so a chatty child cannot fill the pipe.
        let stderr = child.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut text = String::new();
                let _ = pipe.read_to_string(&mut text);
                text
            })
        });
        let last_line = |stderr: Option<std::thread::JoinHandle<String>>| {
            stderr
                .and_then(|reader| reader.join().ok())
                .and_then(|text| {
                    text.lines()
                        .rev()
                        .find(|l| !l.trim().is_empty())
                        .map(str::to_string)
                })
                .map(|line| line.chars().take(200).collect::<String>())
                .unwrap_or_default()
        };
        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) if status.success() => return Ok(()),
                Ok(Some(status)) => {
                    return Err(format!("failed ({status}): {}", last_line(stderr)));
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("was killed after {}s", timeout.as_secs_f32()));
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("could not be waited for: {error}"));
                }
            }
        }
    }
}

/// Whether one status line may be scraped off the box: the shared rule,
/// [`blut_types::trust::line_marked_restricted`], finds no mark on it or on
/// the update it forwards.
pub fn line_exportable(line: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
        return true; // not telemetry: the store skips it
    };
    !blut_types::trust::line_marked_restricted(&value)
}

/// The scrape router. Lives in the lib so the acceptance gate exercises the
/// REAL endpoint over a real socket — a gate that scrapes a stand-in proves
/// nothing about what an operator's Prometheus will receive.
pub fn router<S: Exposition>(store: std::sync::Arc<std::sync::Mutex<S>>) -> axum::Router {
    use axum::routing::get;
    axum::Router::new()
        .route("/metrics", get(scrape::<S>))
        .route("/healthz", get(|| async { "ok" }))
        .with_state(store)
}

/// OpenMetrics content type, exactly as a scraper negotiates it.
pub const OPENMETRICS_CONTENT_TYPE: &str =
    "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// The body, rendered as of the request: a [`Pass`] judges its jobs again,
/// which reads files, so it renders off the async workers.
async fn scrape<S: Exposition>(
    axum::extract::State(store): axum::extract::State<std::sync::Arc<std::sync::Mutex<S>>>,
) -> ([(&'static str, &'static str); 1], String) {
    let body = tokio::task::spawn_blocking(move || {
        store
            .lock()
            .map(|s| s.render_openmetrics())
            .unwrap_or_else(|_| "# EOF\n".to_string())
    })
    .await
    .unwrap_or_else(|_| "# EOF\n".to_string());
    ([("content-type", OPENMETRICS_CONTENT_TYPE)], body)
}

/// Where reconstructed spans go. A trait so the acceptance gate can capture
/// them without a collector, and so a collector outage can never reach back
/// into the engine's hot path.
pub trait SpanExporter {
    fn export(&mut self, spans: &[Span]) -> Result<usize, String>;
}

/// Test/inspection exporter that keeps everything handed to it.
#[derive(Debug, Default)]
pub struct CapturingExporter {
    pub exported: Vec<Span>,
}

impl SpanExporter for CapturingExporter {
    fn export(&mut self, spans: &[Span]) -> Result<usize, String> {
        self.exported.extend_from_slice(spans);
        Ok(spans.len())
    }
}

/// Render spans as an OTLP/JSON `ExportTraceServiceRequest` body. Kept
/// data-only (no HTTP here) so the payload shape is unit-testable and the
/// binary decides when and where to POST it.
pub fn otlp_json(spans: &[Span], service_name: &str) -> serde_json::Value {
    let otlp_spans: Vec<serde_json::Value> = spans
        .iter()
        .map(|s| {
            let mut span = serde_json::json!({
                "traceId": s.ctx.trace_id.as_str(),
                "spanId": s.ctx.span_id.as_str(),
                "name": s.name,
                "startTimeUnixNano": (s.end_unix_nanos.saturating_sub(s.duration_nanos)).to_string(),
                "endTimeUnixNano": s.end_unix_nanos.to_string(),
                // OTLP status codes: 0 unset, 1 ok, 2 error.
                "status": { "code": if s.status == SpanStatus::Error { 2 } else { 1 } },
            });
            if let Some(parent) = &s.ctx.parent_span_id {
                span["parentSpanId"] = serde_json::Value::String(parent.as_str().to_string());
            }
            span
        })
        .collect();
    serde_json::json!({
        "resourceSpans": [{
            "resource": { "attributes": [{
                "key": "service.name",
                "value": { "stringValue": service_name }
            }]},
            "scopeSpans": [{ "spans": otlp_spans }]
        }]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::telemetry::{MetricName, SpanId, TraceId};

    fn gauge(name: &str, value: f64) -> TelemetryRecord {
        TelemetryRecord::Gauge {
            name: MetricName::parse(name).unwrap(),
            value,
            labels: vec![],
        }
    }

    #[test]
    fn counters_never_walk_backwards() {
        let mut store = MetricStore::new();
        for value in [5_u64, 9, 7] {
            store.ingest(TelemetryRecord::Counter {
                name: MetricName::parse("blut_cache_hits_total").unwrap(),
                value,
                labels: vec![],
            });
        }
        // A replayed/out-of-order line must not look like a counter RESET.
        assert!(
            store
                .render_openmetrics()
                .contains("blut_cache_hits_total 9")
        );
    }

    #[test]
    fn label_order_does_not_fork_a_series() {
        let mut a = MetricStore::new();
        a.ingest(TelemetryRecord::Gauge {
            name: MetricName::parse("g").unwrap(),
            value: 1.0,
            labels: vec![Label::new("b", "2").unwrap(), Label::new("a", "1").unwrap()],
        });
        a.ingest(TelemetryRecord::Gauge {
            name: MetricName::parse("g").unwrap(),
            value: 2.0,
            labels: vec![Label::new("a", "1").unwrap(), Label::new("b", "2").unwrap()],
        });
        let body = a.render_openmetrics();
        assert_eq!(
            body.matches("# TYPE g gauge").count(),
            1,
            "one series: {body}"
        );
        assert!(body.contains(r#"g{a="1",b="2"} 2"#), "{body}");
    }

    #[test]
    fn counter_family_drops_the_total_suffix_for_openmetrics() {
        let mut store = MetricStore::new();
        store.ingest(TelemetryRecord::Counter {
            name: MetricName::parse("blut_runs_total").unwrap(),
            value: 3,
            labels: vec![],
        });
        let body = store.render_openmetrics();
        assert!(body.contains("# TYPE blut_runs counter"), "{body}");
        assert!(body.contains("blut_runs_total 3"), "{body}");
    }

    #[test]
    fn histogram_has_cumulative_buckets_and_a_mandatory_inf() {
        let mut store = MetricStore::new();
        for seconds in [0.002_f64, 0.2, 7.0] {
            store.ingest(TelemetryRecord::Duration {
                name: MetricName::parse("blut_stage_duration_seconds").unwrap(),
                seconds,
                labels: vec![],
            });
        }
        let body = store.render_openmetrics();
        assert!(
            body.contains(r#"blut_stage_duration_seconds_bucket{le="0.005"} 1"#),
            "{body}"
        );
        assert!(
            body.contains(r#"blut_stage_duration_seconds_bucket{le="0.5"} 2"#),
            "{body}"
        );
        assert!(
            body.contains(r#"blut_stage_duration_seconds_bucket{le="+Inf"} 3"#),
            "{body}"
        );
        assert!(
            body.contains("blut_stage_duration_seconds_count 3"),
            "{body}"
        );
    }

    #[test]
    fn label_values_are_escaped_so_one_value_cannot_corrupt_the_body() {
        let mut store = MetricStore::new();
        store.ingest(TelemetryRecord::Gauge {
            name: MetricName::parse("g").unwrap(),
            value: 1.0,
            labels: vec![Label::new("stage", "a\"b\\c\nd").unwrap()],
        });
        let body = store.render_openmetrics();
        assert!(body.contains(r#"g{stage="a\"b\\c\nd"} 1"#), "{body}");
        assert_eq!(body.lines().filter(|l| l.starts_with("g{")).count(), 1);
    }

    #[test]
    fn non_telemetry_lines_are_skipped_not_fatal() {
        let mut store = MetricStore::new();
        store.ingest_line(r#"{"kind":"stage_begin","node_idx":0,"stage_name":"t"}"#);
        store.ingest_line("garbage");
        store.ingest_line(&gauge("blut_ok", 1.0).to_line());
        assert_eq!(store.skipped(), 2);
        assert!(store.render_openmetrics().contains("blut_ok 1"));
    }

    #[test]
    fn otlp_payload_carries_the_parent_chain() {
        let root = SpanContext::root(
            TraceId::parse("4bf92f3577b34da6a3ce929d0e0e4736").unwrap(),
            SpanId::parse("00f067aa0ba902b7").unwrap(),
        );
        let child = root.child(SpanId::parse("1122334455667788").unwrap());
        let spans = vec![
            Span {
                ctx: root.clone(),
                name: "root".into(),
                end_unix_nanos: 1_000_000_000,
                duration_nanos: 500_000_000,
                status: SpanStatus::Ok,
            },
            Span {
                ctx: child,
                name: "child".into(),
                end_unix_nanos: 1_000_000_000,
                duration_nanos: 250_000_000,
                status: SpanStatus::Error,
            },
        ];
        let payload = otlp_json(&spans, "blut");
        let out = &payload["resourceSpans"][0]["scopeSpans"][0]["spans"];
        assert!(out[0].get("parentSpanId").is_none(), "root has no parent");
        assert_eq!(out[1]["parentSpanId"], "00f067aa0ba902b7");
        assert_eq!(out[1]["traceId"], out[0]["traceId"], "one trace");
        assert_eq!(out[1]["status"]["code"], 2, "error maps to OTLP 2");
        assert_eq!(out[0]["startTimeUnixNano"], "500000000");
    }

    #[test]
    fn drain_exports_each_span_at_most_once() {
        let mut store = MetricStore::new();
        store.ingest(TelemetryRecord::SpanEnd {
            ctx: SpanContext::root(
                TraceId::parse("4bf92f3577b34da6a3ce929d0e0e4736").unwrap(),
                SpanId::parse("00f067aa0ba902b7").unwrap(),
            ),
            name: "s".into(),
            end_unix_nanos: 1,
            duration_nanos: 1,
            status: SpanStatus::Ok,
        });
        let mut exporter = CapturingExporter::default();
        exporter.export(&store.drain_spans()).unwrap();
        exporter.export(&store.drain_spans()).unwrap();
        assert_eq!(exporter.exported.len(), 1, "no double export");
    }
}

#[cfg(test)]
mod custody_tests {
    use std::path::{Path, PathBuf};

    /// R2.11: the sidecar ran `blut export sweep --quick` with its stdout
    /// and stderr discarded and its exit ignored, so a CLI without the
    /// command (the `blut` on the `PATH` predates it), a sweep that failed
    /// and one killed at its timeout went unseen while every job stayed
    /// held. Each is reported, and kept as the last failure; a CLI without
    /// `export sweep` is found at startup.
    #[cfg(unix)]
    #[test]
    fn a_failed_sweep_is_reported_in_metrics() {
        use crate::custody::Sweeper;
        use std::os::unix::fs::PermissionsExt as _;
        use std::time::{Duration, Instant};
        let dir = tempfile::tempdir().unwrap();
        let script = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let old = script(
            "old-blut",
            "echo \"error: unrecognized subcommand 'export'\" >&2; exit 2",
        );
        let mut sweeper = Sweeper::new(&old, Duration::ZERO);
        assert!(sweeper.check().is_err());
        assert!(sweeper.run(Instant::now()));
        let failure = sweeper.last_failure().unwrap_or_default().to_string();
        assert!(failure.contains("unrecognized subcommand"), "{failure}");
        let slow = script("slow-blut", "exec sleep 5");
        let mut sweeper = Sweeper::new(&slow, Duration::ZERO).timeout(Duration::from_millis(200));
        assert!(sweeper.run(Instant::now()));
        let failure = sweeper.last_failure().unwrap_or_default().to_string();
        assert!(failure.contains("killed"), "{failure}");
        let mut sweeper = Sweeper::new(dir.path().join("absent"), Duration::ZERO);
        assert!(sweeper.check().is_err());
        assert!(sweeper.run(Instant::now()));
        let failure = sweeper.last_failure().unwrap_or_default().to_string();
        assert!(failure.contains("could not start"), "{failure}");
        let good = script("blut", "exit 0");
        let mut sweeper = Sweeper::new(&good, Duration::ZERO);
        assert!(sweeper.check().is_ok());
        assert!(sweeper.run(Instant::now()));
        assert_eq!(sweeper.last_failure(), None);
    }

    use blut_types::telemetry::TelemetryRecord;
    use blut_types::telemetry::{Label, MetricName, SpanContext, SpanId, SpanStatus, TraceId};
    use blut_types::trust::{
        CUSTODY_LOG, CUSTODY_MARKER, CUSTODY_RECORD, CUSTODY_SCHEMA_V2, CUSTODY_VALIDATED,
        CUSTODY_VALIDATED_SCHEMA, CUSTODY_WORD_V2, CustodyRecordV2, CustodyValidated,
        FileFingerprint, Grant, LaunchBase, LogEntry, Reason, ReasonCode, StatRead, StoreEpoch,
        TENANT_MARKER, VerdictWord,
    };

    use super::custody::Sweeper;
    use super::{Stages, scrape_pass};

    const JOB: &str = "20261224-120000-000000001";

    /// The engine's data and jobs directories, with the sweep's validation
    /// of one store file.
    struct World(tempfile::TempDir);

    impl World {
        fn new() -> Self {
            let w = Self(tempfile::tempdir().unwrap());
            std::fs::create_dir_all(w.data()).unwrap();
            std::fs::write(w.registry(), b"registry").unwrap();
            w.validate();
            w
        }

        fn data(&self) -> PathBuf {
            self.0.path().join("data")
        }

        fn registry(&self) -> PathBuf {
            self.data().join("datasets.db")
        }

        fn job(&self, job: &str) -> PathBuf {
            let dir = self.0.path().join("jobs").join(job);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn validate(&self) {
            let stat = |path: &Path| match super::custody::stat(path) {
                StatRead::Found(identity) => Some(identity),
                _ => None,
            };
            let wal = PathBuf::from(format!("{}-wal", self.registry().display()));
            // Every job there now: what a sweep that judged them covers.
            let mut jobs: Vec<String> = std::fs::read_dir(self.0.path().join("jobs"))
                .map(|entries| {
                    entries
                        .flatten()
                        .map(|entry| entry.file_name().to_string_lossy().into_owned())
                        .collect()
                })
                .unwrap_or_default();
            jobs.sort();
            let validated = CustodyValidated {
                schema: CUSTODY_VALIDATED_SCHEMA.into(),
                epochs: vec![StoreEpoch {
                    path: self.registry(),
                    epoch: 1,
                    generation: None,
                    history: None,
                }],
                files: vec![
                    FileFingerprint {
                        path: self.registry(),
                        stat: stat(&self.registry()),
                    },
                    FileFingerprint {
                        stat: stat(&wal),
                        path: wal,
                    },
                ],
                jobs,
                validated_unix: 1,
            };
            std::fs::write(
                self.data().join(CUSTODY_VALIDATED),
                serde_json::to_vec(&validated).unwrap(),
            )
            .unwrap();
        }

        /// Cover `job` in the validation, as a sweep that judged it would.
        fn cover(&self, job: &str) {
            let path = self.data().join(CUSTODY_VALIDATED);
            let Ok(text) = std::fs::read_to_string(&path) else {
                return;
            };
            let mut validated: CustodyValidated = serde_json::from_str(&text).unwrap();
            validated.jobs.push(job.to_string());
            validated.jobs.sort();
            validated.jobs.dedup();
            std::fs::write(&path, serde_json::to_vec(&validated).unwrap()).unwrap();
        }

        /// An Open v2 job of `research/dev`.
        fn open_job(&self, job: &str) -> PathBuf {
            let dir = self.job(job);
            let record = CustodyRecordV2 {
                schema: CUSTODY_SCHEMA_V2.into(),
                judge: 1,
                resolver: 1,
                job_id: job.into(),
                tenant: "research/dev".into(),
                minted_unix: 0,
                verdict: VerdictWord::Open,
                reasons: vec![],
                base: LaunchBase::default(),
                inputs_digest: "0".repeat(64),
                grants: vec![Grant::OwnJob],
                reads: vec![],
                restriction_epoch: 1,
            };
            std::fs::write(
                dir.join(CUSTODY_RECORD),
                serde_json::to_vec(&record).unwrap(),
            )
            .unwrap();
            std::fs::write(dir.join(TENANT_MARKER), "research/dev").unwrap();
            std::fs::write(dir.join(CUSTODY_MARKER), CUSTODY_WORD_V2).unwrap();
            self.cover(job);
            dir
        }

        /// `job`'s status file, holding a few telemetry lines.
        fn status(&self, job: &str) -> PathBuf {
            let gauge = |name: &str, labels: Vec<Label>| {
                TelemetryRecord::Gauge {
                    name: MetricName::parse(name).unwrap(),
                    value: 1.0,
                    labels,
                }
                .to_line()
            };
            let span = |name: &str| {
                TelemetryRecord::SpanEnd {
                    ctx: SpanContext::root(
                        TraceId::parse("4bf92f3577b34da6a3ce929d0e0e4736").unwrap(),
                        SpanId::parse("00f067aa0ba902b7").unwrap(),
                    ),
                    name: name.into(),
                    end_unix_nanos: 1,
                    duration_nanos: 1,
                    status: SpanStatus::Ok,
                }
                .to_line()
            };
            let label = |name: &str, value: &str| Label::new(name, value).unwrap();
            let mut restricted: serde_json::Value =
                serde_json::from_str(&gauge("blut_restricted", vec![])).unwrap();
            restricted["data_class"] = "restricted".into();
            let lines = [
                gauge(
                    "blut_stage_active",
                    vec![label("stage", "train"), label("host", "ward7")],
                ),
                gauge("blut_odd_stage", vec![label("stage", "patient_alice")]),
                gauge("blut_patient_20261224_loss", vec![]),
                restricted.to_string(),
                span("train"),
                span("/srv/clinical/ward7"),
            ];
            let path = self.job(job).join("status.jsonl");
            std::fs::write(&path, lines.join("\n")).unwrap();
            path
        }
    }

    fn stages() -> Stages {
        Stages::new(["train".to_string()])
    }

    /// E6, G8 for the scrape: each way the sidecar cannot be sure a job is
    /// open keeps its telemetry out of the scrape body.
    #[test]
    fn of_record_in_each_sidecar() {
        let legacy = "20261201-120000-000000001";
        let marked = |w: &World, job: &str, word: Option<&str>| {
            std::fs::write(w.job(job).join(TENANT_MARKER), "research/dev").unwrap();
            if let Some(word) = word {
                std::fs::write(w.job(job).join(CUSTODY_MARKER), word).unwrap();
            }
        };
        let revoked = LogEntry::Revoked {
            at_unix: 2,
            epoch: 2,
            reasons: vec![Reason {
                code: ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        };
        type Setup<'a> = Box<dyn Fn(&World) + 'a>;
        let cases: Vec<(&str, &str, Setup<'_>)> = vec![
            ("a missing record", JOB, Box::new(|w| marked(w, JOB, None))),
            (
                "a legacy job",
                legacy,
                Box::new(move |w| marked(w, legacy, Some("internal"))),
            ),
            (
                "the word internal without a v2 record",
                JOB,
                Box::new(|w| marked(w, JOB, Some("internal"))),
            ),
            (
                "a Revoked log",
                JOB,
                Box::new(move |w| {
                    w.open_job(JOB);
                    let line = format!("{}\n", serde_json::to_string(&revoked).unwrap());
                    std::fs::write(w.job(JOB).join(CUSTODY_LOG), line).unwrap();
                }),
            ),
            (
                "a stale custody-validated.json",
                JOB,
                Box::new(|w| {
                    w.open_job(JOB);
                    std::fs::write(w.registry(), b"registry, changed").unwrap();
                }),
            ),
            (
                "a missing custody-validated.json",
                JOB,
                Box::new(|w| {
                    w.open_job(JOB);
                    std::fs::remove_file(w.data().join(CUSTODY_VALIDATED)).unwrap();
                }),
            ),
            (
                "a registry -wal stat change",
                JOB,
                Box::new(|w| {
                    w.open_job(JOB);
                    std::fs::write(format!("{}-wal", w.registry().display()), b"wal").unwrap();
                }),
            ),
        ];
        for (case, job, setup) in cases {
            let w = World::new();
            setup(&w);
            let status = w.status(job);
            let body = scrape_pass(&[status], &w.data(), &stages(), None).render_openmetrics();
            assert_eq!(body, "# EOF\n", "{case}");
        }
    }

    /// Labels are the job, the stage when it is a named stage, and the
    /// metric `Name`; a restricted line and a span that is no stage are
    /// dropped.
    #[test]
    fn an_admitted_jobs_series_carry_only_job_stage_and_name() {
        let w = World::new();
        w.open_job(JOB);
        let status = w.status(JOB);
        let store = scrape_pass(&[status], &w.data(), &stages(), None);
        let body = store.render_openmetrics();
        assert_eq!(
            body,
            format!(
                "# TYPE blut_odd_stage gauge\nblut_odd_stage{{job=\"{JOB}\"}} 1\n\
                 # TYPE blut_stage_active gauge\n\
                 blut_stage_active{{job=\"{JOB}\",stage=\"train\"}} 1\n# EOF\n"
            )
        );
        assert_eq!(
            store
                .spans()
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>(),
            ["train"]
        );
    }

    /// O14 for the scrape: a held job while the validation is stale runs
    /// `blut export sweep --quick` at most once per interval.
    #[cfg(unix)]
    #[test]
    fn a_held_sidecar_runs_sweep_quick_at_most_once_per_interval() {
        use std::os::unix::fs::PermissionsExt as _;
        let w = World::new();
        w.open_job(JOB);
        std::fs::write(w.registry(), b"registry, changed").unwrap();
        let status = w.status(JOB);
        let calls = w.0.path().join("calls");
        let cli = w.0.path().join("blut");
        std::fs::write(
            &cli,
            format!("#!/bin/sh\necho \"$@\" >> '{}'\n", calls.display()),
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut sweeper = Sweeper::new(&cli, std::time::Duration::from_secs(3600));
        for _ in 0..3 {
            let store = scrape_pass(
                std::slice::from_ref(&status),
                &w.data(),
                &stages(),
                Some(&mut sweeper),
            );
            assert_eq!(store.render_openmetrics(), "# EOF\n");
        }
        assert_eq!(
            std::fs::read_to_string(&calls).unwrap(),
            "export sweep --quick\n"
        );
        w.validate();
        let store = scrape_pass(&[status], &w.data(), &stages(), Some(&mut sweeper));
        assert_ne!(store.render_openmetrics(), "# EOF\n");
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(), 1);
    }

    /// Without `--data-dir` or a variable, the sidecar reads the engine's
    /// default data directory, as blut-notify and blut-track do.
    #[test]
    fn the_data_dir_follows_the_engines_rule() {
        use std::ffi::OsString;
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| OsString::from(v))
            }
        };
        let td = tempfile::tempdir().unwrap();
        let local = td.path().to_path_buf();
        let of = |pairs, local: Option<PathBuf>| super::data_dir_from(&env(pairs), local);
        assert_eq!(
            of(&[("BLUT_TRAIN_DATA_DIR", "/a")], Some(local.clone())),
            Some(PathBuf::from("/a"))
        );
        assert_eq!(
            of(
                &[("BLUT_TRAIN_DATA_DIR", ""), ("LAMU_TRAIN_DATA_DIR", "/b")],
                None
            ),
            Some(PathBuf::from("/b"))
        );
        assert_eq!(
            of(&[], Some(local.clone())),
            Some(local.join("blut/train-data"))
        );
        std::fs::create_dir_all(local.join("lamu/train-data")).unwrap();
        assert_eq!(
            of(&[], Some(local.clone())),
            Some(local.join("lamu/train-data")),
            "the pre-0.4 directory while only it exists"
        );
        std::fs::create_dir_all(local.join("blut/train-data")).unwrap();
        assert_eq!(
            of(&[], Some(local.clone())),
            Some(local.join("blut/train-data"))
        );
        assert_eq!(of(&[], None), None);
    }

    /// AL-S2: the job is judged after its status file is read, so a job
    /// revoked while the pass reads it is not scraped.
    #[test]
    fn a_job_revoked_while_its_status_is_read_is_not_scraped() {
        let w = World::new();
        w.open_job(JOB);
        let status = w.status(JOB);
        let revoked = LogEntry::Revoked {
            at_unix: 2,
            epoch: 2,
            reasons: vec![Reason {
                code: ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        };
        let mut read = |path: &Path| {
            let text = std::fs::read_to_string(path).ok();
            let line = format!("{}\n", serde_json::to_string(&revoked).unwrap());
            std::fs::write(w.job(JOB).join(CUSTODY_LOG), line).unwrap();
            text
        };
        let store = super::scrape_with(
            std::slice::from_ref(&status),
            &w.data(),
            &stages(),
            None,
            &mut read,
        );
        assert_eq!(store.render_openmetrics(), "# EOF\n");
        // Unrevoked, the same pass scrapes it.
        std::fs::remove_file(w.job(JOB).join(CUSTODY_LOG)).unwrap();
        let store = scrape_pass(&[status], &w.data(), &stages(), None);
        assert_ne!(store.render_openmetrics(), "# EOF\n");
    }

    /// EMIT-S6: a pass is judged again when it is shown, so a job revoked
    /// after the pass read it is not served, however long the next pass
    /// takes; nor is a job whose custody now names another job.
    #[test]
    fn a_job_revoked_after_the_pass_is_not_served() {
        let w = World::new();
        w.open_job(JOB);
        let status = w.status(JOB);
        let pass = scrape_pass(std::slice::from_ref(&status), &w.data(), &stages(), None);
        assert_ne!(pass.render_openmetrics(), "# EOF\n");
        assert!(!pass.spans().is_empty());
        let revoked = LogEntry::Revoked {
            at_unix: 2,
            epoch: 2,
            reasons: vec![Reason {
                code: ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        };
        std::fs::write(
            w.job(JOB).join(CUSTODY_LOG),
            format!("{}\n", serde_json::to_string(&revoked).unwrap()),
        )
        .unwrap();
        assert_eq!(pass.render_openmetrics(), "# EOF\n");
        assert!(pass.spans().is_empty());
        // The endpoint serves the pass as of the request.
        let shared = std::sync::Arc::new(std::sync::Mutex::new(pass));
        let response = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let app = super::router(shared);
                tokio::spawn(async move {
                    let _ = axum::serve(listener, app).await;
                });
                let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
                sock.write_all(
                    b"GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
                let mut raw = String::new();
                sock.read_to_string(&mut raw).await.unwrap();
                raw
            });
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(response.ends_with("\r\n\r\n# EOF\n"), "{response}");
    }

    #[test]
    fn a_restricted_line_is_not_scraped() {
        assert!(super::line_exportable(r#"{"kind":"stage_step"}"#));
        assert!(super::line_exportable(r#"{"data_class":"Internal"}"#));
        assert!(!super::line_exportable(r#"{"data_class":"restricted"}"#));
        assert!(!super::line_exportable(r#"{"data_class":3}"#));
        // The shared rule: a mark on the update a stage_step forwards counts.
        assert!(!super::line_exportable(
            r#"{"kind":"stage_step","update":{"data_class":"restricted"}}"#
        ));
    }
}
