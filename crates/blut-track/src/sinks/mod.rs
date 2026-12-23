// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Sinks and the one custody chokepoint.
//!
//! Every [`Sink`] method takes a [`Cleared`], and only this module makes
//! one: in [`deliver_open`], [`deliver_floor`], [`deliver`] (a batch) and
//! [`deliver_status`]. An off-box sink is reached only for a run whose job
//! [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record)
//! admits, and gets only what the export boundary lets a tracker hold
//! (docs/EXPORT_BOUNDARY.md §8): a parameter whose key is a `Name` and whose
//! value is a number, a boolean or one of the job's recorded tokens; metrics
//! as a `Name` and a number; the job, recipe and tenant tags, and the
//! numbers of the mirror's own bookkeeping. A loopback sink gets everything.

pub mod bridge;
pub mod mlflow;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use blut_types::cloud::{Ident, Label, Name, Vocabulary};
use blut_types::trust::SidecarJob;
use serde::Deserialize;

use crate::config::SinkSpec;

/// The sink `spec` describes. `state_dir` is the sidecar's state directory;
/// a bridge sink keeps its run records and log under `<state_dir>/bridge/<name>`.
pub fn from_spec(spec: &SinkSpec, state_dir: &Path) -> Result<Box<dyn Sink>, String> {
    Ok(match spec {
        SinkSpec::Mlflow {
            name,
            url,
            token,
            experiment,
        } => Box::new(mlflow::MlflowSink::new(
            name.clone(),
            url,
            token.clone(),
            experiment.clone(),
        )?),
        SinkSpec::Wandb { .. } => Box::new(bridge::BridgeSink::new(bridge::BridgeSpec::of(
            spec, state_dir,
        )?)),
        SinkSpec::Trackio { .. } => Box::new(bridge::BridgeSink::new(bridge::BridgeSpec::of(
            spec, state_dir,
        )?)),
    })
}

/// Where a sink's bytes go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// This machine: a loopback address.
    Local,
    /// Anywhere else.
    OffBox,
}

/// Whether `url`'s host is a loopback address (`localhost`, `127.0.0.0/8`,
/// `::1`). Anything else, including a name that may resolve to loopback, is
/// off-box.
pub fn boundary_of(url: &str) -> Boundary {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or("");
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h)
    };
    let local = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    if local {
        Boundary::Local
    } else {
        Boundary::OffBox
    }
}

/// An owner-configured or recorded vocabulary: the recipes the routes
/// name, or a job's recorded tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words(BTreeSet<String>);

impl Words {
    /// The vocabulary of `words`.
    pub fn new<I: IntoIterator<Item = String>>(words: I) -> Self {
        Self(words.into_iter().collect())
    }
}

impl Vocabulary for Words {
    fn contains(&self, word: &str) -> bool {
        self.0.contains(word)
    }
}

/// The custody of one run (docs/EXPORT_BOUNDARY.md §9): its job, when
/// `of_record` admits it, the run's tenant is the job's and the run's root
/// uid is the job; the job's recorded tokens; and the recipes the routes
/// name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Custody {
    job: Option<SidecarJob>,
    tokens: Words,
    recipes: Words,
}

impl Custody {
    /// A run that may reach no off-box sink.
    pub fn held() -> Self {
        Self::default()
    }

    /// The custody of the run `root_run_uid` of the tenant written as
    /// `tenant` (empty is `default`), whose job directory is `job_dir`, with
    /// the sweep's validation in `data_dir`. `recipes` is the recipe
    /// vocabulary of the tag `blut.recipe`.
    pub fn of_run(
        root_run_uid: &str,
        tenant: &str,
        job_dir: &Path,
        data_dir: &Path,
        recipes: Words,
    ) -> Self {
        let tenant = if tenant.is_empty() { "default" } else { tenant };
        let job = custody::of_job(job_dir, data_dir)
            .job()
            .filter(|job| job.id() == root_run_uid && job.tenant().to_string() == tenant)
            .cloned();
        let tokens = if job.is_some() {
            recorded_tokens(job_dir)
        } else {
            Words::default()
        };
        Self {
            job,
            tokens,
            recipes,
        }
    }

    /// Whether this run may reach an off-box sink.
    pub fn allows_off_box(&self) -> bool {
        self.job.is_some()
    }

    /// What an off-box sink may be asked to open: the job's run, named and
    /// tagged by the job, with a project only when it is a `Name`.
    fn export_open(&self, request: &OpenRequest) -> Option<OpenRequest> {
        let job = self.job.as_ref()?;
        Some(OpenRequest {
            root_run_uid: job.id().to_string(),
            project: request
                .project
                .as_deref()
                .and_then(Name::<Ident>::parse)
                .map(|name| name.as_str().to_string()),
            run_name: job.id().to_string(),
            tags: self.export_tags(&request.tags),
            start_ms: request.start_ms,
            known_id: request.known_id.clone(),
        })
    }

    /// What an off-box sink may be sent of `batch` (`mlflow_params`).
    fn export_batch(&self, batch: &Batch) -> Batch {
        Batch {
            metrics: batch
                .metrics
                .iter()
                .filter(|metric| Name::<Ident>::parse(&metric.key).is_some())
                .cloned()
                .collect(),
            params: batch
                .params
                .iter()
                .filter_map(|(key, value)| {
                    let key = Name::<Ident>::parse(key)?;
                    let value = self.param_value(value)?;
                    Some((key.as_str().to_string(), value))
                })
                .collect(),
            tags: self.export_tags(&batch.tags),
        }
    }

    /// A parameter's value, when it may leave: a number, a boolean or one
    /// of the job's recorded tokens.
    fn param_value(&self, value: &str) -> Option<String> {
        let number = value.parse::<f64>().is_ok_and(f64::is_finite);
        if number || value == "true" || value == "false" {
            return Some(value.to_string());
        }
        Label::lookup(&self.tokens, value).map(|label| label.as_str().to_string())
    }

    /// The tags that may leave: the job (`blut.run_uid`), its tenant, its
    /// recipe as a label of the routes' recipes, and the mirror's numbers
    /// (`blut.seq`, `blut.attempt`, `blut.track.gap_dropped`).
    fn export_tags(&self, tags: &[(String, String)]) -> Vec<(String, String)> {
        let Some(job) = &self.job else {
            return Vec::new();
        };
        tags.iter()
            .filter(|(key, value)| match key.as_str() {
                mlflow::RUN_UID_TAG => value == job.id(),
                TENANT_TAG => *value == job.tenant().to_string(),
                RECIPE_TAG => Label::lookup(&self.recipes, value).is_some(),
                mlflow::SEQ_TAG | ATTEMPT_TAG | GAP_TAG => value.parse::<u64>().is_ok(),
                _ => false,
            })
            .cloned()
            .collect()
    }
}

/// The tag that holds the run's tenant.
pub const TENANT_TAG: &str = "blut.tenant";
/// The tag that holds the run's recipe.
pub const RECIPE_TAG: &str = "blut.recipe";
/// The tag that holds the latest attempt's number.
pub const ATTEMPT_TAG: &str = "blut.attempt";
/// The tag that holds how many points the trainer dropped.
pub const GAP_TAG: &str = "blut.track.gap_dropped";

/// The string values of the leaves the judge classed `token` in the job's
/// `custody-inputs.json` (§5.2, §7.2), read only when its bytes hash to its
/// record's `inputs_digest` and it is the record's job's. Anything else is
/// no token at all.
fn recorded_tokens(job_dir: &Path) -> Words {
    #[derive(Deserialize)]
    struct Inputs {
        schema: String,
        job_id: String,
        inputs: Vec<Input>,
        leaves: BTreeMap<String, serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Input {
        value: serde_json::Value,
    }
    use blut_types::trust::{
        CUSTODY_INPUTS, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_RECORD, CustodyRecordV2,
    };
    use sha2::Digest as _;
    let read = || -> Option<Words> {
        let record = std::fs::read_to_string(job_dir.join(CUSTODY_RECORD)).ok()?;
        let record = CustodyRecordV2::parse(&record).ok()?;
        let bytes = std::fs::read(job_dir.join(CUSTODY_INPUTS)).ok()?;
        if faster_hex::hex_string(&sha2::Sha256::digest(&bytes)) != record.inputs_digest {
            return None;
        }
        let inputs: Inputs = serde_json::from_slice(&bytes).ok()?;
        if inputs.schema != CUSTODY_INPUTS_SCHEMA_V2 || inputs.job_id != record.job_id {
            return None;
        }
        let tokens = inputs.leaves.iter().filter_map(|(key, class)| {
            if class.get("class")?.as_str()? != "token" {
                return None;
            }
            let rest = key.strip_prefix('/')?;
            let (index, pointer) = match rest.find('/') {
                Some(at) => rest.split_at(at),
                None => (rest, ""),
            };
            let value = inputs.inputs.get(index.parse::<usize>().ok()?)?;
            Some(value.value.pointer(pointer)?.as_str()?.to_string())
        });
        Some(Words::new(tokens))
    };
    read().unwrap_or_default()
}

/// How the sidecar reads a job's custody: by
/// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record) over
/// its v2 record, its log, its tenant marker and the sweep's
/// `custody-validated.json`; and from a held run, `blut export sweep
/// --quick` at most once per poll interval (O14).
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

    /// No stat identity off unix: every validation is stale, so every run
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
                    (StatRead::Missing, None) => true,
                    _ => false,
                })
    }

    /// `<cli> export sweep --quick`, at most once per `interval` (O14).
    #[derive(Clone, Debug)]
    pub struct Sweeper {
        cli: PathBuf,
        interval: Duration,
        last: Option<Instant>,
    }

    impl Sweeper {
        /// A sweeper that runs `cli` at most once per `interval`.
        pub fn new(cli: impl Into<PathBuf>, interval: Duration) -> Self {
            Self {
                cli: cli.into(),
                interval,
                last: None,
            }
        }

        /// Whether a sweep may run at `now`.
        pub fn due(&self, now: Instant) -> bool {
            self.last
                .is_none_or(|last| now.saturating_duration_since(last) >= self.interval)
        }

        /// Run the sweep when it is due at `now`, and wait for it at most
        /// [`SWEEP_TIMEOUT`]. Whether it ran.
        pub fn run(&mut self, now: Instant) -> bool {
            if !self.due(now) {
                return false;
            }
            self.last = Some(now);
            let mut command = std::process::Command::new(&self.cli);
            command
                .args(["export", "sweep", "--quick"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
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
                    Err(_) => return true,
                }
            };
            let deadline = Instant::now() + SWEEP_TIMEOUT;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => return true,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return true;
                    }
                }
            }
        }
    }
}

/// Proof that this module cleared a call. Only this module makes one.
pub struct Cleared {
    _private: (),
}

/// Why a delivery did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliverError {
    /// Custody refused it; the sink saw nothing.
    Refused,
    /// The sink failed. The text never holds run data.
    Sink(String),
}

impl std::fmt::Display for DeliverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused => f.write_str("custody: this run's data stays on this machine"),
            Self::Sink(message) => f.write_str(message),
        }
    }
}

/// Run `call` against `sink` only if `custody` lets the run reach it.
fn cleared<T>(
    sink: &mut dyn Sink,
    custody: &Custody,
    call: impl FnOnce(&mut dyn Sink, &Cleared) -> Result<T, String>,
) -> Result<T, DeliverError> {
    if sink.boundary() == Boundary::OffBox && !custody.allows_off_box() {
        return Err(DeliverError::Refused);
    }
    call(sink, &Cleared { _private: () }).map_err(DeliverError::Sink)
}

/// Open the run in `sink`: an off-box sink gets the request
/// [`Custody`] exports, a loopback sink the request as it is.
pub fn deliver_open(
    sink: &mut dyn Sink,
    custody: &Custody,
    request: &OpenRequest,
) -> Result<Opened, DeliverError> {
    let exported;
    let request = if sink.boundary() == Boundary::OffBox {
        exported = custody.export_open(request).ok_or(DeliverError::Refused)?;
        &exported
    } else {
        request
    };
    cleared(sink, custody, |s, c| s.open(c, request))
}

/// What run `external_id` of `sink` holds now.
pub fn deliver_floor(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
) -> Result<Floor, DeliverError> {
    cleared(sink, custody, |s, c| s.floor(c, external_id))
}

/// Send `batch` to run `external_id` of `sink`: an off-box sink gets what
/// [`Custody`] exports of it, and nothing when that is empty.
pub fn deliver(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
    batch: &Batch,
) -> Result<(), DeliverError> {
    let exported;
    let batch = if sink.boundary() == Boundary::OffBox {
        if !custody.allows_off_box() {
            return Err(DeliverError::Refused);
        }
        exported = custody.export_batch(batch);
        if exported.is_empty() {
            return Ok(());
        }
        &exported
    } else {
        batch
    };
    cleared(sink, custody, |s, c| s.send(c, external_id, batch))
}

/// Set the status of run `external_id` of `sink`.
pub fn deliver_status(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
    status: RunStatus,
    end_ms: Option<i64>,
) -> Result<(), DeliverError> {
    cleared(sink, custody, |s, c| {
        s.set_status(c, external_id, status, end_ms)
    })
}

/// How a tracker run ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// Running.
    Running,
    /// Ended well.
    Finished,
    /// Ended in failure (failed, diverged, out of memory).
    Failed,
    /// Killed.
    Killed,
}

impl RunStatus {
    /// From the run ledger's `outcome`.
    pub fn of_outcome(outcome: &str) -> Self {
        match outcome {
            "completed" => Self::Finished,
            "killed" => Self::Killed,
            _ => Self::Failed,
        }
    }
}

/// What a run is opened with.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenRequest {
    /// The root run uid: the tag a lost link is found by.
    pub root_run_uid: String,
    /// The tracker project or experiment it goes in, when set.
    pub project: Option<String>,
    /// The run's display name.
    pub run_name: String,
    /// The run's tags.
    pub tags: Vec<(String, String)>,
    /// When it started, Unix milliseconds.
    pub start_ms: i64,
    /// The tracker run id a link names, if any.
    pub known_id: Option<String>,
}

/// What the tracker already holds: where to resume.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Floor {
    /// The latest step per metric key.
    pub steps: BTreeMap<String, i64>,
    /// The param keys set.
    pub params: Vec<String>,
    /// The highest `seq` delivered, from the run's `blut.seq` tag.
    pub seq: Option<u64>,
}

/// An opened tracker run.
#[derive(Clone, Debug, PartialEq)]
pub struct Opened {
    /// Its id.
    pub external_id: String,
    /// The experiment or project id.
    pub container_id: String,
    /// Its page.
    pub url: Option<String>,
    /// What it holds.
    pub floor: Floor,
    /// Whether it was created now.
    pub created: bool,
}

/// One metric value.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricOut {
    /// The key.
    pub key: String,
    /// The value, finite.
    pub value: f64,
    /// When, Unix milliseconds.
    pub timestamp_ms: i64,
    /// The step.
    pub step: i64,
    /// The `seq` of the line it came from; `None` for a summary value.
    pub seq: Option<u64>,
    /// The line's epoch, when it has one.
    pub epoch: Option<i64>,
}

/// One request's worth of data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    /// Metric values.
    pub metrics: Vec<MetricOut>,
    /// Params, sent once each.
    pub params: Vec<(String, String)>,
    /// Tags.
    pub tags: Vec<(String, String)>,
}

impl Batch {
    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty() && self.params.is_empty() && self.tags.is_empty()
    }
}

/// The most of each a single [`Sink::send`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Metric values.
    pub metrics: usize,
    /// Params.
    pub params: usize,
    /// Tags.
    pub tags: usize,
    /// All three together.
    pub total: usize,
}

/// A tracker.
pub trait Sink {
    /// The configured name.
    fn name(&self) -> &str;
    /// The kind, as a link records it.
    fn kind(&self) -> &'static str;
    /// Where its bytes go.
    fn boundary(&self) -> Boundary;
    /// The most one [`send`](Self::send) takes.
    fn limits(&self) -> Limits;
    /// Find or create the run, idempotently: the run `known_id` names, else
    /// the run tagged with the root run uid, else a new one.
    fn open(&mut self, cleared: &Cleared, request: &OpenRequest) -> Result<Opened, String>;
    /// What run `external_id` holds now.
    fn floor(&mut self, cleared: &Cleared, external_id: &str) -> Result<Floor, String>;
    /// Send one batch, within [`limits`](Self::limits).
    fn send(&mut self, cleared: &Cleared, external_id: &str, batch: &Batch) -> Result<(), String>;
    /// Set the run's status; `end_ms` for an ended one.
    fn set_status(
        &mut self,
        cleared: &Cleared,
        external_id: &str,
        status: RunStatus,
        end_ms: Option<i64>,
    ) -> Result<(), String>;
}

/// A v2 custody world on disk for the sidecar's tests: the engine's data
/// and jobs directories, an Open job's record, inputs, tenant marker and
/// log, and the sweep's validation of one store file.
#[cfg(test)]
pub(crate) mod fixture {
    use std::path::{Path, PathBuf};

    use blut_types::trust::{
        CUSTODY_INPUTS, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_LOG, CUSTODY_MARKER, CUSTODY_RECORD,
        CUSTODY_SCHEMA_V2, CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA, CUSTODY_WORD_V2,
        CustodyRecordV2, CustodyValidated, FileFingerprint, Grant, LaunchBase, LogEntry, Reason,
        ReasonCode, StatRead, StoreEpoch, TENANT_MARKER, VerdictWord,
    };
    use sha2::Digest as _;

    /// A job minted after the marker cutover.
    pub const JOB: &str = "20261224-120000-000000001";

    pub struct World {
        pub td: tempfile::TempDir,
    }

    impl World {
        pub fn new() -> Self {
            let world = Self {
                td: tempfile::tempdir().unwrap(),
            };
            std::fs::create_dir_all(world.jobs()).unwrap();
            std::fs::create_dir_all(world.data()).unwrap();
            std::fs::write(world.registry(), b"registry").unwrap();
            world.validate();
            world
        }

        pub fn jobs(&self) -> PathBuf {
            self.td.path().join("jobs")
        }

        pub fn data(&self) -> PathBuf {
            self.td.path().join("data")
        }

        pub fn registry(&self) -> PathBuf {
            self.data().join("datasets.db")
        }

        pub fn job(&self, job: &str) -> PathBuf {
            self.jobs().join(job)
        }

        /// Write the sweep's validation of the registry and its `-wal` as
        /// they are now.
        pub fn validate(&self) {
            let stat = |path: &Path| match super::custody::stat(path) {
                StatRead::Found(identity) => Some(identity),
                _ => None,
            };
            let wal = PathBuf::from(format!("{}-wal", self.registry().display()));
            let validated = CustodyValidated {
                schema: CUSTODY_VALIDATED_SCHEMA.into(),
                epochs: vec![StoreEpoch {
                    path: self.registry(),
                    epoch: 1,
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
                validated_unix: 1,
            };
            std::fs::write(
                self.data().join(CUSTODY_VALIDATED),
                serde_json::to_vec(&validated).unwrap(),
            )
            .unwrap();
        }

        /// The job `job` of `tenant` with a v2 record of `verdict`, judged
        /// on recipe args whose `optimizer`, `lr` and `subject` leaves are
        /// tokens and whose `note` is text.
        pub fn v2_job(&self, job: &str, tenant: &str, verdict: VerdictWord) -> PathBuf {
            let dir = self.job(job);
            std::fs::create_dir_all(&dir).unwrap();
            let inputs = serde_json::json!({
                "schema": CUSTODY_INPUTS_SCHEMA_V2, "job_id": job,
                "inputs": [{"origin": {"source": "recipe-args"},
                            "value": {"optimizer": "adamw", "lr": 0.001, "note": "patient Alice",
                                      "subject": "ward7-alice-20261224"}}],
                "leaves": {"/0/lr": {"class": "token"}, "/0/note": {"class": "text"},
                           "/0/optimizer": {"class": "token"}, "/0/subject": {"class": "token"}},
            });
            let inputs = serde_json::to_vec(&inputs).unwrap();
            std::fs::write(dir.join(CUSTODY_INPUTS), &inputs).unwrap();
            let reasons = match verdict {
                VerdictWord::Open => vec![],
                VerdictWord::Restricted => vec![Reason {
                    code: ReasonCode::UnknownPath,
                    origin: None,
                    pointer: String::new(),
                }],
            };
            let record = CustodyRecordV2 {
                schema: CUSTODY_SCHEMA_V2.into(),
                judge: 1,
                resolver: 1,
                job_id: job.into(),
                tenant: tenant.into(),
                minted_unix: 0,
                verdict,
                reasons,
                base: LaunchBase::default(),
                inputs_digest: faster_hex::hex_string(&sha2::Sha256::digest(&inputs)),
                grants: vec![Grant::OwnJob],
                reads: vec![],
                restriction_epoch: 1,
            };
            std::fs::write(
                dir.join(CUSTODY_RECORD),
                serde_json::to_vec(&record).unwrap(),
            )
            .unwrap();
            std::fs::write(dir.join(TENANT_MARKER), tenant).unwrap();
            std::fs::write(dir.join(CUSTODY_MARKER), CUSTODY_WORD_V2).unwrap();
            dir
        }

        /// Append a `Revoked` entry to `job`'s log.
        pub fn revoke(&self, job: &str) {
            let entry = LogEntry::Revoked {
                at_unix: 2,
                epoch: 2,
                reasons: vec![Reason {
                    code: ReasonCode::RestrictedRecord,
                    origin: None,
                    pointer: String::new(),
                }],
            };
            let mut line = serde_json::to_string(&entry).unwrap();
            line.push('\n');
            std::fs::write(self.job(job).join(CUSTODY_LOG), line).unwrap();
        }
    }

    /// Each way a job is held that the acceptance test names (E6, G8): its
    /// name, a world, and the job it holds, of tenant `research/dev`.
    pub fn held_cases() -> Vec<(&'static str, World, &'static str)> {
        let legacy_job = "20261201-120000-000000001";
        let marked = |w: &World, job: &str, word: Option<&str>| {
            std::fs::create_dir_all(w.job(job)).unwrap();
            std::fs::write(w.job(job).join(TENANT_MARKER), "research/dev").unwrap();
            if let Some(word) = word {
                std::fs::write(w.job(job).join(CUSTODY_MARKER), word).unwrap();
            }
        };
        let mut cases = Vec::new();
        let w = World::new();
        marked(&w, JOB, None);
        cases.push(("a missing record", w, JOB));
        let w = World::new();
        marked(&w, legacy_job, Some("internal"));
        cases.push(("a legacy job", w, legacy_job));
        let w = World::new();
        marked(&w, JOB, Some("internal"));
        cases.push(("the word internal without a v2 record", w, JOB));
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        w.revoke(JOB);
        cases.push(("a Revoked log", w, JOB));
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::write(w.registry(), b"registry, changed").unwrap();
        cases.push(("a stale custody-validated.json", w, JOB));
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::remove_file(w.data().join(CUSTODY_VALIDATED)).unwrap();
        cases.push(("a missing custody-validated.json", w, JOB));
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::write(format!("{}-wal", w.registry().display()), b"wal").unwrap();
        cases.push(("a registry -wal stat change", w, JOB));
        cases
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_is_local_and_everything_else_is_not() {
        for url in [
            "http://127.0.0.1:5000",
            "http://localhost:5000/x",
            "https://LOCALHOST",
            "http://[::1]:5000",
            "http://127.9.9.9",
        ] {
            assert_eq!(boundary_of(url), Boundary::Local, "{url}");
        }
        for url in [
            "http://10.0.0.1:5000",
            "https://mlflow.example.com",
            "http://127.0.0.1.example.com",
            "http://[::2]:1",
            "ftp://127.0.0.1",
        ] {
            assert_eq!(boundary_of(url), Boundary::OffBox, "{url}");
        }
    }

    fn open_custody(w: &fixture::World, recipes: &[&str]) -> Custody {
        Custody::of_run(
            fixture::JOB,
            "research/dev",
            &w.job(fixture::JOB),
            &w.data(),
            Words::new(recipes.iter().map(|r| r.to_string())),
        )
    }

    /// A parameter leaves an off-box sink when its key is a `Name` and its
    /// value is a number, a boolean or one of the job's recorded tokens: a
    /// key outside the grammar, a value that is not a recorded token, an
    /// id-shaped token and a multi-word value are not sent.
    #[test]
    fn mlflow_params() {
        use blut_types::trust::VerdictWord;
        let w = fixture::World::new();
        w.v2_job(fixture::JOB, "research/dev", VerdictWord::Open);
        let custody = open_custody(&w, &[]);
        assert!(custody.allows_off_box());
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        let batch = Batch {
            params: vec![
                pair("lr", "0.001"),
                pair("optimizer", "adamw"),
                pair("flag", "true"),
                pair("epochs", "-3"),
                pair("data path", "adamw"),
                pair("ward7/../x", "adamw"),
                pair("opt2", "sgd"),
                pair("note", "patient Alice"),
                pair("subject", "ward7-alice-20261224"),
                pair("lr_text", "adam w"),
                pair("ratio", "NaN"),
            ],
            metrics: vec![
                MetricOut {
                    key: "train/loss".into(),
                    value: 0.5,
                    timestamp_ms: 0,
                    step: 1,
                    seq: Some(1),
                    epoch: None,
                },
                MetricOut {
                    key: "train/patient Alice".into(),
                    value: 0.5,
                    timestamp_ms: 0,
                    step: 1,
                    seq: Some(1),
                    epoch: None,
                },
            ],
            tags: vec![],
        };
        let out = custody.export_batch(&batch);
        assert_eq!(
            out.params,
            vec![
                pair("lr", "0.001"),
                pair("optimizer", "adamw"),
                pair("flag", "true"),
                pair("epochs", "-3"),
            ]
        );
        assert_eq!(
            out.metrics
                .iter()
                .map(|m| m.key.as_str())
                .collect::<Vec<_>>(),
            ["train/loss"]
        );
        // The inputs must hash to the record's digest, or no token leaves.
        std::fs::write(
            w.job(fixture::JOB).join(blut_types::trust::CUSTODY_INPUTS),
            br#"{"tampered":true}"#,
        )
        .unwrap();
        let out = open_custody(&w, &[]).export_batch(&batch);
        assert!(!out.params.iter().any(|(k, _)| k == "optimizer"));
    }

    /// Tags: the job, its tenant, its recipe as a label of the routes'
    /// recipes, and the mirror's numbers. Nothing else, and nothing for a
    /// held run.
    #[test]
    fn only_identity_tags_leave() {
        use blut_types::trust::VerdictWord;
        let w = fixture::World::new();
        w.v2_job(fixture::JOB, "research/dev", VerdictWord::Open);
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        let tags = vec![
            pair(mlflow::RUN_UID_TAG, fixture::JOB),
            pair(TENANT_TAG, "research/dev"),
            pair(RECIPE_TAG, "train"),
            pair(mlflow::SEQ_TAG, "5"),
            pair(ATTEMPT_TAG, "2"),
            pair(GAP_TAG, "7"),
            pair(mlflow::RUN_UID_TAG, "20261224-120000-000000002"),
            pair("blut.attempt_run_uid", &format!("{}~a2", fixture::JOB)),
            pair("blut.intent", "probe"),
            pair("blut.identity.host", "ward7"),
            pair("blut.tag.alice", "true"),
            pair(ATTEMPT_TAG, "two"),
        ];
        assert_eq!(open_custody(&w, &["train"]).export_tags(&tags), tags[..6]);
        assert_eq!(
            open_custody(&w, &[]).export_tags(&tags).len(),
            5,
            "a recipe no route names is no label"
        );
        assert!(Custody::held().export_tags(&tags).is_empty());
        // The run must be the job, in the job's tenant.
        let other = Custody::of_run(
            "20261224-120000-000000002",
            "research/dev",
            &w.job(fixture::JOB),
            &w.data(),
            Words::default(),
        );
        assert!(!other.allows_off_box());
        let tenant = Custody::of_run(
            fixture::JOB,
            "research",
            &w.job(fixture::JOB),
            &w.data(),
            Words::default(),
        );
        assert!(!tenant.allows_off_box());
    }

    #[test]
    fn of_record_holds_each_case() {
        for (case, w, job) in fixture::held_cases() {
            let custody = Custody::of_run(
                job,
                "research/dev",
                &w.job(job),
                &w.data(),
                Words::default(),
            );
            assert!(!custody.allows_off_box(), "{case}");
        }
    }

    #[test]
    fn outcomes_map_to_statuses() {
        assert_eq!(RunStatus::of_outcome("completed"), RunStatus::Finished);
        assert_eq!(RunStatus::of_outcome("killed"), RunStatus::Killed);
        assert_eq!(RunStatus::of_outcome("oom"), RunStatus::Failed);
        assert_eq!(RunStatus::of_outcome("diverged"), RunStatus::Failed);
    }
}
