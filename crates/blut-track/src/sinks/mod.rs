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
//! numbers of the mirror's own bookkeeping. Every metric name, parameter key
//! and project name the run chose leaves only once the engine has judged it
//! (`blut export names`, the rule every export holds a chosen name to); with
//! no verdict, nothing is sent. A loopback sink gets everything.

pub mod bridge;
pub mod mlflow;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut_types::cloud::{Ident, Label, Name, Vocabulary};
use blut_types::trust::SidecarJob;
use serde::Deserialize;

use crate::config::SinkSpec;

/// The sink `spec` describes. `state_dir` is the sidecar's state directory;
/// a bridge sink keeps its run records and log under `<state_dir>/bridge/<name>`,
/// and under `<state_dir>/bridge/<name>/off-box` while it is off-box.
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

/// The custody of one run (docs/EXPORT_BOUNDARY.md §9): where its job's
/// records are, the job's recorded tokens, and the recipes the routes name.
///
/// It is judged at every off-box call, after the caller read what the call
/// sends: the run may reach an off-box sink only while
/// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record)
/// admits its job, the run's tenant is the job's and the run's root uid is
/// the job. A job revoked between two calls gets no second one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Custody {
    /// The run and its job's records; `None` holds the run.
    run: Option<RunRecords>,
    tokens: Words,
    recipes: Words,
    /// The engine's CLI, which judges each name the run chose before it
    /// leaves (`blut export names`); `None` judges none, so an off-box sink
    /// is sent nothing that holds a name.
    names: Option<PathBuf>,
    /// The engine's verdict on each name asked so far, for this custody's
    /// life (one poll of one run): whether it may leave.
    judged: std::cell::RefCell<BTreeMap<String, bool>>,
    /// Whether the engine has answered for this custody: until it has, an
    /// off-box sink is sent nothing, a run with no names to judge included.
    answered: std::cell::Cell<bool>,
}

/// A run and where its job's custody is recorded.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RunRecords {
    root_run_uid: String,
    tenant: String,
    job_dir: PathBuf,
    data_dir: PathBuf,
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
        Self {
            run: Some(RunRecords {
                root_run_uid: root_run_uid.to_string(),
                tenant: tenant.to_string(),
                job_dir: job_dir.to_path_buf(),
                data_dir: data_dir.to_path_buf(),
            }),
            tokens: recorded_tokens(job_dir),
            recipes,
            names: None,
            judged: std::cell::RefCell::default(),
            answered: std::cell::Cell::default(),
        }
    }

    /// The same custody, with `cli` (the engine's `blut`) judging each name
    /// the run chose before it leaves.
    pub fn judging_names_with(mut self, cli: impl Into<PathBuf>) -> Self {
        self.names = Some(cli.into());
        self
    }

    /// The names of `asked` the engine says may leave, asking it about the
    /// ones it has not judged for this custody, and asking it once even
    /// when there are none: an off-box call goes only where the engine
    /// answers. A custody without the engine's CLI, or a CLI that gives no
    /// verdict, is an error: why.
    fn open_names(&self, asked: BTreeSet<String>) -> Result<BTreeSet<String>, String> {
        let unjudged: BTreeSet<String> = asked
            .iter()
            .filter(|name| !self.judged.borrow().contains_key(*name))
            .cloned()
            .collect();
        if !unjudged.is_empty() || !self.answered.get() {
            let cli = self
                .names
                .as_deref()
                .ok_or_else(|| "no engine CLI judges the names".to_string())?;
            let open = custody::open_names(cli, &unjudged, custody::NAMES_TIMEOUT)?;
            self.answered.set(true);
            let mut judged = self.judged.borrow_mut();
            for name in unjudged {
                let leaves = open.contains(&name);
                judged.insert(name, leaves);
            }
        }
        let judged = self.judged.borrow();
        Ok(asked
            .into_iter()
            .filter(|name| judged.get(name) == Some(&true))
            .collect())
    }

    /// The names an off-box sink could be sent of `pending`: each key of an
    /// unrestricted metric or parameter that is a `Name`.
    fn names_in(pending: &Pending) -> BTreeSet<String> {
        let metrics = pending
            .metrics
            .iter()
            .filter(|metric| !metric.restricted)
            .map(|metric| &metric.key);
        let params = pending
            .params
            .iter()
            .filter(|param| !param.restricted)
            .map(|param| &param.key);
        metrics
            .chain(params)
            .filter(|key| Name::<Ident>::parse(key).is_some())
            .cloned()
            .collect()
    }

    /// The run's job, when `of_record` admits it now and it is the run's.
    fn job(&self) -> Option<SidecarJob> {
        let run = self.run.as_ref()?;
        custody::of_job(&run.job_dir, &run.data_dir)
            .job()
            .filter(|job| job.id() == run.root_run_uid && job.tenant().to_string() == run.tenant)
            .cloned()
    }

    /// Whether this run may reach an off-box sink now.
    pub fn allows_off_box(&self) -> bool {
        self.job().is_some()
    }

    /// Whether only a sweep holds the run: its record and log are Open,
    /// and the validation is stale or does not cover its job (§9).
    pub fn awaits_sweep(&self) -> bool {
        self.run
            .as_ref()
            .is_some_and(|run| custody::of_job(&run.job_dir, &run.data_dir).awaits_sweep())
    }

    /// What an off-box sink may be asked to open for `job`: its run, named
    /// and tagged by the job, with a project only when it is a `Name` the
    /// engine let leave (`open`). A run id the ledger recorded (`blut exp
    /// link --external-id`, free text an operator typed) is not sent
    /// (EMIT-S5): MLflow finds the run by its `blut.run_uid` tag, and a
    /// bridge names it by the job.
    fn export_open(
        &self,
        job: &SidecarJob,
        request: &OpenRequest,
        open: &BTreeSet<String>,
    ) -> OpenRequest {
        OpenRequest {
            root_run_uid: job.id().to_string(),
            project: request
                .project
                .as_deref()
                .and_then(Name::<Ident>::parse)
                .filter(|name| open.contains(name.as_str()))
                .map(|name| name.as_str().to_string()),
            run_name: job.id().to_string(),
            tags: self.export_tags(job, &request.tags),
            start_ms: request.start_ms,
            known_id: None,
        }
    }

    /// What an off-box sink may be sent of `pending`, for `job`
    /// (`mlflow_params`). Nothing drawn from a record marked restricted, or
    /// from one written before the engine kept the mark, leaves (§9); a
    /// metric or parameter leaves only under a name the engine let leave
    /// (`open`).
    fn export_batch(&self, job: &SidecarJob, pending: &Pending, open: &BTreeSet<String>) -> Batch {
        let named = |key: &str| Name::<Ident>::parse(key).is_some() && open.contains(key);
        Batch {
            metrics: pending
                .metrics
                .iter()
                .filter(|metric| !metric.restricted && named(&metric.key))
                .cloned()
                .collect(),
            params: pending
                .params
                .iter()
                .filter_map(|param| {
                    if param.restricted || !named(&param.key) {
                        return None;
                    }
                    let key = Name::<Ident>::parse(&param.key)?;
                    let value = self.param_value(&param.value)?;
                    Some((key.as_str().to_string(), value))
                })
                .collect(),
            tags: self.export_tags(job, &pending.tags),
        }
    }

    /// A parameter's value, when it may leave: a JSON number or boolean,
    /// or a JSON string that is one of the job's recorded tokens. A string
    /// is never read as a number: `"00012345"` is text, and as a token it
    /// is id-shaped, so it stays.
    fn param_value(&self, value: &ParamValue) -> Option<String> {
        match value {
            ParamValue::Number(_) | ParamValue::Bool(_) => Some(value.text()),
            ParamValue::Text(text) => {
                Label::lookup(&self.tokens, text).map(|label| label.as_str().to_string())
            }
            ParamValue::Json(_) => None,
        }
    }

    /// The tags that may leave for `job`: the job (`blut.run_uid`), its
    /// tenant, its recipe as a label of the routes' recipes, and the
    /// mirror's numbers (`blut.seq`, `blut.attempt`,
    /// `blut.track.gap_dropped`).
    fn export_tags(&self, job: &SidecarJob, tags: &[(String, String)]) -> Vec<(String, String)> {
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

    /// How long one `blut export names` may run.
    pub const NAMES_TIMEOUT: Duration = Duration::from_secs(30);

    /// The schema `blut export names --json` answers with.
    pub const NAMES_SCHEMA: &str = "blut.export-names/v1";

    /// The most bytes of an answer read.
    const ANSWER_MAX: u64 = 4 << 20;

    /// Which of `asked` the engine says an export may show:
    /// `<cli> export names --json`, given them one per line, waited for at
    /// most `timeout`. Its answer is the engine's own rule for a chosen
    /// name (`ExportBoundary::admit_name`; docs/EXPORT_BOUNDARY.md §9, G1).
    /// A CLI that cannot start, fails or is killed, or answers anything but
    /// one `blut.export-names/v1` object, gives no verdict: why. A name the
    /// answer holds that was not asked is not taken.
    pub fn open_names(
        cli: &Path,
        asked: &std::collections::BTreeSet<String>,
        timeout: Duration,
    ) -> Result<std::collections::BTreeSet<String>, String> {
        #[derive(serde::Deserialize)]
        struct Answer {
            schema: String,
            open: Vec<String>,
        }
        let input: String = asked.iter().map(|name| format!("{name}\n")).collect();
        let stdout = exec(
            cli,
            &["export", "names", "--json"],
            input.as_bytes(),
            timeout,
        )
        .map_err(|error| format!("`{} export names` {error}", cli.display()))?;
        let answer: Answer = serde_json::from_slice(&stdout).map_err(|_| {
            format!(
                "`{} export names` answered no {NAMES_SCHEMA} object",
                cli.display()
            )
        })?;
        if answer.schema != NAMES_SCHEMA {
            return Err(format!(
                "`{} export names` answered another schema, not {NAMES_SCHEMA}",
                cli.display()
            ));
        }
        Ok(answer
            .open
            .into_iter()
            .filter(|name| asked.contains(name))
            .collect())
    }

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
        exec(cli, args, &[], timeout).map(drop)
    }

    /// Run `cli args` with `input` on its stdin (none when empty), waiting
    /// at most `timeout`: its stdout (at most [`ANSWER_MAX`] bytes), or why
    /// it did not succeed. Its stderr's last line says why it failed.
    fn exec(cli: &Path, args: &[&str], input: &[u8], timeout: Duration) -> Result<Vec<u8>, String> {
        use std::io::{Read as _, Write as _};
        use std::process::Stdio;
        let mut command = std::process::Command::new(cli);
        command
            .args(args)
            .stdin(if input.is_empty() {
                Stdio::null()
            } else {
                Stdio::piped()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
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
        // Written and drained on their own threads, so a child that reads
        // slowly or writes much cannot stall on a full pipe.
        let writer = child.stdin.take().map(|mut pipe| {
            let input = input.to_vec();
            std::thread::spawn(move || {
                let _ = pipe.write_all(&input);
            })
        });
        let stdout = child.stdout.take().map(|pipe| {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                let mut pipe = pipe.take(ANSWER_MAX);
                let _ = pipe.read_to_end(&mut bytes);
                // Whatever is past the limit is drained, not kept.
                let _ = std::io::copy(&mut pipe.into_inner(), &mut std::io::sink());
                bytes
            })
        });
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
                Ok(Some(status)) if status.success() => {
                    if let Some(writer) = writer {
                        let _ = writer.join();
                    }
                    return Ok(stdout
                        .and_then(|reader| reader.join().ok())
                        .unwrap_or_default());
                }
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

/// Proof that this module cleared a call. Only this module makes one.
pub struct Cleared {
    _private: (),
}

/// Why a delivery did not happen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliverError {
    /// Custody refused it; the sink saw nothing.
    Refused,
    /// The engine gave no verdict on the names it would send (why); the
    /// sink saw nothing.
    Unjudged(String),
    /// The sink failed. The text never holds run data.
    Sink(String),
}

impl std::fmt::Display for DeliverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused => f.write_str("custody: this run's data stays on this machine"),
            Self::Unjudged(why) => write!(
                f,
                "names: the engine gave no verdict ({why}); nothing was sent off the machine"
            ),
            Self::Sink(message) => f.write_str(message),
        }
    }
}

/// The job an off-box `sink` is called for, judged now, after the caller
/// read what the call sends (docs/EXPORT_BOUNDARY.md §9); `None` for a
/// loopback sink. A run `custody` does not admit now is refused.
fn judged(sink: &dyn Sink, custody: &Custody) -> Result<Option<SidecarJob>, DeliverError> {
    match sink.boundary() {
        Boundary::Local => Ok(None),
        Boundary::OffBox => custody.job().map(Some).ok_or(DeliverError::Refused),
    }
}

/// [`judged`], and for an off-box sink the engine's answer for this
/// custody: a call that sends no name still goes only where the engine
/// answers.
fn judged_and_answered(sink: &dyn Sink, custody: &Custody) -> Result<(), DeliverError> {
    if judged(sink, custody)?.is_some() {
        custody
            .open_names(BTreeSet::new())
            .map_err(DeliverError::Unjudged)?;
    }
    Ok(())
}

/// Open the run in `sink`: an off-box sink gets the request
/// [`Custody`] exports, a loopback sink the request as it is.
pub fn deliver_open(
    sink: &mut dyn Sink,
    custody: &Custody,
    request: &OpenRequest,
) -> Result<Opened, DeliverError> {
    let request = match judged(sink, custody)? {
        Some(job) => {
            let project = request
                .project
                .iter()
                .filter(|name| Name::<Ident>::parse(name).is_some())
                .cloned()
                .collect();
            let open = custody
                .open_names(project)
                .map_err(DeliverError::Unjudged)?;
            custody.export_open(&job, request, &open)
        }
        None => request.clone(),
    };
    sink.open(&CLEARED, &request).map_err(DeliverError::Sink)
}

/// What run `external_id` of `sink` holds now.
pub fn deliver_floor(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
) -> Result<Floor, DeliverError> {
    judged_and_answered(sink, custody)?;
    sink.floor(&CLEARED, external_id)
        .map_err(DeliverError::Sink)
}

/// Send `pending` to run `external_id` of `sink`: an off-box sink gets
/// what [`Custody`] exports of it under the names the engine let leave, and
/// nothing when that is empty or the engine gave no verdict; a loopback
/// sink gets all of it.
pub fn deliver(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
    pending: &Pending,
) -> Result<(), DeliverError> {
    let batch = match judged(sink, custody)? {
        Some(job) => {
            let open = custody
                .open_names(Custody::names_in(pending))
                .map_err(DeliverError::Unjudged)?;
            custody.export_batch(&job, pending, &open)
        }
        None => pending.batch(),
    };
    if batch.is_empty() {
        return Ok(());
    }
    sink.send(&CLEARED, external_id, &batch)
        .map_err(DeliverError::Sink)
}

/// Set the status of run `external_id` of `sink`; an off-box sink's only
/// once the engine answered for this custody (the floor likewise).
pub fn deliver_status(
    sink: &mut dyn Sink,
    custody: &Custody,
    external_id: &str,
    status: RunStatus,
    end_ms: Option<i64>,
) -> Result<(), DeliverError> {
    judged_and_answered(sink, custody)?;
    sink.set_status(&CLEARED, external_id, status, end_ms)
        .map_err(DeliverError::Sink)
}

/// The one [`Cleared`]: only this module hands it out, after [`judged`].
const CLEARED: Cleared = Cleared { _private: () };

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
    /// Drawn from a record marked restricted, or from one written before
    /// the engine kept the mark: only a loopback sink is sent it
    /// (docs/EXPORT_BOUNDARY.md §9).
    pub restricted: bool,
}

/// One parameter as the poller read it, before [`deliver`] judges it.
#[derive(Clone, Debug, PartialEq)]
pub struct ParamOut {
    /// The key.
    pub key: String,
    /// The value, as the trainer logged it.
    pub value: ParamValue,
    /// Drawn from a record marked restricted, or from one written before
    /// the engine kept the mark: only a loopback sink is sent it
    /// (docs/EXPORT_BOUNDARY.md §9).
    pub restricted: bool,
}

/// One request's worth of data, as a sink is sent it.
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

/// The longest param value a sink is sent, in characters.
pub const PARAM_VALUE_MAX: usize = 6000;

/// A parameter's value as the trainer logged it. Its JSON type decides
/// what may leave the box ([`deliver`]): a number or a boolean as it is, a
/// string only as one of the job's recorded tokens, anything else never.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    /// A JSON number.
    Number(serde_json::Number),
    /// A JSON boolean.
    Bool(bool),
    /// A JSON string, whatever it reads as.
    Text(String),
    /// An array, an object or null, as JSON.
    Json(String),
}

impl ParamValue {
    /// The value `value` holds, by its JSON type.
    pub fn of(value: &serde_json::Value) -> Self {
        match value {
            serde_json::Value::Number(number) => Self::Number(number.clone()),
            serde_json::Value::Bool(flag) => Self::Bool(*flag),
            serde_json::Value::String(text) => Self::Text(text.clone()),
            other => Self::Json(other.to_string()),
        }
    }

    /// The text a tracker records, at most [`PARAM_VALUE_MAX`] characters.
    pub fn text(&self) -> String {
        let text = match self {
            Self::Number(number) => number.to_string(),
            Self::Bool(flag) => flag.to_string(),
            Self::Text(text) | Self::Json(text) => text.clone(),
        };
        text.chars().take(PARAM_VALUE_MAX).collect()
    }
}

/// One request's worth of what the poller read, before [`deliver`] judges
/// it: params keep their JSON type.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pending {
    /// Metric values.
    pub metrics: Vec<MetricOut>,
    /// Params, sent once each.
    pub params: Vec<ParamOut>,
    /// Tags.
    pub tags: Vec<(String, String)>,
}

impl Pending {
    /// Whether it holds nothing.
    pub fn is_empty(&self) -> bool {
        self.metrics.is_empty() && self.params.is_empty() && self.tags.is_empty()
    }

    /// All of it, as a loopback sink is sent it.
    fn batch(&self) -> Batch {
        Batch {
            metrics: self.metrics.clone(),
            params: self
                .params
                .iter()
                .map(|param| (param.key.clone(), param.value.text()))
                .collect(),
            tags: self.tags.clone(),
        }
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

        /// A stub engine CLI: `export names` answers every name it is asked
        /// open but one that holds `ward7` in any case, as the engine does
        /// for a withheld record's spelling, and logs each name to `asked`;
        /// any other command succeeds and prints nothing. Its path.
        pub fn engine(&self) -> String {
            let cli = self.td.path().join("engine");
            let script = format!(
                "#!/bin/sh\n\
                 if [ \"$1\" = export ] && [ \"$2\" = names ]; then\n\
                 printf '{{\"schema\":\"blut.export-names/v1\",\"open\":['\n\
                 sep=''\n\
                 while IFS= read -r name; do\n\
                 printf '%s\\n' \"$name\" >> '{asked}'\n\
                 case \"$name\" in *[Ww][Aa][Rr][Dd]7*) continue ;; esac\n\
                 printf '%s\"%s\"' \"$sep\" \"$name\"\n\
                 sep=','\n\
                 done\n\
                 printf ']}}\\n'\n\
                 fi\n\
                 exit 0\n",
                asked = self.asked().display()
            );
            std::fs::write(&cli, script).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            cli.display().to_string()
        }

        /// Where [`World::engine`] logs the names it was asked.
        pub fn asked(&self) -> PathBuf {
            self.td.path().join("asked")
        }

        /// The names [`World::engine`] was asked, in order.
        pub fn names_asked(&self) -> Vec<String> {
            std::fs::read_to_string(self.asked())
                .unwrap_or_default()
                .lines()
                .map(str::to_string)
                .collect()
        }

        /// Write the sweep's validation of the registry and its `-wal` as
        /// they are now.
        pub fn validate(&self) {
            let stat = |path: &Path| match super::custody::stat(path) {
                StatRead::Found(identity) => Some(identity),
                _ => None,
            };
            let wal = PathBuf::from(format!("{}-wal", self.registry().display()));
            // Every job there now: what a sweep that judged them covers.
            let mut jobs: Vec<String> = std::fs::read_dir(self.jobs())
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
        pub fn cover(&self, job: &str) {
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

        /// The job `job` of `tenant` with a v2 record of `verdict`, judged
        /// on recipe args whose `optimizer`, `lr` and `subject` leaves are
        /// tokens and whose `note` is text.
        pub fn v2_job(&self, job: &str, tenant: &str, verdict: VerdictWord) -> PathBuf {
            self.v2_job_with(
                job,
                tenant,
                verdict,
                serde_json::json!({"optimizer": "adamw", "lr": 0.001, "note": "patient Alice",
                                   "subject": "ward7-alice-20261224"}),
                serde_json::json!({"/0/lr": {"class": "token"}, "/0/note": {"class": "text"},
                                   "/0/optimizer": {"class": "token"},
                                   "/0/subject": {"class": "token"}}),
            )
        }

        /// The job `job` of `tenant` with a v2 record of `verdict`, judged
        /// on the recipe args `args` whose leaves the judge classed as
        /// `leaves`.
        pub fn v2_job_with(
            &self,
            job: &str,
            tenant: &str,
            verdict: VerdictWord,
            args: serde_json::Value,
            leaves: serde_json::Value,
        ) -> PathBuf {
            let dir = self.job(job);
            std::fs::create_dir_all(&dir).unwrap();
            let inputs = serde_json::json!({
                "schema": CUSTODY_INPUTS_SCHEMA_V2, "job_id": job,
                "inputs": [{"origin": {"source": "recipe-args"}, "value": args}],
                "leaves": leaves,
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
            self.cover(job);
            dir
        }

        /// Append a `Revoked` entry to `job`'s log.
        pub fn revoke(&self, job: &str) {
            revoke_dir(&self.job(job));
        }
    }

    /// Append a `Revoked` entry to the log of the job in `job_dir`.
    pub fn revoke_dir(job_dir: &Path) {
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
        std::fs::write(job_dir.join(CUSTODY_LOG), line).unwrap();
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

    /// R2.11: the sidecar ran `blut export sweep --quick` with its stdout
    /// and stderr discarded and its exit ignored, so a CLI without the
    /// command (the `blut` on the `PATH` predates it), a sweep that failed
    /// and one killed at its timeout went unseen while every job stayed
    /// held. Each is reported, and kept as the last failure; a CLI without
    /// `export sweep` is found at startup.
    #[cfg(unix)]
    #[test]
    fn a_failed_sweep_is_reported_in_track() {
        use crate::sinks::custody::Sweeper;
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
    /// value is a JSON number, a JSON boolean or a JSON string that is one
    /// of the job's recorded tokens: a key outside the grammar, a value that
    /// is not a recorded token, an id-shaped token, a multi-word value, a
    /// string that reads as a number or a boolean, and an object are not
    /// sent.
    #[test]
    fn mlflow_params() {
        use blut_types::trust::VerdictWord;
        use serde_json::json;
        let w = fixture::World::new();
        w.v2_job(fixture::JOB, "research/dev", VerdictWord::Open);
        let custody = open_custody(&w, &[]);
        let job = custody.job().expect("admitted");
        let param = |k: &str, v: serde_json::Value| ParamOut {
            key: k.to_string(),
            value: ParamValue::of(&v),
            restricted: false,
        };
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        let batch = Pending {
            params: vec![
                param("lr", json!(0.001)),
                param("optimizer", json!("adamw")),
                param("flag", json!(true)),
                param("epochs", json!(-3)),
                param("data path", json!("adamw")),
                param("ward7/../x", json!("adamw")),
                param("opt2", json!("sgd")),
                param("note", json!("patient Alice")),
                param("subject", json!("ward7-alice-20261224")),
                param("lr_text", json!("adam w")),
                param("ratio", json!("NaN")),
                param("mrn", json!("00012345")),
                param("small", json!("12")),
                param("on", json!("true")),
                param("tel", json!("+15551234567")),
                param("cfg", json!({"optimizer": "adamw"})),
            ],
            metrics: vec![
                MetricOut {
                    key: "train/loss".into(),
                    value: 0.5,
                    timestamp_ms: 0,
                    step: 1,
                    seq: Some(1),
                    epoch: None,
                    restricted: false,
                },
                MetricOut {
                    key: "train/patient Alice".into(),
                    value: 0.5,
                    timestamp_ms: 0,
                    step: 1,
                    seq: Some(1),
                    epoch: None,
                    restricted: false,
                },
            ],
            tags: vec![],
        };
        let out = custody.export_batch(&job, &batch, &Custody::names_in(&batch));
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
        let out = open_custody(&w, &[]).export_batch(&job, &batch, &Custody::names_in(&batch));
        assert!(!out.params.iter().any(|(k, _)| k == "optimizer"));
    }

    /// AL-S1: a string the judge recorded as one of the job's tokens still
    /// leaves only as a label, which an id-shaped word never is: an MRN
    /// (`"00012345"`, `"12345678"`) logged as text stays, whatever the
    /// judge classed it. A short token, a real JSON number and a real JSON
    /// boolean leave.
    #[test]
    fn a_recorded_token_that_is_an_identifier_stays() {
        use blut_types::trust::VerdictWord;
        use serde_json::json;
        let w = fixture::World::new();
        w.v2_job_with(
            fixture::JOB,
            "research/dev",
            VerdictWord::Open,
            json!({"mrn": "00012345", "id": "12345678", "hex": "a1b2c3d4e5f6", "opt": "sgd"}),
            json!({"/0/mrn": {"class": "token"}, "/0/id": {"class": "token"},
                   "/0/hex": {"class": "token"}, "/0/opt": {"class": "token"}}),
        );
        let custody = open_custody(&w, &[]);
        let job = custody.job().expect("admitted");
        let param = |k: &str, v: serde_json::Value| ParamOut {
            key: k.to_string(),
            value: ParamValue::of(&v),
            restricted: false,
        };
        let pending = Pending {
            params: vec![
                param("mrn", json!("00012345")),
                param("id", json!("12345678")),
                param("hex", json!("a1b2c3d4e5f6")),
                param("opt", json!("sgd")),
                param("lr", json!(0.5)),
                param("on", json!(true)),
            ],
            ..Pending::default()
        };
        let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(
            custody
                .export_batch(&job, &pending, &Custody::names_in(&pending))
                .params,
            vec![pair("opt", "sgd"), pair("lr", "0.5"), pair("on", "true")]
        );
    }

    /// EMIT-S1: a point, summary value or param drawn from a record marked
    /// restricted, or from one written before the engine kept the mark, is
    /// not exported, whatever its key and value; the loopback batch keeps
    /// it.
    #[test]
    fn a_marked_value_is_not_exported() {
        use blut_types::trust::VerdictWord;
        use serde_json::json;
        let w = fixture::World::new();
        w.v2_job(fixture::JOB, "research/dev", VerdictWord::Open);
        let custody = open_custody(&w, &[]);
        let job = custody.job().expect("admitted");
        let metric = |key: &str, restricted: bool| MetricOut {
            key: key.into(),
            value: 0.5,
            timestamp_ms: 0,
            step: 1,
            seq: Some(1),
            epoch: None,
            restricted,
        };
        let param = |key: &str, restricted: bool| ParamOut {
            key: key.into(),
            value: ParamValue::of(&json!(0.5)),
            restricted,
        };
        let pending = Pending {
            metrics: vec![metric("train/loss", false), metric("train/marked", true)],
            params: vec![param("lr", false), param("marked_lr", true)],
            tags: vec![],
        };
        let out = custody.export_batch(&job, &pending, &Custody::names_in(&pending));
        assert_eq!(
            out.metrics
                .iter()
                .map(|m| m.key.as_str())
                .collect::<Vec<_>>(),
            ["train/loss"]
        );
        assert_eq!(out.params, vec![("lr".to_string(), "0.5".to_string())]);
        let local = pending.batch();
        assert_eq!(local.metrics.len(), 2);
        assert_eq!(local.params.len(), 2);
    }

    /// The engine's answer is taken only for the names it was asked: a
    /// name it adds does not leave.
    #[cfg(unix)]
    #[test]
    fn an_answer_names_only_what_was_asked() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let cli = dir.path().join("blut");
        std::fs::write(
            &cli,
            "#!/bin/sh\ncat > /dev/null\n\
             echo '{\"schema\":\"blut.export-names/v1\",\"open\":[\"lr\",\"extra\"]}'\n",
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let asked = BTreeSet::from(["lr".to_string(), "loss".to_string()]);
        let open = custody::open_names(&cli, &asked, std::time::Duration::from_secs(10)).unwrap();
        assert_eq!(open, BTreeSet::from(["lr".to_string()]));
    }

    /// EMIT-S5: a run id the ledger recorded is free text an operator may
    /// have typed (`blut exp link --external-id`); an off-box sink is not
    /// sent it, and finds or names its run by the job instead. A loopback
    /// sink still follows the link.
    #[test]
    fn a_recorded_run_id_does_not_leave() {
        use blut_types::trust::VerdictWord;
        let w = fixture::World::new();
        w.v2_job(fixture::JOB, "research/dev", VerdictWord::Open);
        let custody = open_custody(&w, &[]);
        let job = custody.job().expect("admitted");
        let request = OpenRequest {
            root_run_uid: fixture::JOB.into(),
            project: None,
            run_name: fixture::JOB.into(),
            tags: vec![],
            start_ms: 0,
            known_id: Some("ward7 patient Alice".into()),
        };
        let open = custody.export_open(&job, &request, &BTreeSet::new());
        assert_eq!(open.known_id, None);
        assert_eq!(open.root_run_uid, fixture::JOB);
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
        let job = open_custody(&w, &[]).job().expect("admitted");
        assert_eq!(
            open_custody(&w, &["train"]).export_tags(&job, &tags),
            tags[..6]
        );
        assert_eq!(
            open_custody(&w, &[]).export_tags(&job, &tags).len(),
            5,
            "a recipe no route names is no label"
        );
        assert!(!Custody::held().allows_off_box());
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
