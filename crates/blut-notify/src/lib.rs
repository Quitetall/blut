// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Notification delivery boundary for the `blut-notify` sidecar
//! (docs/EXPORT_BOUNDARY.md §8, §9).
//!
//! Every sink passes through one chokepoint, [`deliver`]. A local sink gets
//! the notification's local message, summary text included. An off-box sink
//! gets only an [`OffBoxBody`]: the JSON of a typed [`Notice`] about a job
//! that [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record)
//! admitted. Text that is not a typed field of an admitted subject never
//! leaves the box.

pub mod config;
pub mod ledger;
pub mod sinks;
pub mod tailer;

use std::collections::BTreeSet;

use blut_types::cloud::{Classified, ExportLine, Label, Vocabulary};
use blut_types::sla::{SlaBreach, SlaNotice};
use blut_types::tenant::Tenant;
use blut_types::trust::{DataClass, SidecarJob};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SinkBoundary {
    Local,
    OffBox,
}

/// A notification's local message: for local sinks only.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NotificationEnvelope {
    pub tenant: Tenant,
    pub data_class: DataClass,
    /// Free text. It never reaches an off-box sink, and an error never
    /// carries it.
    pub summary: String,
}

impl std::fmt::Debug for NotificationEnvelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotificationEnvelope")
            .field("tenant", &self.tenant)
            .field("data_class", &self.data_class)
            .field("summary", &"<redacted>")
            .finish()
    }
}

/// An owner-configured vocabulary: rule names, or the stage names the rules
/// match on. A [`Label`] of it is one word with no id-shaped part, whatever
/// the configuration holds.
#[derive(Clone, Debug, Default)]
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

/// What an off-box sink is told: the rule that fired, when its name is a
/// label, and the typed event.
#[derive(Debug, Serialize, Classified)]
pub struct Notice {
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<Label<Words>>,
    event: Event,
}

impl Notice {
    /// The notice of `event` for the rule `rule`.
    pub fn new(rule: Option<Label<Words>>, event: Event) -> Self {
        Self { rule, event }
    }
}

/// The typed event of a [`Notice`]. Each variant is made only from an
/// admitted job's line, by a typed constructor.
#[derive(Debug, Serialize, Classified)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    /// A status line, as [`ExportLine::of`] types it.
    Status(ExportLine<SidecarJob, Words>),
    /// An SLA breach, as [`SlaNotice::of`] types it. Its summary stays here.
    Sla(SlaNotice),
    /// An experiment-ledger line, as [`ledger::ledger_notice`] types it.
    Ledger(ledger::LedgerNotice),
}

/// The bytes an off-box sink may send: the JSON of a [`Notice`], and
/// nothing else. Only this crate makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OffBoxBody(String);

impl OffBoxBody {
    fn of(notice: &Notice) -> Option<Self> {
        blut_types::cloud::gatekeeper::to_string(notice)
            .ok()
            .map(Self)
    }

    /// The JSON.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// What a sink is handed: the local message for a local sink, the typed
/// body for an off-box one.
#[derive(Clone, Copy, Debug)]
pub enum Payload<'a> {
    Local(&'a NotificationEnvelope),
    OffBox(&'a OffBoxBody),
}

/// One notification: its local message and, when its job is admitted, the
/// body an off-box sink may send.
#[derive(Clone, Debug)]
pub struct Notification {
    local: NotificationEnvelope,
    export: Option<OffBoxBody>,
}

impl Notification {
    /// A notification with the local message `local`, and the off-box body
    /// of `notice` when there is one.
    pub fn new(local: NotificationEnvelope, notice: Option<&Notice>) -> Self {
        Self {
            local,
            export: notice.and_then(OffBoxBody::of),
        }
    }

    /// A notification for local sinks only: what free text becomes.
    pub fn local(local: NotificationEnvelope) -> Self {
        Self {
            local,
            export: None,
        }
    }

    /// The local message.
    pub fn envelope(&self) -> &NotificationEnvelope {
        &self.local
    }

    /// The off-box body, when it has one.
    pub fn export(&self) -> Option<&OffBoxBody> {
        self.export.as_ref()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotifyError {
    /// An off-box sink, and nothing typed of an admitted job to send it.
    Held,
    Sink(String),
}

impl std::fmt::Display for NotifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Held => f.write_str(
                "notification held on this machine: an off-box sink takes only a typed notice \
                 of a job known to be open",
            ),
            Self::Sink(message) => write!(f, "notification sink failed: {message}"),
        }
    }
}

impl std::error::Error for NotifyError {}

pub trait NotifySink {
    fn boundary(&self) -> SinkBoundary;
    /// Deliver what [`deliver`] handed it. Error strings may reach logs or
    /// stderr and therefore must never contain payload data.
    fn send(&mut self, payload: Payload<'_>) -> Result<(), String>;
}

/// Deliver through exactly one chokepoint. A local sink gets the local
/// message; an off-box sink gets the typed body, or nothing.
pub fn deliver(sink: &mut dyn NotifySink, notification: &Notification) -> Result<(), NotifyError> {
    let payload = match sink.boundary() {
        SinkBoundary::Local => Payload::Local(&notification.local),
        SinkBoundary::OffBox => {
            Payload::OffBox(notification.export.as_ref().ok_or(NotifyError::Held)?)
        }
    };
    sink.send(payload).map_err(NotifyError::Sink)
}

// ── SLA breaches → notifications (ADR 0094) ─────────────────────────

/// The local message of an SLA breach: its tenant (the default tenant when
/// it is not canonical), its summary, and Restricted unless `export` (the
/// breach leaves the box typed).
pub fn breach_envelope(breach: &SlaBreach, export: bool) -> NotificationEnvelope {
    let label = breach.tenant.as_str();
    let tenant = Tenant::parse(label).filter(|t| label.is_empty() || t.to_string() == label);
    NotificationEnvelope {
        tenant: tenant.unwrap_or_default(),
        data_class: if export {
            DataClass::Internal
        } else {
            DataClass::Restricted
        },
        summary: breach.summary.clone(),
    }
}

/// Whether `name` can name a job directory: no separator, no traversal.
pub(crate) fn safe_job_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0'])
}

/// Read `sla.jsonl` breach rows (absent file ⇒ no breaches). Malformed lines are
/// skipped, never fatal — a partially-written tail can't stall the notifier.
pub fn read_breaches(path: &std::path::Path) -> std::io::Result<Vec<SlaBreach>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text
            .lines()
            .filter_map(|l| SlaBreach::from_line(l).ok())
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

/// Route each breach to `sink` through the chokepoint. A breach leaves the
/// box only typed ([`SlaNotice`]), and only for a job `custodian` admits in
/// `jobs_dir`; a local sink gets its summary. Returns the count delivered:
/// a held breach is not a delivery. A sink failure propagates.
pub fn notify_breaches(
    sink: &mut dyn NotifySink,
    breaches: &[SlaBreach],
    jobs_dir: &std::path::Path,
    custodian: &mut custody::Custodian,
) -> Result<usize, NotifyError> {
    let mut delivered = 0;
    for breach in breaches {
        let notice = breach_notice(breach, jobs_dir, custodian);
        let notification = Notification::new(
            breach_envelope(breach, notice.is_some()),
            notice
                .map(|notice| Notice::new(None, Event::Sla(notice)))
                .as_ref(),
        );
        match deliver(sink, &notification) {
            Ok(()) => delivered += 1,
            Err(NotifyError::Held) => {}
            Err(other) => return Err(other),
        }
    }
    Ok(delivered)
}

/// The typed notice of `breach`, when its job, in `jobs_dir`, is admitted
/// and the breach may leave ([`SlaNotice::of`]).
pub(crate) fn breach_notice(
    breach: &SlaBreach,
    jobs_dir: &std::path::Path,
    custodian: &mut custody::Custodian,
) -> Option<SlaNotice> {
    let job = custodian.admit(jobs_dir, &breach.job_id)?;
    SlaNotice::of(job, breach)
}

/// A sink that pipes its payload to a command's stdin — the `exec` escape
/// hatch (ADR 0094): the local message's JSON for a `Local` sink, the typed
/// body for an `OffBox` one. Nothing touches argv. The boundary is declared
/// at construction (an exec target that reaches off-box, e.g. a
/// curl-to-Slack wrapper, is `OffBox`; a local logger is `Local`).
pub struct ExecSink {
    program: std::ffi::OsString,
    args: Vec<std::ffi::OsString>,
    boundary: SinkBoundary,
}

impl ExecSink {
    pub fn new(
        program: impl Into<std::ffi::OsString>,
        args: Vec<std::ffi::OsString>,
        boundary: SinkBoundary,
    ) -> Self {
        Self {
            program: program.into(),
            args,
            boundary,
        }
    }
}

impl NotifySink for ExecSink {
    fn boundary(&self) -> SinkBoundary {
        self.boundary
    }

    fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
        use std::io::Write as _;
        let body = match (self.boundary, payload) {
            (SinkBoundary::Local, Payload::Local(envelope)) => {
                serde_json::to_vec(envelope).map_err(|e| e.to_string())?
            }
            (_, Payload::OffBox(body)) => body.as_str().as_bytes().to_vec(),
            (SinkBoundary::OffBox, Payload::Local(_)) => {
                return Err("an off-box exec sink takes only a typed notice".into());
            }
        };
        let mut child = std::process::Command::new(&self.program)
            .args(&self.args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("spawn {:?}: {e}", self.program))?;
        let write_result = child
            .stdin
            .take()
            .ok_or_else(|| "no stdin pipe".to_string())?
            .write_all(&body);
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("exec sink exited with {status}"));
        }
        // A successful command may deliberately exit without reading stdin
        // (`true` is the minimal example). Its early close races the parent
        // write and can report BrokenPipe even though delivery completed by the
        // sink's declared exit-status contract. Other write failures remain
        // observable after successful termination.
        match write_result {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            Err(error) => Err(error.to_string()),
        }
    }
}

/// How the sidecar reads a job's custody (docs/EXPORT_BOUNDARY.md §9): by
/// [`JobCustody::of_record`](blut_types::trust::JobCustody::of_record) over
/// its v2 record, its log, its tenant marker and the sweep's
/// `custody-validated.json`, and from a held job, `blut export sweep
/// --quick` at most once per poll interval (O14).
pub mod custody {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use blut_types::trust::{
        CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA, CustodyFile, CustodyValidated, FileRead,
        JobCustody, RecordCustody, SidecarJob, StatIdentity, StatRead,
    };

    /// How long one `blut export sweep --quick` may run.
    pub const SWEEP_TIMEOUT: Duration = Duration::from_secs(30);

    /// The stat identity of `path` (following a link), as the sweep records
    /// it in `custody-validated.json`: device, inode, size and mtime in
    /// nanoseconds.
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
    /// job id), with the validation in `data_dir`. No data directory holds
    /// every job.
    pub fn of_job(job_dir: &Path, data_dir: Option<&Path>) -> RecordCustody {
        let job_id = job_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let mut read = |file: CustodyFile| match (file, data_dir) {
            (CustodyFile::Validated, None) => FileRead::Missing,
            (file, data_dir) => FileRead::of(std::fs::read_to_string(
                file.path(job_dir, data_dir.unwrap_or(Path::new(""))),
            )),
        };
        JobCustody::of_record(job_id, &mut read, &stat)
    }

    /// Whether `<data_dir>/custody-validated.json` reads, names a store file
    /// and still matches every file it names: the last check
    /// [`JobCustody::of_record`] makes.
    pub fn validation_fresh(data_dir: Option<&Path>) -> bool {
        let Some(text) =
            data_dir.and_then(|dir| std::fs::read_to_string(dir.join(CUSTODY_VALIDATED)).ok())
        else {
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

    /// The sidecar's reader of job custody: the data directory the
    /// validation is in, and the sweeper a held job may run.
    #[derive(Clone, Debug, Default)]
    pub struct Custodian {
        data_dir: Option<PathBuf>,
        sweeper: Option<Sweeper>,
    }

    impl Custodian {
        /// A custodian reading the validation in `data_dir`. `None` holds
        /// every job.
        pub fn new(data_dir: Option<PathBuf>) -> Self {
            Self {
                data_dir,
                sweeper: None,
            }
        }

        /// Run `sweeper` from a held job whose validation is stale or does
        /// not cover it.
        pub fn sweeper(mut self, sweeper: Sweeper) -> Self {
            self.sweeper = Some(sweeper);
            self
        }

        /// The custody of the job in `job_dir`. A job held only because
        /// the validation is stale, or does not cover it (launched since
        /// the last sweep), runs the sweep, when it is due, and is read
        /// again after it.
        pub fn job(&mut self, job_dir: &Path) -> RecordCustody {
            let data_dir = self.data_dir.as_deref();
            let custody = of_job(job_dir, data_dir);
            if custody.job().is_some() || (!custody.awaits_sweep() && validation_fresh(data_dir)) {
                return custody;
            }
            let swept = self
                .sweeper
                .as_mut()
                .is_some_and(|sweeper| sweeper.run(Instant::now()));
            if swept {
                of_job(job_dir, data_dir)
            } else {
                custody
            }
        }

        /// Whether the sweep's validation is fresh now. A stale one runs
        /// the sweep, when it is due, and is read again after it.
        pub fn fresh(&mut self) -> bool {
            if self.validation_fresh() {
                return true;
            }
            self.sweeper
                .as_mut()
                .is_some_and(|sweeper| sweeper.run(Instant::now()))
                && self.validation_fresh()
        }

        /// Whether the sweep's validation is fresh now, without a sweep.
        pub fn validation_fresh(&self) -> bool {
            validation_fresh(self.data_dir.as_deref())
        }

        /// The job `job_id` in `jobs_dir`, when it is admitted.
        pub fn admit(&mut self, jobs_dir: &Path, job_id: &str) -> Option<SidecarJob> {
            if !crate::safe_job_name(job_id) {
                return None;
            }
            self.job(&jobs_dir.join(job_id)).job().cloned()
        }
    }
}

/// A v2 custody world on disk, for the sidecar's tests: an Open job's
/// record, tenant marker and log, and the sweep's validation of one store
/// file.
#[cfg(test)]
pub(crate) mod fixture {
    use std::path::{Path, PathBuf};

    use blut_types::trust::{
        CUSTODY_LOG, CUSTODY_MARKER, CUSTODY_RECORD, CUSTODY_SCHEMA_V2, CUSTODY_VALIDATED,
        CUSTODY_VALIDATED_SCHEMA, CUSTODY_WORD_V2, CustodyRecordV2, CustodyValidated,
        FileFingerprint, Grant, LaunchBase, LogEntry, Reason, ReasonCode, StatRead, StoreEpoch,
        TENANT_MARKER, VerdictWord,
    };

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
            let stat = |path: &Path| match crate::custody::stat(path) {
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

        /// Leave `job` out of the validation, as of a job launched since the
        /// last sweep.
        pub fn uncover(&self, job: &str) {
            let path = self.data().join(CUSTODY_VALIDATED);
            let mut validated: CustodyValidated =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            validated.jobs.retain(|covered| covered != job);
            std::fs::write(&path, serde_json::to_vec(&validated).unwrap()).unwrap();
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

        /// The job `job` of `tenant` with a v2 record of `verdict`.
        pub fn v2_job(&self, job: &str, tenant: &str, verdict: VerdictWord) -> PathBuf {
            let dir = self.job(job);
            std::fs::create_dir_all(&dir).unwrap();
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
            std::fs::write(dir.join(TENANT_MARKER), tenant).unwrap();
            std::fs::write(dir.join(CUSTODY_MARKER), CUSTODY_WORD_V2).unwrap();
            self.cover(job);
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
    /// name, a world, and the job it holds.
    pub fn held_cases() -> Vec<(&'static str, World, &'static str)> {
        let legacy_job = "20261201-120000-000000001";
        let mut cases = Vec::new();
        // No record at all.
        let w = World::new();
        std::fs::create_dir_all(w.job(JOB)).unwrap();
        std::fs::write(w.job(JOB).join(TENANT_MARKER), "research/dev").unwrap();
        cases.push(("a missing record", w, JOB));
        // A legacy job, judged open by the old markers.
        let w = World::new();
        std::fs::create_dir_all(w.job(legacy_job)).unwrap();
        std::fs::write(w.job(legacy_job).join(TENANT_MARKER), "research/dev").unwrap();
        std::fs::write(w.job(legacy_job).join(CUSTODY_MARKER), "internal").unwrap();
        cases.push(("a legacy job", w, legacy_job));
        // The word `internal` without a v2 record.
        let w = World::new();
        std::fs::create_dir_all(w.job(JOB)).unwrap();
        std::fs::write(w.job(JOB).join(TENANT_MARKER), "research/dev").unwrap();
        std::fs::write(w.job(JOB).join(CUSTODY_MARKER), "internal").unwrap();
        cases.push(("the word internal without a v2 record", w, JOB));
        // A Revoked log.
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        w.revoke(JOB);
        cases.push(("a Revoked log", w, JOB));
        // A stale validation: the registry changed after it.
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::write(w.registry(), b"registry, changed").unwrap();
        cases.push(("a stale custody-validated.json", w, JOB));
        // A missing validation.
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::remove_file(w.data().join(CUSTODY_VALIDATED)).unwrap();
        cases.push(("a missing custody-validated.json", w, JOB));
        // A `-wal` that appeared after the validation.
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
    use blut_types::sla::SlaKind;
    use blut_types::trust::VerdictWord;

    /// R2.11: the sidecar ran `blut export sweep --quick` with its stdout
    /// and stderr discarded and its exit ignored, so a CLI without the
    /// command (the `blut` on the `PATH` predates it), a sweep that failed
    /// and one killed at its timeout went unseen while every job stayed
    /// held. Each is reported, and kept as the last failure; a CLI without
    /// `export sweep` is found at startup.
    #[cfg(unix)]
    #[test]
    fn a_failed_sweep_is_reported_in_notify() {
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

    struct CountingSink {
        boundary: SinkBoundary,
        seen: Vec<String>,
    }

    impl NotifySink for CountingSink {
        fn boundary(&self) -> SinkBoundary {
            self.boundary
        }

        fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
            self.seen.push(match payload {
                Payload::Local(envelope) => envelope.summary.clone(),
                Payload::OffBox(body) => body.as_str().to_string(),
            });
            Ok(())
        }
    }

    fn sink(boundary: SinkBoundary) -> CountingSink {
        CountingSink {
            boundary,
            seen: Vec::new(),
        }
    }

    fn envelope(tenant: &str, data_class: DataClass) -> NotificationEnvelope {
        NotificationEnvelope {
            tenant: Tenant::parse(tenant).unwrap(),
            data_class,
            summary: "patient-name-must-not-leak".into(),
        }
    }

    /// Free text never reaches an off-box sink, whatever its tenant and
    /// class say; a local sink takes it.
    #[test]
    fn free_text_reaches_local_sinks_only() {
        for envelope in [
            envelope("clinical/prod", DataClass::Public),
            envelope("research/dev", DataClass::Restricted),
            envelope("research/dev", DataClass::Internal),
        ] {
            let mut off = sink(SinkBoundary::OffBox);
            let error = deliver(&mut off, &Notification::local(envelope.clone())).unwrap_err();
            assert_eq!(error, NotifyError::Held);
            assert!(off.seen.is_empty());
            assert!(!error.to_string().contains(&envelope.summary));
            assert!(!error.to_string().contains("research"));
            let mut local = sink(SinkBoundary::Local);
            deliver(&mut local, &Notification::local(envelope)).unwrap();
            assert_eq!(local.seen, ["patient-name-must-not-leak"]);
        }
    }

    /// A breach as the producer writes it: Restricted, and `admitted` when
    /// its export boundary admitted the job.
    fn breach(job: &str, tenant: &str, admitted: bool) -> SlaBreach {
        SlaBreach {
            rule: "cap".into(),
            kind: SlaKind::MaxRuntime,
            job_id: job.into(),
            tenant: tenant.into(),
            data_class: DataClass::Restricted,
            observed_secs: 4200,
            limit_secs: 3600,
            summary: format!("max_runtime breach on job {job}: 4200s vs limit 3600s"),
            detected_unix: 1,
            admitted,
        }
    }

    /// G2: a breach of a withheld or tightened job stays local, whatever the
    /// producer judged; an open one is posted typed, with no summary text.
    /// So does a breach the producer did not admit, and a breach written
    /// before `admitted`, whatever its class.
    #[test]
    fn sla_breach_of_a_withheld_or_tightened_job_stays_local() {
        use crate::fixture::{JOB, World};
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let withheld = "20261224-120000-000000002";
        w.v2_job(withheld, "research/dev", VerdictWord::Restricted);
        let tightened = "20261224-120000-000000003";
        w.v2_job(tightened, "research/dev", VerdictWord::Open);
        w.revoke(tightened);
        let mut custodian = custody::Custodian::new(Some(w.data()));
        let unjudged = SlaBreach {
            data_class: DataClass::Internal,
            ..breach(JOB, "research/dev", false)
        };
        for (case, held) in [
            ("withheld", breach(withheld, "research/dev", true)),
            ("tightened", breach(tightened, "research/dev", true)),
            (
                "no job",
                breach("20261224-120000-000000009", "research/dev", true),
            ),
            ("producer", breach(JOB, "research/dev", false)),
            ("written before admitted", unjudged),
            ("other tenant", breach(JOB, "research/other", true)),
            ("path", breach("../x", "research/dev", true)),
        ] {
            let mut off = sink(SinkBoundary::OffBox);
            let sent = notify_breaches(
                &mut off,
                std::slice::from_ref(&held),
                &w.jobs(),
                &mut custodian,
            );
            assert_eq!(sent, Ok(0), "{case}");
            assert!(off.seen.is_empty(), "{case}");
            let mut local = sink(SinkBoundary::Local);
            notify_breaches(
                &mut local,
                std::slice::from_ref(&held),
                &w.jobs(),
                &mut custodian,
            )
            .unwrap();
            assert_eq!(local.seen, [held.summary], "{case}");
        }
        let open = breach(JOB, "research/dev", true);
        let mut off = sink(SinkBoundary::OffBox);
        assert_eq!(
            notify_breaches(&mut off, &[open], &w.jobs(), &mut custodian),
            Ok(1)
        );
        assert_eq!(
            off.seen,
            [format!(
                r#"{{"event":{{"sla":{{"rule":"cap","kind":"max_runtime","job":"{JOB}","observed":4200,"limit":3600}}}}}}"#
            )]
        );
        assert!(!off.seen[0].contains("breach on job"));
    }

    #[test]
    fn exec_sink_delivers_on_success_and_errors_on_failure() {
        // `true` exits 0 (delivered); `false` exits 1 (sink error). Both read
        // the payload from stdin, never argv.
        let local = || Notification::local(envelope("shared", DataClass::Internal));
        let mut ok = ExecSink::new("true", vec![], SinkBoundary::Local);
        deliver(&mut ok, &local()).unwrap();
        let mut bad = ExecSink::new("false", vec![], SinkBoundary::Local);
        assert!(deliver(&mut bad, &local()).is_err());
    }

    /// The custody glue reads what the seam's `of_record` asks for: an Open
    /// v2 job is admitted, and each acceptance case holds it.
    #[test]
    fn of_record_admits_an_open_job_and_holds_each_case() {
        use crate::fixture::{JOB, World, held_cases};
        let w = World::new();
        let dir = w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let open = custody::of_job(&dir, Some(&w.data()));
        assert_eq!(open.job().map(SidecarJob::id), Some(JOB));
        assert!(custody::validation_fresh(Some(&w.data())));
        assert!(custody::of_job(&dir, None).job().is_none());
        for (case, w, job) in held_cases() {
            assert!(
                custody::of_job(&w.job(job), Some(&w.data()))
                    .job()
                    .is_none(),
                "{case}"
            );
        }
    }
}
