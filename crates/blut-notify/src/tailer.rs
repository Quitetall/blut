// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Durable `status.jsonl` / `sla.jsonl` / `exp-ledger.jsonl` tailer and rule
//! router (ADR 0094).
//!
//! Each line reaches local sinks as a summary. It reaches an off-box sink
//! only as a typed [`Notice`] of a job [`Custodian`] admits: a status line
//! as an [`ExportLine`], a breach as an `SlaNotice`, a ledger line as a
//! [`LedgerNotice`](crate::ledger::LedgerNotice) (docs/EXPORT_BOUNDARY.md
//! §8, §9).

use std::io::{Read as _, Seek as _};

use blut_types::cloud::{ExportLine, Label};
use blut_types::sla::SlaBreach;
use blut_types::trust::DataClass;
use serde::{Deserialize, Serialize};

use crate::config::{NotifyConfig, NotifyRule, NotifySource};
use crate::custody::Custodian;
use crate::{
    Event, Notice, Notification, NotificationEnvelope, NotifyError, NotifySink, Words, deliver,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunReport {
    pub lines_read: usize,
    pub matched: usize,
    pub delivered: usize,
    pub custody_refused: usize,
    pub malformed: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct CursorFile {
    #[serde(default)]
    file: std::collections::BTreeMap<String, Cursor>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Cursor {
    identity: String,
    offset: u64,
}

struct LockGuard {
    #[cfg(unix)]
    _file: nix::fcntl::Flock<std::fs::File>,
    /// Windows has no `flock`; the file is opened with share mode 0, so the
    /// open HANDLE itself is the exclusive lock (a second opener gets a
    /// sharing violation) until this guard drops.
    #[cfg(windows)]
    _file: std::fs::File,
}

/// One notifier process. Holds an exclusive cursor lock for its lifetime so two
/// daemons cannot race delivery from the same durable offset ledger.
pub struct Notifier {
    rules: Vec<NotifyRule>,
    /// The rule names: what a notice may call its rule.
    rule_names: Words,
    /// The stage names the rules match on: the stages a status notice may
    /// name.
    stages: Words,
    sinks: std::collections::HashMap<String, Box<dyn NotifySink>>,
    cursors: CursorFile,
    cursor_path: std::path::PathBuf,
    include_error_text: bool,
    ledger: Option<std::path::PathBuf>,
    custodian: Custodian,
    _lock: LockGuard,
}

impl Notifier {
    pub fn open(config: NotifyConfig, cursor_path: std::path::PathBuf) -> Result<Self, String> {
        let mut sinks = std::collections::HashMap::new();
        for spec in &config.sink {
            sinks.insert(spec.name().to_string(), crate::sinks::build_sink(spec)?);
        }
        Self::with_sinks(config.rule, sinks, cursor_path)
    }

    /// Put an event's error text in status summaries, and a verdict's reason
    /// text (why it rejected or could not decide, its cautions) in ledger
    /// summaries. Off by default: both are free-form and can hold paths,
    /// names or credentials. Summaries reach local sinks only, and
    /// restricted data never carries either, whatever this says.
    pub fn include_error_text(mut self, include: bool) -> Self {
        self.include_error_text = include;
        self
    }

    /// Also tail the experiment ledger at `path` (`exp-ledger.jsonl`), for
    /// rules with `source = "ledger"`. `None`, the default, reads no ledger.
    /// It shares the cursor file and the delivery guarantee of the other
    /// sources: at least once.
    pub fn ledger(mut self, path: Option<std::path::PathBuf>) -> Self {
        self.ledger = path;
        self
    }

    /// Read each job's custody with `custodian`: the data directory its
    /// validation is in, and the sweep a held job runs. The default holds
    /// every job.
    pub fn custodian(mut self, custodian: Custodian) -> Self {
        self.custodian = custodian;
        self
    }

    fn with_sinks(
        rules: Vec<NotifyRule>,
        sinks: std::collections::HashMap<String, Box<dyn NotifySink>>,
        cursor_path: std::path::PathBuf,
    ) -> Result<Self, String> {
        if let Some(parent) = cursor_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|_| "create notification state directory".to_string())?;
        }
        let lock_path = cursor_path.with_extension("lock");
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt as _;
            // Share mode 0: no other handle may open the lock file while this
            // one is live. That is the exclusive, non-blocking lock.
            options.share_mode(0);
        }
        let lock_file = options.open(&lock_path).map_err(|error| {
            format!(
                "notification cursor {} lock is unavailable: {error}",
                cursor_path.display()
            )
        })?;
        #[cfg(unix)]
        let lock_file =
            nix::fcntl::Flock::lock(lock_file, nix::fcntl::FlockArg::LockExclusiveNonblock)
                .map_err(|_| {
                    format!(
                        "notification cursor {} is already locked",
                        cursor_path.display()
                    )
                })?;
        let cursors = match std::fs::read(&cursor_path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|_| "parse notification cursor state".to_string())?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => CursorFile::default(),
            Err(_) => return Err("read notification cursor state".to_string()),
        };
        let rule_names = Words::new(rules.iter().map(|rule| rule.name.clone()));
        let stages = Words::new(rules.iter().flat_map(|rule| {
            std::iter::once((&rule.field, &rule.equals))
                .chain(rule.also.iter().map(|also| (&also.field, &also.equals)))
                .filter(|(field, _)| *field == "stage_name")
                .map(|(_, equals)| equals.clone())
        }));
        Ok(Self {
            rules,
            rule_names,
            stages,
            sinks,
            cursors,
            cursor_path,
            include_error_text: false,
            ledger: None,
            custodian: Custodian::default(),
            _lock: LockGuard { _file: lock_file },
        })
    }

    /// Process every newly-completed line and durably advance cursors only
    /// after all matching deliveries succeed. A crash may replay a delivered
    /// line (at-least-once); it cannot silently skip an undelivered line.
    pub fn run_once(
        &mut self,
        jobs_dir: &std::path::Path,
        sla_path: &std::path::Path,
    ) -> Result<RunReport, String> {
        let before = self.cursors.clone();
        match self.run_once_inner(jobs_dir, sla_path) {
            Ok(report) => Ok(report),
            Err(error) => {
                // A long-running process must retry the same line after a sink
                // failure just like a restarted process would from disk.
                self.cursors = before;
                Err(error)
            }
        }
    }

    fn run_once_inner(
        &mut self,
        jobs_dir: &std::path::Path,
        sla_path: &std::path::Path,
    ) -> Result<RunReport, String> {
        let mut report = RunReport::default();
        let mut jobs: Vec<std::path::PathBuf> = match std::fs::read_dir(jobs_dir) {
            Ok(entries) => entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(_) => return Err("read jobs directory".to_string()),
        };
        jobs.sort();
        for job_dir in jobs {
            let Some(job_id) = job_dir
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
            else {
                continue;
            };
            let mut lines = Vec::new();
            for status_path in [job_dir.join("status.jsonl.1"), job_dir.join("status.jsonl")] {
                lines.extend(self.read_new_lines(&status_path)?);
            }
            if lines.is_empty() {
                continue;
            }
            // The job's custody, by its v2 record (§9): its tenant marker,
            // and the job when it may leave the box.
            let custody = self.custodian.job(&job_dir);
            let tenant = custody.tenant().cloned().unwrap_or_default();
            for line in lines {
                report.lines_read += 1;
                let value: serde_json::Value = match serde_json::from_str(&line) {
                    Ok(value) => value,
                    Err(_) => {
                        report.malformed += 1;
                        continue;
                    }
                };
                let marked_restricted = value.get("data_class").is_some_and(|class| {
                    class
                        .as_str()
                        .map(DataClass::from_marker)
                        .is_none_or(|class| class == DataClass::Restricted)
                });
                let job = custody.job().filter(|_| !marked_restricted);
                let class = if job.is_some() {
                    DataClass::Internal
                } else {
                    DataClass::Restricted
                };
                let local = NotificationEnvelope {
                    tenant: tenant.clone(),
                    data_class: class,
                    summary: status_summary(&job_id, &value, class, self.include_error_text),
                };
                let stages = &self.stages;
                route(
                    &self.rules,
                    &self.rule_names,
                    &mut self.sinks,
                    NotifySource::Status,
                    &value,
                    &local,
                    &|| {
                        job.and_then(|job| ExportLine::of(job.clone(), &value, stages))
                            .map(Event::Status)
                    },
                    &mut report,
                )?;
            }
        }

        for line in self.read_new_lines(sla_path)? {
            report.lines_read += 1;
            let breach = match SlaBreach::from_line(&line) {
                Ok(breach) => breach,
                Err(_) => {
                    report.malformed += 1;
                    continue;
                }
            };
            let value = serde_json::to_value(&breach)
                .map_err(|_| "serialize SLA breach for matching".to_string())?;
            // The producer judged the breach by the export boundary; it
            // leaves only typed, for a job `of_record` admits too (G2).
            let job = self.custodian.admit(jobs_dir, &breach.job_id);
            let export = job
                .clone()
                .and_then(|job| blut_types::sla::SlaNotice::of(job, &breach))
                .is_some();
            let local = crate::breach_envelope(&breach, export);
            route(
                &self.rules,
                &self.rule_names,
                &mut self.sinks,
                NotifySource::Sla,
                &value,
                &local,
                &|| {
                    job.clone()
                        .and_then(|job| blut_types::sla::SlaNotice::of(job, &breach))
                        .map(Event::Sla)
                },
                &mut report,
            )?;
        }

        if let Some(ledger) = self.ledger.clone() {
            for line in self.read_new_lines(&ledger)? {
                report.lines_read += 1;
                let value = match serde_json::from_str::<serde_json::Value>(&line) {
                    Ok(value) if value.is_object() => value,
                    _ => {
                        report.malformed += 1;
                        continue;
                    }
                };
                let (tenant, class) = crate::ledger::ledger_custody(&value);
                let custodian = &mut self.custodian;
                let notice =
                    crate::ledger::ledger_notice(&value, &mut |job| custodian.admit(jobs_dir, job));
                let local = NotificationEnvelope {
                    summary: crate::ledger::ledger_summary(
                        &value,
                        &tenant,
                        class,
                        self.include_error_text,
                    ),
                    tenant,
                    data_class: if notice.is_some() {
                        class
                    } else {
                        DataClass::Restricted
                    },
                };
                route(
                    &self.rules,
                    &self.rule_names,
                    &mut self.sinks,
                    NotifySource::Ledger,
                    &value,
                    &local,
                    &|| notice.clone().map(Event::Ledger),
                    &mut report,
                )?;
            }
        }

        self.save_cursors()?;
        Ok(report)
    }

    fn read_new_lines(&mut self, path: &std::path::Path) -> Result<Vec<String>, String> {
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => return Ok(Vec::new()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(_) => return Err(format!("stat notification source {}", path.display())),
        };
        let key = path.to_string_lossy().into_owned();
        let identity = file_identity(&metadata);
        // Rotation renames `status.jsonl` to `status.jsonl.1`. Carry the
        // inode/file-identity cursor across that path change so rotation does
        // not systematically redeliver the entire old stream.
        let inherited_offset = self
            .cursors
            .file
            .values()
            .filter(|cursor| cursor.identity == identity)
            .map(|cursor| cursor.offset)
            .max()
            .unwrap_or(0);
        let cursor = self.cursors.file.entry(key).or_default();
        if cursor.identity != identity {
            cursor.identity = identity;
            cursor.offset = inherited_offset;
        }
        if cursor.offset > metadata.len() {
            cursor.offset = 0; // copy-truncate or corrupt/stale cursor
        }
        let mut file = std::fs::File::open(path)
            .map_err(|_| format!("open notification source {}", path.display()))?;
        file.seek(std::io::SeekFrom::Start(cursor.offset))
            .map_err(|_| format!("seek notification source {}", path.display()))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|_| format!("read notification source {}", path.display()))?;
        let Some(last_newline) = bytes.iter().rposition(|byte| *byte == b'\n') else {
            return Ok(Vec::new()); // keep incomplete tail for next poll
        };
        let complete = &bytes[..=last_newline];
        let text = std::str::from_utf8(complete)
            .map_err(|_| format!("notification source {} is not UTF-8", path.display()))?;
        cursor.offset += complete.len() as u64;
        Ok(text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(str::to_string)
            .collect())
    }

    fn save_cursors(&self) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(&self.cursors)
            .map_err(|_| "serialize notification cursor state".to_string())?;
        let temp = self.cursor_path.with_extension("tmp");
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options
            .open(&temp)
            .map_err(|_| "write notification cursor state".to_string())?;
        use std::io::Write as _;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|_| "sync notification cursor state".to_string())?;
        std::fs::rename(&temp, &self.cursor_path)
            .map_err(|_| "replace notification cursor state".to_string())
    }
}

/// Route one line to the sinks of every rule that matches it: each sink
/// gets `local`, prefixed with the rule, when it is local, and the notice
/// of `event()` when it is off-box and `event()` gives one. A held
/// delivery counts as `custody_refused`.
#[allow(clippy::too_many_arguments)]
fn route(
    rules: &[NotifyRule],
    rule_names: &Words,
    sinks: &mut std::collections::HashMap<String, Box<dyn NotifySink>>,
    source: NotifySource,
    value: &serde_json::Value,
    local: &NotificationEnvelope,
    event: &dyn Fn() -> Option<Event>,
    report: &mut RunReport,
) -> Result<(), String> {
    for rule in rules {
        if !rule.matches(source, value) {
            continue;
        }
        report.matched += 1;
        let mut envelope = local.clone();
        envelope.summary = format!("rule '{}': {}", rule.name, local.summary);
        let notice = event().map(|event| Notice::new(Label::lookup(rule_names, &rule.name), event));
        let notification = Notification::new(envelope, notice.as_ref());
        for name in &rule.sinks {
            let sink = sinks
                .get_mut(name)
                .ok_or_else(|| format!("rule references unavailable sink {name:?}"))?;
            match deliver(sink.as_mut(), &notification) {
                Ok(()) => report.delivered += 1,
                Err(NotifyError::Held) => report.custody_refused += 1,
                Err(NotifyError::Sink(error)) => {
                    return Err(format!("sink {name:?} failed: {error}"));
                }
            }
        }
    }
    Ok(())
}

/// The longest error excerpt a status summary carries, in characters.
const SUMMARY_ERROR_MAX_CHARS: usize = 200;
/// The longest event kind or stage name a status summary carries.
const SUMMARY_NAME_MAX_CHARS: usize = 64;

/// A status line's summary, for local sinks only: the job, the event kind,
/// the stage that emitted it, and its error (`error`, else `reason`) cut to
/// [`SUMMARY_ERROR_MAX_CHARS`].
///
/// Error text is free-form: a trainer's message can name a file, a subject, a
/// record or a credential. It is included only when the operator opted in
/// (`--include-error-text`) and the line's `class` is not Restricted (its job
/// is admitted and the line is not marked restricted); otherwise it is
/// withheld, so a restricted summary stays the operational identity (job,
/// kind, stage). Control characters are replaced, so a line cannot forge
/// extra lines in a sink's message.
fn status_summary(
    job_id: &str,
    value: &serde_json::Value,
    class: DataClass,
    include_error_text: bool,
) -> String {
    let field = |name: &str| value.get(name).and_then(serde_json::Value::as_str);
    let mut summary = format!("status event for job {job_id}");
    if let Some(kind) = field("kind") {
        summary.push_str(&format!(": {}", excerpt(kind, SUMMARY_NAME_MAX_CHARS)));
    }
    if let Some(stage) = field("stage_name") {
        summary.push_str(&format!(
            " in stage '{}'",
            excerpt(stage, SUMMARY_NAME_MAX_CHARS)
        ));
    }
    if let Some(error) = field("error").or_else(|| field("reason")) {
        if class == DataClass::Restricted {
            summary.push_str(" (error withheld: restricted data)");
        } else if include_error_text {
            summary.push_str(&format!(" — {}", excerpt(error, SUMMARY_ERROR_MAX_CHARS)));
        } else {
            summary.push_str(" (error withheld: --include-error-text is off)");
        }
    }
    summary
}

/// `text` with control characters replaced by spaces, cut to `max` characters
/// (an ellipsis marks a cut).
pub(crate) fn excerpt(text: &str, max: usize) -> String {
    let clean: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = clean.trim();
    if clean.chars().count() <= max {
        return clean.to_string();
    }
    let mut cut: String = clean.chars().take(max.saturating_sub(1)).collect();
    cut.push('…');
    cut
}

#[cfg(unix)]
fn file_identity(metadata: &std::fs::Metadata) -> String {
    use std::os::unix::fs::MetadataExt as _;
    format!("{}:{}", metadata.dev(), metadata.ino())
}

#[cfg(not(unix))]
fn file_identity(metadata: &std::fs::Metadata) -> String {
    let modified = metadata
        .modified()
        .ok()
        .and_then(|instant| instant.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{}:{modified}", metadata.len())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use blut_types::trust::VerdictWord;

    use super::*;
    use crate::fixture::{JOB, World, held_cases};
    use crate::{Payload, SinkBoundary};

    /// What a sink was handed: the local summary, or the off-box body.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Seen {
        Local(String),
        OffBox(String),
    }

    struct Capture {
        boundary: SinkBoundary,
        seen: Arc<Mutex<Vec<Seen>>>,
    }

    impl NotifySink for Capture {
        fn boundary(&self) -> SinkBoundary {
            self.boundary
        }

        fn send(&mut self, payload: Payload<'_>) -> Result<(), String> {
            self.seen.lock().unwrap().push(match payload {
                Payload::Local(envelope) => Seen::Local(envelope.summary.clone()),
                Payload::OffBox(body) => Seen::OffBox(body.as_str().to_string()),
            });
            Ok(())
        }
    }

    struct FailOnce {
        attempts: Arc<Mutex<usize>>,
    }

    impl NotifySink for FailOnce {
        fn boundary(&self) -> SinkBoundary {
            SinkBoundary::Local
        }

        fn send(&mut self, _payload: Payload<'_>) -> Result<(), String> {
            let mut attempts = self.attempts.lock().unwrap();
            *attempts += 1;
            if *attempts == 1 {
                Err("injected failure".into())
            } else {
                Ok(())
            }
        }
    }

    fn rule(source: NotifySource, field: &str, equals: &str) -> NotifyRule {
        NotifyRule {
            name: "failed".into(),
            source,
            field: field.into(),
            equals: equals.into(),
            sinks: vec!["local".into(), "remote".into()],
            also: Vec::new(),
        }
    }

    fn status_rule() -> NotifyRule {
        rule(NotifySource::Status, "kind", "stage_failed")
    }

    /// A notifier over `w` with one local and one off-box capture sink.
    struct Rig {
        notifier: Notifier,
        local: Arc<Mutex<Vec<Seen>>>,
        remote: Arc<Mutex<Vec<Seen>>>,
    }

    impl Rig {
        fn new(w: &World, rules: Vec<NotifyRule>) -> Self {
            let local = Arc::new(Mutex::new(Vec::new()));
            let remote = Arc::new(Mutex::new(Vec::new()));
            let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
                std::collections::HashMap::new();
            sinks.insert(
                "local".into(),
                Box::new(Capture {
                    boundary: SinkBoundary::Local,
                    seen: local.clone(),
                }),
            );
            sinks.insert(
                "remote".into(),
                Box::new(Capture {
                    boundary: SinkBoundary::OffBox,
                    seen: remote.clone(),
                }),
            );
            let notifier = Notifier::with_sinks(rules, sinks, w.td.path().join("cursor.json"))
                .unwrap()
                .custodian(Custodian::new(Some(w.data())));
            Self {
                notifier,
                local,
                remote,
            }
        }

        fn poll(&mut self, w: &World) -> RunReport {
            self.notifier
                .run_once(&w.jobs(), &w.td.path().join("sla.jsonl"))
                .unwrap()
        }

        fn local(&self) -> Vec<Seen> {
            self.local.lock().unwrap().clone()
        }

        fn remote(&self) -> Vec<Seen> {
            self.remote.lock().unwrap().clone()
        }
    }

    fn append(path: &std::path::Path, line: &str) {
        use std::io::Write as _;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        writeln!(file, "{line}").unwrap();
    }

    const FAILED: &str = r#"{"kind":"stage_failed","node_idx":2,"stage_name":"train","error":"could not read /srv/clinical/ward7/rec.edf"}"#;

    /// E6, G8: each way the sidecars cannot be sure a job is open holds its
    /// status lines on the box; a local sink still gets them. An Open v2
    /// job's line leaves.
    #[test]
    fn of_record_in_each_sidecar() {
        for (case, w, job) in held_cases() {
            append(&w.job(job).join("status.jsonl"), FAILED);
            let mut rig = Rig::new(&w, vec![status_rule()]);
            let report = rig.poll(&w);
            assert_eq!(report.custody_refused, 1, "{case}");
            assert!(rig.remote().is_empty(), "{case}");
            assert_eq!(rig.local().len(), 1, "{case}");
        }
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        append(&w.job(JOB).join("status.jsonl"), FAILED);
        let mut rig = Rig::new(&w, vec![status_rule()]);
        let report = rig.poll(&w);
        assert_eq!((report.delivered, report.custody_refused), (2, 0));
        assert_eq!(rig.remote().len(), 1);
        // A line the job marks restricted stays here, open job or not.
        append(
            &w.job(JOB).join("status.jsonl"),
            r#"{"kind":"stage_failed","data_class":"restricted"}"#,
        );
        assert_eq!(rig.poll(&w).custody_refused, 1);
    }

    /// E1: a status line leaves only as an `ExportLine`: its kind, node,
    /// stage (a stage a rule names) and numbers. A dependency, a path, a
    /// record name or any other text in it never reaches an off-box sink.
    #[test]
    fn status_lines_leave_only_as_export_lines() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let other = "20261224-120000-000000007";
        let line = serde_json::json!({
            "kind": "stage_failed", "node_idx": 2, "stage_name": "train",
            "error": format!("blocked: after:{other} read /srv/clinical/ward7/rec.edf"),
            "reason": "record ward7-alice withheld",
            "detail": {"path": "/srv/clinical/ward7", "record": "ward7-alice"},
            "phase": "patient Alice", "attempt": 3,
        });
        append(&w.job(JOB).join("status.jsonl"), &line.to_string());
        let rules = vec![
            rule(NotifySource::Status, "kind", "stage_failed"),
            NotifyRule {
                name: "train-stage".into(),
                ..rule(NotifySource::Status, "stage_name", "train")
            },
        ];
        let mut rig = Rig::new(&w, rules);
        rig.poll(&w);
        let remote = rig.remote();
        assert_eq!(
            remote,
            [
                Seen::OffBox(format!(
                    r#"{{"rule":"failed","event":{{"status":{{"job":"{JOB}","kind":"stage_failed","node":2,"stage":"train","attempt":3}}}}}}"#
                )),
                Seen::OffBox(format!(
                    r#"{{"rule":"train-stage","event":{{"status":{{"job":"{JOB}","kind":"stage_failed","node":2,"stage":"train","attempt":3}}}}}}"#
                )),
            ]
        );
        for seen in remote {
            let Seen::OffBox(body) = seen else {
                unreachable!()
            };
            for text in [other, "after:", "/srv", "ward7", "alice", "Alice"] {
                assert!(!body.contains(text), "{text} in {body}");
            }
        }
        // A stage no rule names is left out; a kind outside the list does
        // not leave at all.
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        append(
            &w.job(JOB).join("status.jsonl"),
            r#"{"kind":"stage_failed","stage_name":"ward7-alice"}"#,
        );
        append(
            &w.job(JOB).join("status.jsonl"),
            r#"{"kind":"note","stage_name":"train"}"#,
        );
        let mut rig = Rig::new(
            &w,
            vec![
                status_rule(),
                NotifyRule {
                    name: "notes".into(),
                    ..rule(NotifySource::Status, "kind", "note")
                },
            ],
        );
        let report = rig.poll(&w);
        assert_eq!(
            rig.remote(),
            [Seen::OffBox(format!(
                r#"{{"rule":"failed","event":{{"status":{{"job":"{JOB}","kind":"stage_failed"}}}}}}"#
            ))]
        );
        assert_eq!(report.custody_refused, 1, "the unlisted kind is held");
    }

    /// `--include-error-text` puts the error in local summaries only; an
    /// off-box sink of the same open job gets the typed line.
    #[test]
    fn include_error_text_reaches_local_sinks_only() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        append(&w.job(JOB).join("status.jsonl"), FAILED);
        let mut rig = Rig::new(&w, vec![status_rule()]);
        rig.notifier.include_error_text = true;
        rig.poll(&w);
        assert_eq!(
            rig.local(),
            [Seen::Local(format!(
                "rule 'failed': status event for job {JOB}: stage_failed in stage 'train' \
                 — could not read /srv/clinical/ward7/rec.edf"
            ))]
        );
        let remote = rig.remote();
        assert_eq!(remote.len(), 1);
        assert!(!format!("{remote:?}").contains("/srv"), "{remote:?}");
    }

    /// A held job's summary withholds its error on every sink.
    #[test]
    fn a_held_jobs_error_text_is_withheld_everywhere() {
        let (_, w, job) = held_cases().remove(0);
        append(&w.job(job).join("status.jsonl"), FAILED);
        let mut rig = Rig::new(&w, vec![status_rule()]);
        rig.notifier.include_error_text = true;
        rig.poll(&w);
        assert_eq!(
            rig.local(),
            [Seen::Local(format!(
                "rule 'failed': status event for job {job}: stage_failed in stage 'train' \
                 (error withheld: restricted data)"
            ))]
        );
    }

    #[test]
    fn status_summaries_name_the_stage_and_the_error() {
        let line = serde_json::json!({
            "kind": "stage_failed",
            "node_idx": 3,
            "stage_name": "train",
            "error": "CUDA out of memory\nsecond line",
        });
        assert_eq!(
            status_summary("j1", &line, DataClass::Internal, true),
            "status event for job j1: stage_failed in stage 'train' — CUDA out of memory second line"
        );
        assert_eq!(
            status_summary("j1", &line, DataClass::Restricted, true),
            "status event for job j1: stage_failed in stage 'train' (error withheld: restricted data)"
        );
        assert_eq!(
            status_summary("j1", &line, DataClass::Internal, false),
            "status event for job j1: stage_failed in stage 'train' \
             (error withheld: --include-error-text is off)"
        );
        let pruned =
            serde_json::json!({"kind": "stage_pruned", "stage_name": "eval", "reason": "branch b"});
        assert!(status_summary("j1", &pruned, DataClass::Internal, true).ends_with("— branch b"));
        let end = serde_json::json!({"kind": "stage_end", "stage_name": "eval"});
        assert_eq!(
            status_summary("j1", &end, DataClass::Internal, true),
            "status event for job j1: stage_end in stage 'eval'"
        );
        let long = serde_json::json!({"kind": "stage_failed", "error": "x".repeat(5000)});
        let summary = status_summary("j1", &long, DataClass::Internal, true);
        let error = summary.split(" — ").nth(1).unwrap();
        assert_eq!(error.chars().count(), SUMMARY_ERROR_MAX_CHARS);
        assert!(error.ends_with('…'));
    }

    /// G2 through the tailer: a breach of a held job reaches local sinks
    /// only; an open job's breach leaves typed, without its summary.
    #[test]
    fn sla_lines_leave_typed_and_only_for_admitted_jobs() {
        use blut_types::sla::SlaKind;
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let tightened = "20261224-120000-000000003";
        w.v2_job(tightened, "research/dev", VerdictWord::Open);
        w.revoke(tightened);
        let sla = w.td.path().join("sla.jsonl");
        for job in [JOB, tightened] {
            let breach = SlaBreach {
                rule: "cap".into(),
                kind: SlaKind::MaxRuntime,
                job_id: job.into(),
                tenant: "research/dev".into(),
                data_class: DataClass::Internal,
                observed_secs: 20,
                limit_secs: 10,
                summary: format!("max_runtime breach on job {job}: 20s vs limit 10s"),
                detected_unix: 1,
            };
            append(&sla, &breach.to_line());
        }
        let mut rig = Rig::new(&w, vec![rule(NotifySource::Sla, "rule", "cap")]);
        let report = rig.poll(&w);
        assert_eq!((report.delivered, report.custody_refused), (3, 1));
        assert_eq!(rig.local().len(), 2);
        assert_eq!(
            rig.remote(),
            [Seen::OffBox(format!(
                r#"{{"rule":"failed","event":{{"sla":{{"rule":"cap","kind":"max_runtime","job":"{JOB}","observed":20,"limit":10}}}}}}"#
            ))]
        );
    }

    /// O14: a sidecar that holds a job while the validation is stale runs
    /// `blut export sweep --quick`, at most once per poll interval, and
    /// reads the job again after it. A job held for another reason, under a
    /// fresh validation, runs nothing.
    #[cfg(unix)]
    #[test]
    fn a_held_sidecar_runs_sweep_quick_at_most_once_per_interval() {
        use std::os::unix::fs::PermissionsExt as _;
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        std::fs::write(w.registry(), b"registry, changed").unwrap();
        // The fake CLI records its arguments, and re-validates the stores
        // only on its second run.
        let calls = w.td.path().join("calls");
        let cli = w.td.path().join("blut");
        let validated = w.data().join(blut_types::trust::CUSTODY_VALIDATED);
        let fresh = w.td.path().join("fresh.json");
        std::fs::write(
            &cli,
            format!(
                "#!/bin/sh\necho \"$@\" >> '{}'\n[ \"$(wc -l < '{}')\" -ge 2 ] && cp '{}' '{}'\nexit 0\n",
                calls.display(),
                calls.display(),
                fresh.display(),
                validated.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&cli, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut rig = Rig::new(&w, vec![status_rule()]);
        rig.notifier.custodian = Custodian::new(Some(w.data())).sweeper(
            crate::custody::Sweeper::new(&cli, std::time::Duration::from_secs(3600)),
        );
        // Two polls inside one interval: one sweep, and both lines held.
        for _ in 0..2 {
            append(&w.job(JOB).join("status.jsonl"), FAILED);
            assert_eq!(rig.poll(&w).custody_refused, 1);
        }
        assert_eq!(
            std::fs::read_to_string(&calls).unwrap(),
            "export sweep --quick\n"
        );
        // The next interval: the sweep runs again, re-validates, and the
        // job's line leaves.
        // The validation the fake sweep installs: of the stores as they are
        // now. Until it runs, there is none.
        w.validate();
        std::fs::rename(&validated, &fresh).unwrap();
        rig.notifier.custodian = Custodian::new(Some(w.data())).sweeper(
            crate::custody::Sweeper::new(&cli, std::time::Duration::ZERO),
        );
        append(&w.job(JOB).join("status.jsonl"), FAILED);
        let report = rig.poll(&w);
        assert_eq!(report.custody_refused, 0, "read again after the sweep");
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(), 2);
        // A fresh validation and a Restricted record: no sweep.
        w.v2_job(
            "20261224-120000-000000002",
            "research/dev",
            VerdictWord::Restricted,
        );
        append(
            &w.job("20261224-120000-000000002").join("status.jsonl"),
            FAILED,
        );
        assert_eq!(rig.poll(&w).custody_refused, 1);
        assert_eq!(std::fs::read_to_string(&calls).unwrap().lines().count(), 2);
    }

    #[test]
    fn a_sweeper_is_due_once_per_interval() {
        let start = std::time::Instant::now();
        let interval = std::time::Duration::from_secs(5);
        let mut sweeper = crate::custody::Sweeper::new("/nonexistent/blut", interval);
        assert!(sweeper.due(start));
        assert!(sweeper.run(start), "a missing CLI still counts as a run");
        assert!(!sweeper.due(start + std::time::Duration::from_secs(4)));
        assert!(!sweeper.run(start + std::time::Duration::from_secs(4)));
        assert!(sweeper.due(start + interval));
    }

    #[test]
    fn status_rotation_carries_the_cursor_by_file_identity() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let current = w.job(JOB).join("status.jsonl");
        append(&current, FAILED);
        let mut rig = Rig::new(&w, vec![status_rule()]);
        assert_eq!(rig.poll(&w).delivered, 2);
        std::fs::rename(&current, w.job(JOB).join("status.jsonl.1")).unwrap();
        append(&current, FAILED);
        assert_eq!(rig.poll(&w).delivered, 2);
        assert_eq!(rig.local().len(), 2);
    }

    #[test]
    fn sink_failure_retries_the_same_line_in_the_same_process() {
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        append(&w.job(JOB).join("status.jsonl"), FAILED);
        let attempts = Arc::new(Mutex::new(0));
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "local".into(),
            Box::new(FailOnce {
                attempts: attempts.clone(),
            }),
        );
        let failed = NotifyRule {
            sinks: vec!["local".into()],
            ..status_rule()
        };
        let mut notifier =
            Notifier::with_sinks(vec![failed], sinks, w.td.path().join("cursor.json")).unwrap();
        let sla = w.td.path().join("sla.jsonl");
        assert!(notifier.run_once(&w.jobs(), &sla).is_err());
        assert_eq!(notifier.run_once(&w.jobs(), &sla).unwrap().delivered, 1);
        assert_eq!(notifier.run_once(&w.jobs(), &sla).unwrap().delivered, 0);
        assert_eq!(*attempts.lock().unwrap(), 2);
    }

    #[test]
    fn cursor_lock_is_exclusive_and_releases_with_the_process_handle() {
        let td = tempfile::tempdir().unwrap();
        let cursor = td.path().join("cursor.json");
        let first = Notifier::with_sinks(Vec::new(), Default::default(), cursor.clone()).unwrap();
        assert!(Notifier::with_sinks(Vec::new(), Default::default(), cursor.clone()).is_err());
        drop(first);
        Notifier::with_sinks(Vec::new(), Default::default(), cursor).unwrap();
    }
}
