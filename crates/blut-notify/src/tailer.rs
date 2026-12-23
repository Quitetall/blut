// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Durable `status.jsonl` / `sla.jsonl` / `exp-ledger.jsonl` tailer and rule
//! router (ADR 0094).

use std::io::{Read as _, Seek as _};

use blut_types::sla::SlaBreach;
use blut_types::tenant::Tenant;
use blut_types::trust::DataClass;
use serde::{Deserialize, Serialize};

use crate::config::{NotifyConfig, NotifyRule, NotifySource};
use crate::{NotificationEnvelope, NotifyError, NotifySink, deliver};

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
    sinks: std::collections::HashMap<String, Box<dyn NotifySink>>,
    cursors: CursorFile,
    cursor_path: std::path::PathBuf,
    include_error_text: bool,
    ledger: Option<std::path::PathBuf>,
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
    /// summaries. Off by default: both are free-form, can hold paths, names or
    /// credentials, and a summary can reach an off-box sink. Restricted data
    /// never carries either, whatever this says.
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
        Ok(Self {
            rules,
            sinks,
            cursors,
            cursor_path,
            include_error_text: false,
            ledger: None,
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
            // The job's custody: its tenant, and what the engine's export
            // boundary judged its launch to read (the custody marker). A
            // research run that read a clinical record by path is
            // Restricted although its tenant is not, and a job minted after
            // the cutover without both markers is Restricted.
            let (custody, tenant_marked) = job_custody(&job_dir, &job_id);
            let tenant = match custody.tenant.clone() {
                Some(tenant) => tenant,
                // No tenant marker where one is required: the job's lines
                // still reach a local sink, Restricted, under the flat
                // namespace's label.
                None if !tenant_marked => Tenant::default(),
                None => {
                    report.malformed += 1; // fail closed on an invalid tenant marker
                    continue;
                }
            };
            let data_class = custody.class;
            for status_path in [job_dir.join("status.jsonl.1"), job_dir.join("status.jsonl")] {
                for line in self.read_new_lines(&status_path)? {
                    report.lines_read += 1;
                    let value: serde_json::Value = match serde_json::from_str(&line) {
                        Ok(value) => value,
                        Err(_) => {
                            report.malformed += 1;
                            continue;
                        }
                    };
                    let class = if value.get("data_class").is_some_and(|class| {
                        class
                            .as_str()
                            .map(DataClass::from_marker)
                            .is_none_or(|class| class == DataClass::Restricted)
                    }) {
                        DataClass::Restricted
                    } else {
                        data_class
                    };
                    let envelope = NotificationEnvelope {
                        tenant: tenant.clone(),
                        data_class: class,
                        summary: String::new(),
                    };
                    let summary =
                        status_summary(&job_id, &value, &tenant, class, self.include_error_text);
                    self.route(
                        NotifySource::Status,
                        &value,
                        envelope,
                        &summary,
                        &mut report,
                    )?;
                }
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
            // The breach's class is the engine's export boundary's verdict on
            // its job; the job's own markers can only make it stricter.
            let mut envelope = crate::breach_to_envelope(&breach);
            if !crate::safe_job_name(&breach.job_id) {
                envelope.data_class = DataClass::Restricted;
            } else {
                let job_dir = jobs_dir.join(&breach.job_id);
                if job_dir.is_dir() {
                    let (custody, tenant_marked) = job_custody(&job_dir, &breach.job_id);
                    // The job's tenant marker must name the breach's tenant.
                    if tenant_marked && custody.tenant.as_ref() != Some(&envelope.tenant) {
                        envelope.data_class = DataClass::Restricted;
                    }
                    envelope.data_class = envelope.data_class.stricter(custody.class);
                }
            }
            self.route(
                NotifySource::Sla,
                &value,
                envelope,
                &breach.summary,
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
                let summary =
                    crate::ledger::ledger_summary(&value, &tenant, class, self.include_error_text);
                let envelope = NotificationEnvelope {
                    tenant,
                    data_class: class,
                    summary: String::new(),
                };
                self.route(
                    NotifySource::Ledger,
                    &value,
                    envelope,
                    &summary,
                    &mut report,
                )?;
            }
        }

        self.save_cursors()?;
        Ok(report)
    }

    fn route(
        &mut self,
        source: NotifySource,
        value: &serde_json::Value,
        envelope: NotificationEnvelope,
        summary: &str,
        report: &mut RunReport,
    ) -> Result<(), String> {
        for rule in &self.rules {
            if !rule.matches(source, value) {
                continue;
            }
            report.matched += 1;
            let mut envelope = envelope.clone();
            envelope.summary = format!("rule '{}': {summary}", rule.name);
            for name in &rule.sinks {
                let sink = self
                    .sinks
                    .get_mut(name)
                    .ok_or_else(|| format!("rule references unavailable sink {name:?}"))?;
                match deliver(sink.as_mut(), &envelope) {
                    Ok(()) => report.delivered += 1,
                    Err(NotifyError::RestrictedOutbound { .. }) => report.custody_refused += 1,
                    Err(NotifyError::Sink(error)) => {
                        return Err(format!("sink {name:?} failed: {error}"));
                    }
                }
            }
        }
        Ok(())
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

/// The longest error excerpt a status summary carries, in characters.
const SUMMARY_ERROR_MAX_CHARS: usize = 200;
/// The longest event kind or stage name a status summary carries.
const SUMMARY_NAME_MAX_CHARS: usize = 64;

/// A status line's summary: the job, the event kind, the stage that emitted
/// it, and its error (`error`, else `reason`) cut to
/// [`SUMMARY_ERROR_MAX_CHARS`]. It used to be "status event for job X" and
/// nothing else.
///
/// Error text is free-form: a trainer's message can name a file, a subject, a
/// record or a credential. It is included only when the operator opted in
/// (`--include-error-text`) and custody would let the event leave the box anyway
/// ([`custody_allows_off_box`]); for a restricted tenant or a `restricted` line
/// it is withheld regardless, so a restricted summary stays the PHI-free
/// operational identity (job, kind, stage) on every sink, local ones included.
/// Control characters are replaced, so a line cannot forge extra lines in a
/// sink's message.
///
/// [`custody_allows_off_box`]: blut_types::trust::custody_allows_off_box
fn status_summary(
    job_id: &str,
    value: &serde_json::Value,
    tenant: &Tenant,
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
        if !blut_types::trust::custody_allows_off_box(tenant, class) {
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

/// The custody of the job `job_id` whose directory is `job_dir`: its tenant
/// and custody markers, read by the one rule every sidecar follows
/// ([`blut_types::trust::JobCustody::of_markers`]), and whether it has a
/// tenant marker at all.
fn job_custody(job_dir: &std::path::Path, job_id: &str) -> (blut_types::trust::JobCustody, bool) {
    use blut_types::trust::{CUSTODY_MARKER, JobCustody, MarkerRead, TENANT_MARKER};
    let read = |name: &str| std::fs::read_to_string(job_dir.join(name));
    let (tenant, custody) = (read(TENANT_MARKER), read(CUSTODY_MARKER));
    let tenant = MarkerRead::of(&tenant);
    (
        JobCustody::of_markers(job_id, tenant, MarkerRead::of(&custody)),
        tenant != MarkerRead::Missing,
    )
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

    use super::*;
    use crate::SinkBoundary;

    struct Capture {
        boundary: SinkBoundary,
        seen: Arc<Mutex<Vec<NotificationEnvelope>>>,
    }

    struct FailOnce {
        attempts: Arc<Mutex<usize>>,
    }

    impl NotifySink for FailOnce {
        fn boundary(&self) -> SinkBoundary {
            SinkBoundary::Local
        }

        fn send(&mut self, _envelope: &NotificationEnvelope) -> Result<(), String> {
            let mut attempts = self.attempts.lock().unwrap();
            *attempts += 1;
            if *attempts == 1 {
                Err("injected failure".into())
            } else {
                Ok(())
            }
        }
    }

    impl NotifySink for Capture {
        fn boundary(&self) -> SinkBoundary {
            self.boundary
        }

        fn send(&mut self, envelope: &NotificationEnvelope) -> Result<(), String> {
            self.seen.lock().unwrap().push(envelope.clone());
            Ok(())
        }
    }

    fn rule() -> NotifyRule {
        NotifyRule {
            name: "failed".into(),
            source: NotifySource::Status,
            field: "kind".into(),
            equals: "failed".into(),
            sinks: vec!["capture".into()],
            also: Vec::new(),
        }
    }

    /// A restricted tenant's error text never reaches a summary, even on a
    /// local sink: job, event kind and stage are its PHI-free identity.
    #[test]
    fn status_tail_routes_once_and_never_echoes_restricted_payload() {
        let td = tempfile::tempdir().unwrap();
        let job = td.path().join("jobs/j1");
        std::fs::create_dir_all(&job).unwrap();
        std::fs::write(job.join("tenant"), "clinical/prod").unwrap();
        std::fs::write(
            job.join("status.jsonl"),
            "{\"kind\":\"failed\",\"stage_name\":\"train\",\"error\":\"patient Alice\"}\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "capture".into(),
            Box::new(Capture {
                boundary: SinkBoundary::Local,
                seen: seen.clone(),
            }),
        );
        let mut notifier =
            Notifier::with_sinks(vec![rule()], sinks, td.path().join("cursor.json")).unwrap();
        let first = notifier
            .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
            .unwrap();
        assert_eq!(first.delivered, 1);
        let summary = seen.lock().unwrap()[0].summary.clone();
        assert!(!summary.contains("Alice"), "{summary}");
        assert_eq!(
            summary,
            "rule 'failed': status event for job j1: failed in stage 'train' \
             (error withheld: restricted data)"
        );
        let second = notifier
            .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
            .unwrap();
        assert_eq!(second.delivered, 0);
    }

    /// E2E follow-up: summaries said only "status event for job X". A
    /// non-restricted event names its kind, stage and (bounded) error.
    #[test]
    fn status_summaries_name_the_stage_and_the_error() {
        let shared = Tenant::parse("shared").unwrap();
        let line = serde_json::json!({
            "kind": "stage_failed",
            "node_idx": 3,
            "stage_name": "train",
            "error": "CUDA out of memory\nsecond line",
        });
        assert_eq!(
            status_summary("j1", &line, &shared, DataClass::Internal, true),
            "status event for job j1: stage_failed in stage 'train' — CUDA out of memory second line"
        );
        // A line marked restricted withholds its error under any tenant.
        assert_eq!(
            status_summary("j1", &line, &shared, DataClass::Restricted, true),
            "status event for job j1: stage_failed in stage 'train' (error withheld: restricted data)"
        );
        // By default no error text leaves, even for a tenant that may go off box.
        let summary = status_summary("j1", &line, &shared, DataClass::Internal, false);
        assert_eq!(
            summary,
            "status event for job j1: stage_failed in stage 'train' \
             (error withheld: --include-error-text is off)"
        );
        // A pruned stage's reason is its error; an event with neither says so.
        let pruned =
            serde_json::json!({"kind": "stage_pruned", "stage_name": "eval", "reason": "branch b"});
        assert!(
            status_summary("j1", &pruned, &shared, DataClass::Internal, true)
                .ends_with("— branch b")
        );
        let end = serde_json::json!({"kind": "stage_end", "stage_name": "eval"});
        assert_eq!(
            status_summary("j1", &end, &shared, DataClass::Internal, true),
            "status event for job j1: stage_end in stage 'eval'"
        );
        // The error is bounded.
        let long = serde_json::json!({"kind": "stage_failed", "error": "x".repeat(5000)});
        let summary = status_summary("j1", &long, &shared, DataClass::Internal, true);
        let error = summary.split(" — ").nth(1).unwrap();
        assert_eq!(error.chars().count(), SUMMARY_ERROR_MAX_CHARS);
        assert!(error.ends_with('…'));
    }

    #[test]
    fn restricted_status_never_reaches_off_box_sink() {
        let td = tempfile::tempdir().unwrap();
        let job = td.path().join("jobs/j1");
        std::fs::create_dir_all(&job).unwrap();
        std::fs::write(job.join("tenant"), "clinical/prod").unwrap();
        std::fs::write(job.join("status.jsonl"), "{\"kind\":\"failed\"}\n").unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "capture".into(),
            Box::new(Capture {
                boundary: SinkBoundary::OffBox,
                seen: seen.clone(),
            }),
        );
        let mut notifier =
            Notifier::with_sinks(vec![rule()], sinks, td.path().join("cursor.json")).unwrap();
        let report = notifier
            .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
            .unwrap();
        assert_eq!(report.custody_refused, 1);
        assert!(seen.lock().unwrap().is_empty());
    }

    /// A research job whose launch read restricted data: the engine wrote
    /// a Restricted custody marker, and an off-box sink gets nothing,
    /// whatever its tenant says. A marker that names no class counts as
    /// Restricted; `Public` and `Internal` leave the tenant's rule alone.
    #[test]
    fn the_custody_marker_keeps_a_research_job_on_the_box() {
        for (marker, refused) in [
            ("restricted", 1),
            ("bogus", 1),
            ("internal", 0),
            ("public", 0),
        ] {
            let td = tempfile::tempdir().unwrap();
            let job = td.path().join("jobs/j1");
            std::fs::create_dir_all(&job).unwrap();
            std::fs::write(job.join("tenant"), "research/dev").unwrap();
            std::fs::write(job.join(blut_types::trust::CUSTODY_MARKER), marker).unwrap();
            std::fs::write(job.join("status.jsonl"), "{\"kind\":\"failed\"}\n").unwrap();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
                std::collections::HashMap::new();
            sinks.insert(
                "capture".into(),
                Box::new(Capture {
                    boundary: SinkBoundary::OffBox,
                    seen: seen.clone(),
                }),
            );
            let mut notifier =
                Notifier::with_sinks(vec![rule()], sinks, td.path().join("cursor.json")).unwrap();
            let report = notifier
                .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
                .unwrap();
            assert_eq!(report.custody_refused, refused, "{marker}");
            assert_eq!(seen.lock().unwrap().is_empty(), refused == 1, "{marker}");
        }
    }

    /// One status line of `job` (with `markers` written in its directory),
    /// and one SLA breach line per `breaches` entry, through an off-box
    /// sink: how many deliveries custody refused.
    fn refused_off_box(
        job: &str,
        markers: &[(&str, &str)],
        breaches: &[(&str, &str, DataClass)],
    ) -> usize {
        let td = tempfile::tempdir().unwrap();
        let dir = td.path().join("jobs").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, text) in markers {
            std::fs::write(dir.join(name), text).unwrap();
        }
        std::fs::write(dir.join("status.jsonl"), "{\"kind\":\"failed\"}\n").unwrap();
        let mut lines = String::new();
        for (job_id, tenant, class) in breaches {
            let breach = SlaBreach {
                rule: "cap".into(),
                kind: blut_types::sla::SlaKind::MaxRuntime,
                job_id: (*job_id).into(),
                tenant: (*tenant).into(),
                data_class: *class,
                observed_secs: 20,
                limit_secs: 10,
                summary: format!("max_runtime breach on job {job_id}"),
                detected_unix: 1,
            };
            lines.push_str(&breach.to_line());
            lines.push('\n');
        }
        std::fs::write(td.path().join("sla.jsonl"), lines).unwrap();
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "capture".into(),
            Box::new(Capture {
                boundary: SinkBoundary::OffBox,
                seen: Arc::new(Mutex::new(Vec::new())),
            }),
        );
        let sla = NotifyRule {
            name: "sla".into(),
            source: NotifySource::Sla,
            field: "rule".into(),
            equals: "cap".into(),
            sinks: vec!["capture".into()],
            also: Vec::new(),
        };
        let mut notifier =
            Notifier::with_sinks(vec![rule(), sla], sinks, td.path().join("cursor.json")).unwrap();
        let report = notifier
            .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
            .unwrap();
        assert_eq!(report.malformed, 0);
        assert_eq!(
            report.delivered + report.custody_refused,
            1 + breaches.len()
        );
        report.custody_refused
    }

    /// A job with no custody marker was read as Internal, and its status
    /// lines left the box: one minted after the marker cutover (hpo, k8s and
    /// others wrote the tenant only), and every job minted before it,
    /// whatever it read. Each stays on the box until its marker says
    /// otherwise; a legacy job's is written when the engine judges it.
    #[test]
    fn a_job_without_a_custody_marker_stays_on_the_box() {
        let new = "20261223-120000-000000001";
        let old = "20261201-120000-000000001";
        let research = [("tenant", "research/dev")];
        let both = [("tenant", "research/dev"), ("custody", "internal")];
        assert_eq!(refused_off_box(new, &research, &[]), 1);
        assert_eq!(refused_off_box(new, &[("custody", "internal")], &[]), 1);
        assert_eq!(refused_off_box(new, &both, &[]), 0);
        assert_eq!(refused_off_box(old, &research, &[]), 1);
        assert_eq!(refused_off_box(old, &[], &[]), 1);
        // Judged and recorded open: a legacy job with no tenant marker is the
        // `default` tenant's (ADR 0096).
        assert_eq!(refused_off_box(old, &both, &[]), 0);
        assert_eq!(refused_off_box(old, &[("custody", "internal")], &[]), 0);
    }

    /// An SLA breach went out by its own tenant and class only, never
    /// reading the job's custody marker: a research job whose launch read
    /// clinical data had its job id posted off the box.
    #[test]
    fn an_sla_breach_obeys_its_jobs_custody_marker() {
        let job = "20261223-120000-000000001";
        let tainted = [("tenant", "research/dev"), ("custody", "restricted")];
        let open = [("tenant", "research/dev"), ("custody", "internal")];
        let internal = DataClass::Internal;
        // Status line and breach both refused for the tainted job.
        assert_eq!(
            refused_off_box(job, &tainted, &[(job, "research/dev", internal)]),
            2
        );
        // The open job's breach goes, unless its tenant disagrees with the
        // job's marker, or the producer judged it Restricted.
        assert_eq!(
            refused_off_box(job, &open, &[(job, "research/dev", internal)]),
            0
        );
        assert_eq!(refused_off_box(job, &open, &[(job, "shared", internal)]), 1);
        // A legacy job with no tenant marker has nothing to disagree with,
        // once its custody is recorded; until then its breach stays here.
        let old = "20261201-120000-000000001";
        assert_eq!(
            refused_off_box(
                old,
                &[("custody", "internal")],
                &[(old, "research/dev", internal)]
            ),
            0
        );
        assert_eq!(
            refused_off_box(old, &[], &[(old, "research/dev", internal)]),
            2
        );
        assert_eq!(
            refused_off_box(job, &open, &[(job, "research/dev", DataClass::Restricted)]),
            1
        );
        // A breach naming no job directory: the producer's verdict, unless
        // its job id could name none.
        assert_eq!(
            refused_off_box(
                job,
                &open,
                &[("20261223-130000-000000001", "research/dev", internal)]
            ),
            0
        );
        assert_eq!(
            refused_off_box(job, &open, &[("../x", "research/dev", internal)]),
            1
        );
    }

    #[test]
    fn status_rotation_carries_the_cursor_by_file_identity() {
        let td = tempfile::tempdir().unwrap();
        let job = td.path().join("jobs/j1");
        std::fs::create_dir_all(&job).unwrap();
        std::fs::write(job.join("tenant"), "shared").unwrap();
        let current = job.join("status.jsonl");
        std::fs::write(&current, "{\"kind\":\"failed\"}\n").unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "capture".into(),
            Box::new(Capture {
                boundary: SinkBoundary::Local,
                seen: seen.clone(),
            }),
        );
        let mut notifier =
            Notifier::with_sinks(vec![rule()], sinks, td.path().join("cursor.json")).unwrap();
        assert_eq!(
            notifier
                .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
                .unwrap()
                .delivered,
            1
        );

        std::fs::rename(&current, job.join("status.jsonl.1")).unwrap();
        std::fs::write(&current, "{\"kind\":\"failed\"}\n").unwrap();
        let after_rotation = notifier
            .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
            .unwrap();
        assert_eq!(after_rotation.delivered, 1);
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[test]
    fn sink_failure_retries_the_same_line_in_the_same_process() {
        let td = tempfile::tempdir().unwrap();
        let job = td.path().join("jobs/j1");
        std::fs::create_dir_all(&job).unwrap();
        std::fs::write(job.join("tenant"), "shared").unwrap();
        std::fs::write(job.join("status.jsonl"), "{\"kind\":\"failed\"}\n").unwrap();
        let attempts = Arc::new(Mutex::new(0));
        let mut sinks: std::collections::HashMap<String, Box<dyn NotifySink>> =
            std::collections::HashMap::new();
        sinks.insert(
            "capture".into(),
            Box::new(FailOnce {
                attempts: attempts.clone(),
            }),
        );
        let mut notifier =
            Notifier::with_sinks(vec![rule()], sinks, td.path().join("cursor.json")).unwrap();
        assert!(
            notifier
                .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
                .is_err()
        );
        assert_eq!(
            notifier
                .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
                .unwrap()
                .delivered,
            1
        );
        assert_eq!(
            notifier
                .run_once(&td.path().join("jobs"), &td.path().join("sla.jsonl"))
                .unwrap()
                .delivered,
            0
        );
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
