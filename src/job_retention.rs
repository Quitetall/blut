// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Job directory retention (0.4 scheduling track, docs/HOST_SCHEDULING.md,
//! S5-retention): a job launched with `--retain DUR` may have its directory
//! removed that long after it finished, by `blut queue prune-jobs`. A job
//! launched without `--retain` is never touched, so without it nothing
//! changes from 0.3.
//!
//! A directory is removed only when all of these hold:
//! - `launch.json` records `retain_secs`;
//! - its on-disk state is done, failed or cancelled;
//! - the `state` file was last written (when the job ended) at least
//!   `retain_secs` ago;
//! - no live driver, systemd unit, cgroup leaf or Slurm job is recorded for
//!   it;
//! - it has no pause record;
//! - no live ticket or lease in the host ledger names it.
//!
//! A check that cannot be made keeps the directory.
//!
//! A run is single-flight: it holds `<admission_state_dir>/prune-jobs.lock`
//! (a try-flock), and a second run that finds the lock held looks at
//! nothing. It removes at most [`MAX_PER_RUN`] directories, earliest expiry
//! first, and appends one `prune` record per directory to
//! `<admission_state_dir>/prune-jobs.jsonl` ([`pruned_record`]). A dry run
//! takes no lock and writes nothing.
//!
//! Removal is resumable. The job's custody is mirrored into the lineage
//! index first (G13, docs/EXPORT_BOUNDARY.md §5.6). [`MARKER`], holding the
//! directory's `prune` record, is written into it next; then the custody
//! record, everything but `state` and the marker, then `state`, the marker
//! and the directory. A run interrupted part-way leaves the marker, and the
//! next run finishes the directory, keeping the mirror the first run wrote
//! while `state` is as that run read it (or gone) and what is left of the
//! custody does not say the job is not Open. Otherwise (a marker that does
//! not say it mirrored, a job that ran again since) the mirror is held
//! restricted.
//! Until then `blut jobs` still reads the job's state. A marker that is not
//! a record of the directory's own job is ignored.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow};
use serde::{Deserialize, Serialize};

use crate::cli::launch_options::LAUNCH_FILE;
use crate::jobs::JobState;

/// The most directories one run removes.
pub(crate) const MAX_PER_RUN: usize = 500;

/// The schema tag of `blut queue prune-jobs --json`.
pub(crate) const REPORT_SCHEMA: &str = "blut.queue-prune-jobs/v1";

/// Held (try-flock) by the run that removes directories.
const LOCK_FILE: &str = "prune-jobs.lock";

/// One `prune` record per removed directory, in the admission state dir.
pub(crate) const LOG_FILE: &str = "prune-jobs.jsonl";

/// [`LOG_FILE`] moves to `<LOG_FILE>.1` once it reaches this size.
const LOG_ROTATE_BYTES: u64 = 4 << 20;

/// Written into a directory before anything in it is removed.
pub(crate) const MARKER: &str = ".pruning";

const STATE_FILE: &str = "state";

/// Why a retained job directory was kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum KeepReason {
    /// Its on-disk state is not done, failed or cancelled, or is missing.
    NotTerminal,
    /// It ended less than its retention ago.
    Young,
    /// Its driver process still runs.
    LiveDriver,
    /// A systemd unit, cgroup leaf or Slurm job recorded for it still runs.
    LiveUnits,
    /// A node of it has a pause record.
    Paused,
    /// A live ticket or lease in the host ledger names it.
    Ledger,
    /// A check could not be made; the detail says which.
    Unchecked,
    /// Removing it failed; the next run finishes it.
    RemoveFailed,
}

impl KeepReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::NotTerminal => "not_terminal",
            Self::Young => "young",
            Self::LiveDriver => "live_driver",
            Self::LiveUnits => "live_units",
            Self::Paused => "paused",
            Self::Ledger => "ledger",
            Self::Unchecked => "unchecked",
            Self::RemoveFailed => "remove_failed",
        }
    }

    /// Whether the text output names the directory: it had expired, and
    /// something unusual kept it.
    fn is_notable(self) -> bool {
        !matches!(self, Self::NotTerminal | Self::Young)
    }
}

impl std::fmt::Display for KeepReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A retained job directory that was kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct Kept {
    pub(crate) job_id: String,
    pub(crate) reason: KeepReason,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) detail: Option<String>,
}

/// A job directory that was removed (or, on a dry run, would be).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Pruned {
    pub(crate) job_id: String,
    /// Its terminal state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) state: Option<String>,
    /// When it ended (the `state` file's modification time).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ended_unix: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) retain_secs: Option<u64>,
    /// The bytes of the files it held (for a resumed removal, of those left).
    pub(crate) bytes: u64,
    /// It finishes a removal an earlier run started; the other fields come
    /// from that run's marker.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) resumed: bool,
}

/// What one run did (`blut queue prune-jobs --json`).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct PruneReport {
    pub(crate) schema: &'static str,
    pub(crate) dry_run: bool,
    pub(crate) jobs_dir: String,
    /// Another run held the lock, so this one looked at nothing.
    pub(crate) busy: bool,
    pub(crate) pruned: Vec<Pruned>,
    /// The bytes of the directories in `pruned`.
    pub(crate) bytes: u64,
    /// Retained directories that were kept, by job id.
    pub(crate) kept: Vec<Kept>,
    /// Directories of jobs launched without `--retain`, never touched.
    pub(crate) not_retained: usize,
    /// Expired directories left for the next run, past the per-run limit.
    pub(crate) deferred: usize,
}

impl PruneReport {
    fn new(dry_run: bool, jobs_dir: &Path) -> Self {
        Self {
            schema: REPORT_SCHEMA,
            dry_run,
            jobs_dir: jobs_dir.display().to_string(),
            busy: false,
            pruned: Vec::new(),
            bytes: 0,
            kept: Vec::new(),
            not_retained: 0,
            deferred: 0,
        }
    }

    /// The directories whose removal failed.
    pub(crate) fn failures(&self) -> usize {
        self.kept
            .iter()
            .filter(|kept| kept.reason == KeepReason::RemoveFailed)
            .count()
    }
}

/// One line of [`LOG_FILE`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PruneRecord {
    /// Always `prune`.
    pub(crate) event: String,
    pub(crate) at_unix: i64,
    pub(crate) jobs_dir: String,
    #[serde(flatten)]
    pub(crate) job: Pruned,
    /// The run that wrote it mirrored the directory's custody into the
    /// lineage index before it began removing (G13): a run that resumes
    /// the removal keeps that mirror ([`crate::custody::record::PruneStart`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) custody_mirrored: bool,
    /// The `state` file's modification time (unix nanoseconds) as the run
    /// read it before it mirrored: a run that resumes the removal trusts
    /// the mirror only while `state` is unchanged or gone, so a job that ran
    /// again since never keeps a mirror its new run outgrew.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) state_modified_ns: Option<i64>,
}

/// How to run [`prune`].
#[derive(Debug, Clone)]
pub(crate) struct PruneOptions {
    pub(crate) dry_run: bool,
    pub(crate) now_unix: i64,
    pub(crate) limit: usize,
}

impl PruneOptions {
    /// A run now, removing at most [`MAX_PER_RUN`] directories.
    pub(crate) fn new(dry_run: bool) -> Self {
        Self {
            dry_run,
            now_unix: jiff::Timestamp::now().as_second(),
            limit: MAX_PER_RUN,
        }
    }
}

/// An expired directory, or one whose removal an earlier run started.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Candidate {
    job_id: String,
    dir: PathBuf,
    /// The terminal state, as `state` reads.
    state: Option<String>,
    ended_unix: Option<i64>,
    retain_secs: Option<u64>,
    /// `ended_unix + retain_secs`; `i64::MIN` for a resumed removal, which
    /// goes first.
    expires_unix: i64,
    resumed: bool,
    /// For a resumed removal: the run that began it mirrored the custody.
    custody_mirrored: bool,
}

/// What the files of one job directory say, before any liveness check.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Verdict {
    NotRetained,
    Keep(KeepReason, Option<String>),
    Expired(Candidate),
}

fn is_terminal(state: JobState) -> bool {
    matches!(
        state,
        JobState::Done | JobState::Failed | JobState::Cancelled
    )
}

/// `launch.json`'s `retain_secs`, read leniently: a record that cannot be
/// read or has no such field is not retained.
fn retain_secs(dir: &Path) -> Option<u64> {
    let body = std::fs::read(dir.join(LAUNCH_FILE)).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&body).ok()?;
    value.get("retain_secs")?.as_u64()
}

fn read_state(dir: &Path) -> Option<JobState> {
    JobState::parse_label(&std::fs::read_to_string(dir.join(STATE_FILE)).ok()?)
}

fn modified_unix(path: &Path) -> Option<i64> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    jiff::Timestamp::try_from(modified)
        .ok()
        .map(|t| t.as_second())
}

/// The modification time of `dir`'s `state` file, in unix nanoseconds:
/// `None` when the file is gone, an error when it cannot be read.
fn state_modified_ns(dir: &Path) -> std::io::Result<Option<i64>> {
    match std::fs::metadata(dir.join(STATE_FILE)) {
        Ok(meta) => Ok(Some(
            meta.modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()
                .and_then(|since| i64::try_from(since.as_nanos()).ok())
                .unwrap_or(i64::MIN),
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Whether nothing ran in `dir` since the run that wrote the marker
/// `record` read it: its `state` is as that run read it, or gone (the
/// removal got past everything else, and a new run writes it anew).
fn marker_holds(dir: &Path, record: &PruneRecord) -> bool {
    match state_modified_ns(dir) {
        Ok(None) => true,
        Ok(Some(now)) => record.state_modified_ns == Some(now),
        Err(_) => false,
    }
}

fn rfc3339(unix: i64) -> String {
    jiff::Timestamp::from_second(unix).map_or_else(|_| unix.to_string(), |t| t.to_string())
}

/// The record in `dir`'s [`MARKER`], when a run wrote it for `job_id`: that
/// run had found the directory expired and started removing it.
fn marker_record(dir: &Path, job_id: &str) -> Option<PruneRecord> {
    let body = std::fs::read(dir.join(MARKER)).ok()?;
    serde_json::from_slice::<PruneRecord>(&body)
        .ok()
        .filter(|record| record.event == "prune" && record.job.job_id == job_id)
}

/// What the files of the job directory `dir` say at `now_unix`. Only
/// `launch.json` and [`MARKER`] are read before the job is known to be
/// retained.
fn classify(job_id: &str, dir: &Path, now_unix: i64) -> Verdict {
    if let Some(record) = marker_record(dir, job_id) {
        let custody_mirrored = record.custody_mirrored && marker_holds(dir, &record);
        return match read_state(dir) {
            Some(state) if !is_terminal(state) => Verdict::Keep(
                KeepReason::NotTerminal,
                Some(format!("{} with a prune marker", state.as_str())),
            ),
            _ => Verdict::Expired(Candidate {
                job_id: job_id.to_string(),
                dir: dir.to_path_buf(),
                state: record.job.state,
                ended_unix: record.job.ended_unix,
                retain_secs: record.job.retain_secs,
                expires_unix: i64::MIN,
                resumed: true,
                custody_mirrored,
            }),
        };
    }
    let Some(retain) = retain_secs(dir) else {
        return Verdict::NotRetained;
    };
    let state = match read_state(dir) {
        Some(state) if is_terminal(state) => state,
        Some(state) => {
            return Verdict::Keep(KeepReason::NotTerminal, Some(state.as_str().to_string()));
        }
        None => return Verdict::Keep(KeepReason::NotTerminal, Some("no state".into())),
    };
    let Some(ended) = modified_unix(&dir.join(STATE_FILE)) else {
        return Verdict::Keep(
            KeepReason::Unchecked,
            Some("the state file's time cannot be read".into()),
        );
    };
    let expires = ended.saturating_add(i64::try_from(retain).unwrap_or(i64::MAX));
    if expires > now_unix {
        return Verdict::Keep(
            KeepReason::Young,
            Some(format!("until {}", rfc3339(expires))),
        );
    }
    Verdict::Expired(Candidate {
        job_id: job_id.to_string(),
        dir: dir.to_path_buf(),
        state: Some(state.as_str().to_string()),
        ended_unix: Some(ended),
        retain_secs: Some(retain),
        expires_unix: expires,
        resumed: false,
        custody_mirrored: false,
    })
}

/// The pid of the job's driver while it runs (`jobs::live_driver`, by path,
/// so the directory is never created).
fn live_driver(dir: &Path) -> anyhow::Result<Option<u32>> {
    let Some(info) = crate::jobs::read_driver_info_at(dir).map_err(|e| anyhow!("{e}"))? else {
        return Ok(None);
    };
    Ok(crate::python_kill::identity_alive(&info.identity).then_some(info.identity.pid))
}

type Why = (KeepReason, Option<String>);

/// Why the job must be kept although its directory has expired: something
/// recorded for it still runs or is paused. A check that fails keeps it.
fn live_reason(job_id: &str, dir: &Path, ledger: &HashSet<String>) -> Option<Why> {
    fn unchecked(what: &str, e: impl std::fmt::Display) -> Option<Why> {
        Some((KeepReason::Unchecked, Some(format!("{what}: {e}"))))
    }
    match live_driver(dir) {
        Ok(Some(pid)) => return Some((KeepReason::LiveDriver, Some(format!("pid {pid}")))),
        Ok(None) => {}
        Err(e) => return unchecked("driver", e),
    }
    match crate::jobs::live_systemd_units(job_id) {
        Ok(units) if !units.is_empty() => {
            return Some((KeepReason::LiveUnits, Some(units.join(", "))));
        }
        Ok(_) => {}
        Err(e) => return unchecked("systemd units", e),
    }
    match crate::jobs::live_cgroup_leaves_at(dir) {
        Ok(leaves) if !leaves.is_empty() => {
            let leaves: Vec<String> = leaves.iter().map(|l| l.display().to_string()).collect();
            return Some((KeepReason::LiveUnits, Some(leaves.join(", "))));
        }
        Ok(_) => {}
        Err(e) => return unchecked("cgroup leaves", e),
    }
    match crate::jobs::live_slurm_jobs(job_id) {
        Ok(jobs) if !jobs.is_empty() => {
            let names: Vec<String> = jobs.into_iter().map(|(name, _)| name).collect();
            return Some((KeepReason::LiveUnits, Some(names.join(", "))));
        }
        Ok(_) => {}
        Err(e) => return unchecked("slurm jobs", e),
    }
    match crate::pause::paused_nodes(job_id) {
        Ok(nodes) if !nodes.is_empty() => {
            let nodes: Vec<String> = nodes.iter().map(u32::to_string).collect();
            return Some((
                KeepReason::Paused,
                Some(format!("nodes {}", nodes.join(", "))),
            ));
        }
        Ok(_) => {}
        Err(e) => return unchecked("pause records", e),
    }
    if ledger.contains(job_id) {
        return Some((KeepReason::Ledger, None));
    }
    None
}

/// The jobs named by a live ticket or lease of the host ledger.
fn ledger_jobs() -> anyhow::Result<HashSet<String>> {
    Ok(crate::broker::ledger::queue_entries()
        .map_err(|e| anyhow!("read the host ledger: {e}"))?
        .into_iter()
        .map(|entry| entry.job_id)
        .collect())
}

/// The bytes of the files under `dir`; a symlink counts as itself and is
/// never followed.
fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => dir_bytes(&entry.path()),
            Ok(_) => std::fs::symlink_metadata(entry.path()).map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .fold(0, u64::saturating_add)
}

/// Remove the job directory `dir`, resumably (see the module docs). A
/// symlink in it is removed, never followed.
fn remove_job_dir(dir: &Path, marker: &[u8]) -> std::io::Result<()> {
    std::fs::write(dir.join(MARKER), marker)?;
    // The custody record first: a directory whose record is gone while the
    // index mirrors one is withheld (docs/EXPORT_BOUNDARY.md §5.6), so a
    // removal that stops part-way never leaves a record beside part of its
    // log and inputs, which could say less than the whole did.
    match std::fs::remove_file(dir.join(crate::custody::CUSTODY_RECORD)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == STATE_FILE || name == MARKER {
            continue;
        }
        if entry.file_type()?.is_dir() {
            std::fs::remove_dir_all(entry.path())?;
        } else {
            std::fs::remove_file(entry.path())?;
        }
    }
    match std::fs::remove_file(dir.join(STATE_FILE)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    std::fs::remove_file(dir.join(MARKER))?;
    std::fs::remove_dir(dir)
}

/// Append `record` to [`LOG_FILE`] in `state_dir`, rotating it at
/// [`LOG_ROTATE_BYTES`]. The caller holds the prune lock.
fn append_record(state_dir: &Path, record: &PruneRecord) -> anyhow::Result<()> {
    let path = state_dir.join(LOG_FILE);
    if std::fs::metadata(&path).is_ok_and(|m| m.len() >= LOG_ROTATE_BYTES) {
        std::fs::rename(&path, state_dir.join(format!("{LOG_FILE}.1")))
            .with_context(|| format!("rotate {}", path.display()))?;
    }
    let line = serde_json::to_string(record)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    writeln!(file, "{line}").with_context(|| format!("append to {}", path.display()))
}

/// The latest `prune` record of `job_id` in `state_dir`.
fn pruned_record_in(state_dir: &Path, job_id: &str) -> Option<PruneRecord> {
    [LOG_FILE.to_string(), format!("{LOG_FILE}.1")]
        .iter()
        .filter_map(|name| std::fs::read_to_string(state_dir.join(name)).ok())
        .find_map(|body| {
            body.lines()
                .rev()
                .filter_map(|line| serde_json::from_str::<PruneRecord>(line).ok())
                .find(|record| record.event == "prune" && record.job.job_id == job_id)
        })
}

/// The `prune` record of `job_id`, when `blut queue prune-jobs` removed its
/// directory and the record has not rotated away. For `blut logs` of a pruned
/// job, which lives in a file this package does not own (a follow-up).
#[allow(dead_code)] // read by `blut logs` once it reports pruned jobs
pub(crate) fn pruned_record(job_id: &str) -> Option<PruneRecord> {
    pruned_record_in(&crate::paths::locate_admission_state_dir().ok()?, job_id)
}

/// Take the prune lock in `state_dir` without waiting: `None` while another
/// run holds it.
fn try_lock(state_dir: &Path) -> anyhow::Result<Option<crate::fslock::Guard>> {
    let path = state_dir.join(LOCK_FILE);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    crate::fslock::try_lock_exclusive(file).with_context(|| format!("lock {}", path.display()))
}

/// Remove the expired retained job directories under
/// [`crate::paths::jobs_dir`] (see the module docs). `on_prune` is called
/// for each directory as it is removed (or, on a dry run, found).
///
/// A directory whose removal fails is reported as kept with
/// [`KeepReason::RemoveFailed`] ([`PruneReport::failures`]), and the run goes
/// on with the others. A host ledger that cannot be read fails the run
/// before anything is removed.
pub(crate) fn prune(
    opts: &PruneOptions,
    on_prune: &mut dyn FnMut(&Pruned),
) -> anyhow::Result<PruneReport> {
    let jobs_dir = crate::paths::jobs_dir().map_err(|e| anyhow!("{e}"))?;
    let mut report = PruneReport::new(opts.dry_run, &jobs_dir);
    let mut held = None;
    if !opts.dry_run {
        let state_dir = crate::paths::admission_state_dir().map_err(|e| anyhow!("{e}"))?;
        let Some(guard) = try_lock(&state_dir)? else {
            report.busy = true;
            return Ok(report);
        };
        held = Some((state_dir, guard));
    }
    let entries = match std::fs::read_dir(&jobs_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(report),
        Err(e) => return Err(e).with_context(|| format!("read {}", jobs_dir.display())),
    };
    let mut expired = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", jobs_dir.display()))?;
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let Ok(job_id) = entry.file_name().into_string() else {
            continue;
        };
        match classify(&job_id, &entry.path(), opts.now_unix) {
            Verdict::NotRetained => report.not_retained += 1,
            Verdict::Keep(reason, detail) => report.kept.push(Kept {
                job_id,
                reason,
                detail,
            }),
            Verdict::Expired(candidate) => expired.push(candidate),
        }
    }
    expired.sort_by(|a, b| (a.expires_unix, &a.job_id).cmp(&(b.expires_unix, &b.job_id)));
    let ledger = if expired.is_empty() {
        HashSet::new()
    } else {
        ledger_jobs()?
    };
    let mut any_tightened = false;
    for candidate in expired {
        if report.pruned.len() >= opts.limit {
            report.deferred += 1;
            continue;
        }
        let job_id = candidate.job_id.clone();
        if let Some((reason, detail)) = live_reason(&job_id, &candidate.dir, &ledger) {
            report.kept.push(Kept {
                job_id,
                reason,
                detail,
            });
            continue;
        }
        let pruned = Pruned {
            job_id: job_id.clone(),
            state: candidate.state.clone(),
            ended_unix: candidate.ended_unix,
            retain_secs: candidate.retain_secs,
            bytes: dir_bytes(&candidate.dir),
            resumed: candidate.resumed,
        };
        if let Some((state_dir, _)) = &held {
            if let Some((reason, detail)) = recheck(&candidate, opts.now_unix) {
                report.kept.push(Kept {
                    job_id,
                    reason,
                    detail,
                });
                continue;
            }
            // Read before the mirror: a run after it changes `state`.
            let state_modified_ns = state_modified_ns(&candidate.dir).ok().flatten();
            let start = if candidate.resumed {
                crate::custody::record::PruneStart::Resumed {
                    mirrored: candidate.custody_mirrored,
                }
            } else {
                crate::custody::record::PruneStart::Whole
            };
            match mirror_custody(&candidate.dir, start) {
                Ok(tightened) => any_tightened |= tightened,
                Err(e) => {
                    report.kept.push(Kept {
                        job_id,
                        reason: KeepReason::Unchecked,
                        detail: Some(format!("custody: {e}")),
                    });
                    continue;
                }
            }
            let record = PruneRecord {
                event: "prune".into(),
                at_unix: opts.now_unix,
                jobs_dir: report.jobs_dir.clone(),
                job: pruned.clone(),
                custody_mirrored: true,
                state_modified_ns,
            };
            if let Err(e) = remove_job_dir(&candidate.dir, &serde_json::to_vec(&record)?) {
                report.kept.push(Kept {
                    job_id,
                    reason: KeepReason::RemoveFailed,
                    detail: Some(e.to_string()),
                });
                continue;
            }
            if let Err(e) = append_record(state_dir, &record) {
                tracing::warn!("prune-jobs: {e:#}");
            }
        }
        report.bytes = report.bytes.saturating_add(pruned.bytes);
        on_prune(&pruned);
        report.pruned.push(pruned);
    }
    // A sweep is owed for a mirror this run tightened, and for one an
    // earlier run tightened and stopped before its sweep (the index keeps
    // it pending, §9).
    if !opts.dry_run
        && let Ok(stores) = crate::export::Stores::from_env()
        && sweep_owed(&stores, any_tightened)
    {
        crate::custody::sweep::after_tightening(&stores, "a pruned job");
    }
    report.kept.sort_by(|a, b| a.job_id.cmp(&b.job_id));
    Ok(report)
}

/// Mirror the custody of the job directory `dir` into this host's lineage
/// index before the directory is removed (G13,
/// docs/EXPORT_BOUNDARY.md §5.6): once it is gone, the mirror is all that
/// says what the job read and whether it is Open, and a mirror ingest never
/// wrote, or wrote before a runtime addition or a tightening, would say
/// less than the directory did. See
/// [`crate::custody::record::mirror_before_prune`]. No index: nothing to
/// mirror into, and nothing to judge the job by once its directory is
/// gone (it is withheld). True when the mirror stopped holding the job
/// Open. An error keeps the directory.
fn mirror_custody(
    dir: &Path,
    start: crate::custody::record::PruneStart,
) -> crate::error::Result<bool> {
    let stores = crate::export::Stores::from_env()?;
    let lineage = match stores.lineage.try_exists() {
        Ok(true) => crate::lineage_db::LineageDb::open_at(&stores.lineage)?,
        Ok(false) => return Ok(false),
        Err(source) => {
            return Err(crate::error::TrainError::Io {
                path: stores.lineage.clone(),
                source,
            });
        }
    };
    let boundary = crate::export::ExportBoundary::open(&lineage, &stores)?;
    crate::custody::record::custody_before_prune(&stores, &boundary, dir, start)
}

/// Whether a prune owes a sweep (§9): it tightened a mirror, or the index
/// holds a job pending (a mirror an earlier run tightened, whose sweep
/// never ran). An index that cannot be read owes one.
pub(crate) fn sweep_owed(stores: &crate::export::Stores, tightened: bool) -> bool {
    if tightened {
        return true;
    }
    match stores.lineage.try_exists() {
        Ok(false) => false,
        Ok(true) => crate::lineage_db::LineageDb::open_at(&stores.lineage)
            .and_then(|lineage| lineage.custody_pending())
            .map_or(true, |pending| !pending.is_empty()),
        Err(_) => true,
    }
}

/// The state and the driver, read once more right before a directory is
/// removed (the liveness checks may have taken a while): why to keep it
/// after all.
fn recheck(candidate: &Candidate, now_unix: i64) -> Option<Why> {
    match classify(&candidate.job_id, &candidate.dir, now_unix) {
        Verdict::Expired(_) => {}
        Verdict::Keep(reason, detail) => return Some((reason, detail)),
        Verdict::NotRetained => {
            return Some((KeepReason::Unchecked, Some("changed while pruning".into())));
        }
    }
    match live_driver(&candidate.dir) {
        Ok(None) => None,
        Ok(Some(pid)) => Some((KeepReason::LiveDriver, Some(format!("pid {pid}")))),
        Err(e) => Some((KeepReason::Unchecked, Some(format!("driver: {e}")))),
    }
}

/// The text line of one removed (or, on a dry run, found) directory.
pub(crate) fn render_pruned(pruned: &Pruned, dry_run: bool) -> String {
    let verb = if dry_run { "would prune" } else { "prune" };
    let mut line = format!("{verb} {}", pruned.job_id);
    if pruned.resumed {
        line.push_str(" resumed");
    }
    if let Some(state) = &pruned.state {
        line.push_str(&format!(" {state}"));
    }
    if let Some(ended) = pruned.ended_unix {
        line.push_str(&format!(" ended={}", rfc3339(ended)));
    }
    if let Some(retain) = pruned.retain_secs {
        line.push_str(&format!(" retain={retain}s"));
    }
    line.push_str(&format!(" bytes={}", pruned.bytes));
    line
}

/// The text lines after the `prune` lines: the kept directories worth
/// naming, then a summary.
pub(crate) fn render_summary(report: &PruneReport) -> String {
    if report.busy {
        return "another `blut queue prune-jobs` is running; nothing pruned\n".to_string();
    }
    let mut out = String::new();
    for kept in report.kept.iter().filter(|k| k.reason.is_notable()) {
        out.push_str(&format!("keep {} {}", kept.job_id, kept.reason));
        if let Some(detail) = &kept.detail {
            out.push_str(&format!(" ({detail})"));
        }
        out.push('\n');
    }
    let verb = if report.dry_run {
        "would prune"
    } else {
        "pruned"
    };
    out.push_str(&format!(
        "{verb} {} job dir(s), {} bytes; kept {} retained; {} without --retain",
        report.pruned.len(),
        report.bytes,
        report.kept.len(),
        report.not_retained
    ));
    if report.deferred > 0 {
        out.push_str(&format!("; {} left for the next run", report.deferred));
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    const DAY: u64 = 86_400;

    /// A job directory under `root` with the given `launch.json` retention,
    /// and state written `ago` seconds before now.
    fn job(root: &Path, id: &str, retain: Option<u64>, state: Option<&str>, ago: u64) -> PathBuf {
        let dir = root.join(id);
        std::fs::create_dir_all(dir.join("stages/0")).unwrap();
        let mut launch =
            serde_json::json!({"schema": "blut.launch/v1", "code_identity": "00", "host": "h"});
        if let Some(retain) = retain {
            launch["retain_secs"] = retain.into();
        }
        std::fs::write(dir.join(LAUNCH_FILE), launch.to_string()).unwrap();
        std::fs::write(dir.join("stages/0/log"), "x".repeat(100)).unwrap();
        if let Some(state) = state {
            let path = dir.join(STATE_FILE);
            std::fs::write(&path, state).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(SystemTime::now() - Duration::from_secs(ago))
                .unwrap();
        }
        dir
    }

    fn now() -> i64 {
        jiff::Timestamp::now().as_second()
    }

    #[test]
    fn classify_reads_retention_state_and_age() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        let expired = job(root, "expired", Some(2 * DAY), Some("done"), 3 * DAY);
        let Verdict::Expired(candidate) = classify("expired", &expired, now()) else {
            panic!("expired");
        };
        assert_eq!(candidate.state.as_deref(), Some("done"));
        assert_eq!(candidate.retain_secs, Some(2 * DAY));
        assert!(!candidate.resumed);
        for state in ["failed", "cancelled"] {
            let dir = job(root, state, Some(60), Some(state), 120);
            assert!(
                matches!(classify(state, &dir, now()), Verdict::Expired(_)),
                "{state}"
            );
        }
        let young = job(root, "young", Some(2 * DAY), Some("done"), 3600);
        assert!(matches!(
            classify("young", &young, now()),
            Verdict::Keep(KeepReason::Young, Some(_))
        ));
        let running = job(root, "running", Some(1), Some("running"), 3 * DAY);
        assert_eq!(
            classify("running", &running, now()),
            Verdict::Keep(KeepReason::NotTerminal, Some("running".into()))
        );
        let no_state = job(root, "no-state", Some(1), None, 0);
        assert_eq!(
            classify("no-state", &no_state, now()),
            Verdict::Keep(KeepReason::NotTerminal, Some("no state".into()))
        );
        let no_retain = job(root, "no-retain", None, Some("done"), 30 * DAY);
        assert_eq!(
            classify("no-retain", &no_retain, now()),
            Verdict::NotRetained
        );
        let bad_launch = job(root, "bad-launch", Some(1), Some("done"), 30 * DAY);
        std::fs::write(bad_launch.join(LAUNCH_FILE), "{not json").unwrap();
        assert_eq!(
            classify("bad-launch", &bad_launch, now()),
            Verdict::NotRetained
        );
        let huge = job(root, "huge", Some(u64::MAX), Some("done"), 30 * DAY);
        assert!(matches!(
            classify("huge", &huge, now()),
            Verdict::Keep(KeepReason::Young, _)
        ));
    }

    fn marker(dir: &Path, job_id: &str) {
        let body = serde_json::to_vec(&record(job_id, 9)).unwrap();
        std::fs::write(dir.join(MARKER), body).unwrap();
    }

    /// Review of d12c9e7e, finding 4: a removal that stops part-way never
    /// leaves the custody record beside part of what it covers (the record
    /// goes first, so the predicate withholds the directory until it is
    /// gone), and its marker says whether its run mirrored the custody
    /// first, which a resumed run keeps.
    #[cfg(unix)]
    #[test]
    fn the_custody_record_goes_first_and_the_marker_says_it_was_mirrored() {
        use std::os::unix::fs::PermissionsExt as _;
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        let dir = job(root, "j", Some(1), Some("done"), 30 * DAY);
        let record_file = dir.join(crate::custody::CUSTODY_RECORD);
        std::fs::write(&record_file, "{}").unwrap();
        // Made last, so it is listed first: its removal fails.
        let stuck = dir.join("stuck").join("inner");
        std::fs::create_dir_all(&stuck).unwrap();
        std::fs::write(stuck.join("f"), "f").unwrap();
        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o500)).unwrap();
        let removed = remove_job_dir(&dir, b"{}");
        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(removed.is_err(), "the stuck folder stops it");
        assert!(!record_file.exists(), "the record went first");
        assert!(dir.join(MARKER).exists());

        for mirrored in [false, true] {
            let mut body = record("j", 9);
            body.custody_mirrored = mirrored;
            body.state_modified_ns = state_modified_ns(&dir).unwrap();
            std::fs::write(dir.join(MARKER), serde_json::to_vec(&body).unwrap()).unwrap();
            let Verdict::Expired(candidate) = classify("j", &dir, now()) else {
                panic!("a marker resumes");
            };
            assert!(candidate.resumed);
            assert_eq!(candidate.custody_mirrored, mirrored);
        }
    }

    /// Review finding (round 3): a job run again in a part-removed
    /// directory may have read and been tightened after the mirror its
    /// marker vouches for. Its marker is trusted only while `state` is as
    /// the first run read it, or gone.
    #[test]
    fn a_marker_vouches_for_the_mirror_only_while_the_job_has_not_run_since() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        let dir = job(root, "j", Some(1), Some("done"), 30 * DAY);
        let mut body = record("j", 9);
        body.custody_mirrored = true;
        body.state_modified_ns = state_modified_ns(&dir).unwrap();
        assert!(body.state_modified_ns.is_some());
        std::fs::write(dir.join(MARKER), serde_json::to_vec(&body).unwrap()).unwrap();
        let mirrored = || match classify("j", &dir, now()) {
            Verdict::Expired(candidate) => {
                assert!(candidate.resumed);
                candidate.custody_mirrored
            }
            other => panic!("a marker beside a terminal state resumes: {other:?}"),
        };
        assert!(mirrored(), "nothing ran since");

        // The job ran again and finished: `state` was written anew.
        let path = dir.join(STATE_FILE);
        std::fs::write(&path, "done").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(DAY))
            .unwrap();
        assert!(!mirrored(), "a run since outgrew the mirror");

        // A marker that names no `state` vouches only once `state` is gone.
        body.state_modified_ns = None;
        std::fs::write(dir.join(MARKER), serde_json::to_vec(&body).unwrap()).unwrap();
        assert!(!mirrored());
        std::fs::remove_file(&path).unwrap();
        assert!(mirrored(), "the removal got past everything but the marker");
    }

    #[test]
    fn a_prune_marker_resumes_unless_the_job_runs_again_or_it_is_not_ours() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path();
        // An earlier run removed launch.json and the state already.
        let half = job(root, "half", None, None, 0);
        std::fs::remove_file(half.join(LAUNCH_FILE)).unwrap();
        marker(&half, "half");
        let Verdict::Expired(candidate) = classify("half", &half, now()) else {
            panic!("a marker without a state resumes");
        };
        assert!(candidate.resumed);
        assert_eq!(candidate.expires_unix, i64::MIN);
        assert_eq!(candidate.state.as_deref(), Some("done"));
        assert_eq!(candidate.retain_secs, Some(2 * DAY));
        let rerun = job(root, "rerun", Some(1), Some("running"), 3 * DAY);
        marker(&rerun, "rerun");
        assert!(matches!(
            classify("rerun", &rerun, now()),
            Verdict::Keep(KeepReason::NotTerminal, _)
        ));
        // A marker that is not a record of this job is ignored.
        for (id, body) in [("junk", b"{}".to_vec()), ("other", b"x".to_vec())] {
            let dir = job(root, id, None, Some("done"), 30 * DAY);
            std::fs::write(dir.join(MARKER), body).unwrap();
            assert_eq!(classify(id, &dir, now()), Verdict::NotRetained, "{id}");
        }
        let moved = job(root, "moved", None, Some("done"), 30 * DAY);
        marker(&moved, "someone-else");
        assert_eq!(classify("moved", &moved, now()), Verdict::NotRetained);
    }

    #[cfg(unix)]
    #[test]
    fn removal_never_follows_a_symlink_and_resumes() {
        let root = tempfile::tempdir().unwrap();
        let outside = root.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("keep"), "precious").unwrap();
        let jobs = root.path().join("jobs");
        let dir = job(&jobs, "j", Some(1), Some("done"), 10);
        let launch = std::fs::metadata(dir.join(LAUNCH_FILE)).unwrap().len();
        assert_eq!(dir_bytes(&dir), 100 + 4 + launch);
        std::os::unix::fs::symlink(&outside, dir.join("link-dir")).unwrap();
        std::os::unix::fs::symlink(outside.join("keep"), dir.join("link-file")).unwrap();
        remove_job_dir(&dir, b"{}").unwrap();
        assert!(!dir.exists());
        assert_eq!(
            std::fs::read_to_string(outside.join("keep")).unwrap(),
            "precious"
        );

        // Interrupted after the state went: the marker and a stage remain.
        let dir = job(&jobs, "k", Some(1), None, 0);
        marker(&dir, "k");
        remove_job_dir(&dir, b"{}").unwrap();
        assert!(!dir.exists());
    }

    fn record(job_id: &str, bytes: u64) -> PruneRecord {
        PruneRecord {
            event: "prune".into(),
            at_unix: 1_800_000_000,
            jobs_dir: "/jobs".into(),
            job: Pruned {
                job_id: job_id.into(),
                state: Some("done".into()),
                ended_unix: Some(1_799_000_000),
                retain_secs: Some(2 * DAY),
                bytes,
                resumed: false,
            },
            custody_mirrored: false,
            state_modified_ns: None,
        }
    }

    #[test]
    fn the_log_is_appended_rotated_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path();
        append_record(dir, &record("a", 1)).unwrap();
        append_record(dir, &record("b", 2)).unwrap();
        let body = std::fs::read_to_string(dir.join(LOG_FILE)).unwrap();
        assert_eq!(body.lines().count(), 2);
        assert!(
            body.lines()
                .all(|line| line.starts_with("{\"event\":\"prune\"")),
            "{body}"
        );
        assert_eq!(pruned_record_in(dir, "b"), Some(record("b", 2)));
        assert_eq!(pruned_record_in(dir, "c"), None);

        // A full log moves to `.1`, which is still searched. (`write`, not
        // `append`: Windows refuses set_len on an append-only handle.)
        std::fs::OpenOptions::new()
            .write(true)
            .open(dir.join(LOG_FILE))
            .unwrap()
            .set_len(LOG_ROTATE_BYTES)
            .unwrap();
        append_record(dir, &record("c", 3)).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.join(LOG_FILE))
                .unwrap()
                .lines()
                .count(),
            1
        );
        assert_eq!(pruned_record_in(dir, "c"), Some(record("c", 3)));
        assert_eq!(pruned_record_in(dir, "a"), Some(record("a", 1)));
    }

    #[test]
    fn the_prune_lock_is_single_flight() {
        let dir = tempfile::tempdir().unwrap();
        let held = try_lock(dir.path()).unwrap();
        assert!(held.is_some());
        assert!(try_lock(dir.path()).unwrap().is_none());
        drop(held);
        assert!(try_lock(dir.path()).unwrap().is_some());
    }

    #[test]
    fn text_lines() {
        let pruned = record("20261208-100000-000000001", 4096).job;
        assert_eq!(
            render_pruned(&pruned, false),
            "prune 20261208-100000-000000001 done ended=2027-01-03T18:13:20Z \
             retain=172800s bytes=4096"
        );
        assert!(render_pruned(&pruned, true).starts_with("would prune 20261208-"));
        let resumed = Pruned {
            job_id: "j".into(),
            state: None,
            ended_unix: None,
            retain_secs: None,
            bytes: 7,
            resumed: true,
        };
        assert_eq!(render_pruned(&resumed, false), "prune j resumed bytes=7");

        let mut report = PruneReport::new(false, Path::new("/jobs"));
        report.pruned.push(pruned);
        report.bytes = 4096;
        report.kept = vec![
            Kept {
                job_id: "y".into(),
                reason: KeepReason::Young,
                detail: Some("until then".into()),
            },
            Kept {
                job_id: "z".into(),
                reason: KeepReason::LiveUnits,
                detail: Some("u.service".into()),
            },
        ];
        report.not_retained = 9;
        report.deferred = 2;
        assert_eq!(
            render_summary(&report),
            "keep z live_units (u.service)\n\
             pruned 1 job dir(s), 4096 bytes; kept 2 retained; 9 without --retain; \
             2 left for the next run\n"
        );
        report.busy = true;
        assert_eq!(
            render_summary(&report),
            "another `blut queue prune-jobs` is running; nothing pruned\n"
        );
    }

    #[test]
    fn report_json_shape() {
        let mut report = PruneReport::new(true, Path::new("/jobs"));
        report.kept.push(Kept {
            job_id: "k".into(),
            reason: KeepReason::Paused,
            detail: None,
        });
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            serde_json::json!({
                "schema": REPORT_SCHEMA,
                "dry_run": true,
                "jobs_dir": "/jobs",
                "busy": false,
                "pruned": [],
                "bytes": 0,
                "kept": [{"job_id": "k", "reason": "paused"}],
                "not_retained": 0,
                "deferred": 0
            })
        );
    }
}
