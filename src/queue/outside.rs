// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Outside jobs: work the machine's slot wrappers (`heavy`, `oneoff`,
//! `priority-build`) run in flock slots of their own, which BLUT does not
//! schedule (docs/HOST_SCHEDULING.md, "Outside jobs"). The wrappers note each
//! job here and the local queue views show them, read-only, as a separate
//! group. BLUT never schedules, pauses or cancels one.
//!
//! **Local only.** An outside job holds a command line, a folder and a
//! session name of this machine. It is never part of a
//! [`QueueSnapshot`](blut_types::queue::QueueSnapshot), so no export,
//! notification, typed or remote view can carry one: the export boundary is
//! an allowlist and this module is simply not in it
//! (docs/EXPORT_BOUNDARY.md §11). The readers here are in blut-web's
//! `disallowed-methods`; only its local view for the box owner calls them.
//!
//! **Records.** One small JSON file per job and phase in [`dir`]
//! (`$BLUT_OUTSIDE_DIR`, else `$XDG_RUNTIME_DIR/blut/outside`, else the
//! admission state directory's `outside/`): `<id>.wait.json` when the
//! wrapper starts waiting for a slot, `<id>.run.json` when it holds one,
//! `<id>.end.json` when the job has ended. Each file is written once, to a
//! temporary name and renamed into place, so a reader never sees half a
//! record, and writers never share a file: any number may write at once
//! without a lock, and the phases of one job may land in any order (the
//! wrapper sends them in the background). A reader merges the phases.
//!
//! **Bounded.** A job whose wrapper process is gone without an `end` (it was
//! killed) is dropped by every reader, and its files are deleted by the next
//! [`note_at`] of a `wait`, as are ended jobs past [`ENDED_KEEP_MS`], files
//! older than [`MAX_AGE_MS`], and the oldest jobs past [`MAX_JOBS`].
//! Command lines and folders are cut to [`MAX_TEXT`] characters.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};

/// Schema tag of a record file and of `blut queue outside list --json`.
pub const OUTSIDE_SCHEMA: &str = "blut.outside-jobs/v1";

/// The variable that names the records' directory.
pub const DIR_ENV: &str = "BLUT_OUTSIDE_DIR";

/// How long an ended job stays shown.
pub const ENDED_KEEP_MS: u64 = 10 * 60 * 1000;

/// The most ended jobs kept.
pub const MAX_ENDED: usize = 32;

/// The most jobs kept in all.
pub const MAX_JOBS: usize = 256;

/// A record older than this is deleted whatever its process says (a host
/// without `/proc` cannot tell a dead wrapper).
pub const MAX_AGE_MS: u64 = 7 * 24 * 60 * 60 * 1000;

/// The longest command, folder, pool or session kept, in characters.
pub const MAX_TEXT: usize = 240;

/// The longest job id.
pub const MAX_ID: usize = 64;

/// A phase of an outside job, in the order a wrapper reaches them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Waiting for a slot.
    Wait,
    /// Holding a slot: the command runs.
    Run,
    /// Ended (the command exited, or no slot came).
    End,
}

impl Phase {
    fn file_word(self) -> &'static str {
        match self {
            Phase::Wait => "wait",
            Phase::Run => "run",
            Phase::End => "end",
        }
    }

    fn of_file_word(word: &str) -> Option<Self> {
        match word {
            "wait" => Some(Phase::Wait),
            "run" => Some(Phase::Run),
            "end" => Some(Phase::End),
            _ => None,
        }
    }
}

/// The state an outside job is shown in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutsideState {
    /// Waiting for a slot of its pool.
    Waiting,
    /// Running in a slot.
    Running,
    /// Ended.
    Ended,
}

impl OutsideState {
    /// The lower-case word the views print.
    pub fn word(self) -> &'static str {
        match self {
            OutsideState::Waiting => "waiting",
            OutsideState::Running => "running",
            OutsideState::Ended => "ended",
        }
    }
}

/// What a wrapper notes: one phase of one job.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Note {
    /// The wrapper's id of the job: `[A-Za-z0-9._-]`, at most [`MAX_ID`].
    pub id: String,
    /// The wrapper's pool (`4tb`, `wd`, `oneoff`).
    pub pool: String,
    /// The wrapper's own process, which lives as long as the job.
    pub pid: u32,
    /// The command (on `wait`).
    pub command: Vec<String>,
    /// The folder it runs in (on `wait`).
    pub cwd: Option<PathBuf>,
    /// The session it came from; derived from the folder and the command
    /// when not given ([`session_of`]).
    pub session: Option<String>,
    /// The slot it holds (on `run`), e.g. `oneoff-slot1`.
    pub slot: Option<String>,
    /// The exit code (on `end`).
    pub exit_code: Option<i32>,
}

/// One record file: a phase of a job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Mark {
    schema: String,
    id: String,
    phase: Phase,
    at_unix_ms: u64,
    pool: String,
    pid: u32,
    /// The process's start time in clock ticks since boot
    /// (`/proc/<pid>/stat` field 22), so a reused pid is not taken for the
    /// wrapper.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pid_start: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    command: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cwd: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    session: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    slot: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
}

/// An outside job as the views show it: its phases merged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutsideJob {
    /// The wrapper's id.
    pub id: String,
    /// The wrapper's pool.
    pub pool: String,
    /// Waiting, running or ended.
    pub state: OutsideState,
    /// The wrapper's process.
    pub pid: u32,
    /// The command, cut to [`MAX_TEXT`] characters.
    pub command: Option<String>,
    /// The folder, cut to [`MAX_TEXT`] characters.
    pub cwd: Option<String>,
    /// The session it came from.
    pub session: Option<String>,
    /// The slot it holds or held.
    pub slot: Option<String>,
    /// When it began waiting (unix ms).
    pub queued_unix_ms: Option<u64>,
    /// When it got its slot (unix ms).
    pub started_unix_ms: Option<u64>,
    /// When it ended (unix ms).
    pub ended_unix_ms: Option<u64>,
    /// Its exit code, once ended.
    pub exit_code: Option<i32>,
}

impl OutsideJob {
    /// How long it waited for its slot, or has waited so far.
    pub fn waited_ms(&self, now_ms: u64) -> Option<u64> {
        let from = self.queued_unix_ms?;
        let to = self
            .started_unix_ms
            .or(self.ended_unix_ms)
            .unwrap_or(now_ms);
        Some(to.saturating_sub(from))
    }

    /// How long it ran in its slot, or has run so far.
    pub fn ran_ms(&self, now_ms: u64) -> Option<u64> {
        let from = self.started_unix_ms?;
        Some(self.ended_unix_ms.unwrap_or(now_ms).saturating_sub(from))
    }
}

/// The list `blut queue outside list --json` prints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutsideList {
    /// Always [`OUTSIDE_SCHEMA`].
    pub schema: String,
    /// When it was read (unix ms).
    pub generated_unix_ms: u64,
    /// Waiting jobs first, then running, then ended; each by when it began
    /// waiting.
    pub jobs: Vec<OutsideJob>,
}

/// The records' directory, not created: `$BLUT_OUTSIDE_DIR` (absolute),
/// else `$XDG_RUNTIME_DIR/blut/outside`, else `outside/` in the admission
/// state directory.
pub fn dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os(DIR_ENV).filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(dir);
        if !dir.is_absolute() {
            return Err(TrainError::other(format!(
                "${DIR_ENV} must be an absolute path, got {}",
                dir.display()
            )));
        }
        return Ok(dir);
    }
    if let Some(run) = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        return Ok(run.join("blut").join("outside"));
    }
    Ok(crate::paths::locate_admission_state_dir()?.join("outside"))
}

/// Note one phase of an outside job in [`dir`] at the current time.
pub fn note(phase: Phase, note: &Note) -> Result<()> {
    note_at(&dir()?, phase, note, now_unix_ms())
}

/// The outside jobs in [`dir`] at the current time. Read-only.
pub fn list() -> Result<OutsideList> {
    let now = now_unix_ms();
    Ok(OutsideList {
        schema: OUTSIDE_SCHEMA.to_string(),
        generated_unix_ms: now,
        jobs: list_at(&dir()?, now)?,
    })
}

/// Note one phase of an outside job in `dir`, at `now_ms`: one file,
/// written to a temporary name and renamed into place. A `wait` also prunes
/// the directory ([`prune_at`]).
pub fn note_at(dir: &Path, phase: Phase, note: &Note, now_ms: u64) -> Result<()> {
    check_id(&note.id)?;
    create_private_dir(dir)?;
    let (command, cwd, session) = if phase == Phase::Wait {
        let command = (!note.command.is_empty()).then(|| command_text(&note.command));
        let cwd = note.cwd.as_ref().map(|p| cut(&p.to_string_lossy()));
        let session = note
            .session
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(cut)
            .or_else(|| session_of(note.cwd.as_deref(), &note.command));
        (command, cwd, session)
    } else {
        (None, None, None)
    };
    let mark = Mark {
        schema: OUTSIDE_SCHEMA.to_string(),
        id: note.id.clone(),
        phase,
        at_unix_ms: now_ms,
        pool: cut(&note.pool),
        pid: note.pid,
        pid_start: process_start(note.pid),
        command,
        cwd,
        session,
        slot: note.slot.as_deref().map(cut),
        exit_code: note.exit_code.filter(|_| phase == Phase::End),
    };
    let bytes = serde_json::to_vec(&mark).map_err(|e| TrainError::other(e.to_string()))?;
    let path = dir.join(format!("{}.{}.json", note.id, phase.file_word()));
    let tmp = dir.join(format!(
        ".{}.{}.{}.tmp",
        note.id,
        phase.file_word(),
        std::process::id()
    ));
    std::fs::write(&tmp, &bytes).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    if let Err(source) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(TrainError::Io { path, source });
    }
    if phase == Phase::Wait {
        prune_at(dir, now_ms)?;
    }
    Ok(())
}

/// The outside jobs in `dir` at `now_ms`: waiting, then running, then
/// ended, each by when it began waiting. A job whose wrapper is gone
/// without an `end`, an ended job past [`ENDED_KEEP_MS`] and a record past
/// [`MAX_AGE_MS`] are left out. Reads only; a missing directory is no jobs.
pub fn list_at(dir: &Path, now_ms: u64) -> Result<Vec<OutsideJob>> {
    let (jobs, _) = read_jobs(dir, now_ms)?;
    let mut shown: Vec<OutsideJob> = jobs
        .into_values()
        .filter(|j| j.keep)
        .map(|j| j.job)
        .collect();
    shown.sort_by_key(|j| {
        let rank = match j.state {
            OutsideState::Waiting => 0,
            OutsideState::Running => 1,
            OutsideState::Ended => 2,
        };
        (
            rank,
            j.queued_unix_ms.or(j.started_unix_ms).unwrap_or(0),
            j.id.clone(),
        )
    });
    let ended = shown
        .iter()
        .filter(|j| j.state == OutsideState::Ended)
        .count();
    if ended > MAX_ENDED {
        // The most recently ended ones.
        let mut ends: Vec<u64> = shown
            .iter()
            .filter(|j| j.state == OutsideState::Ended)
            .map(|j| j.ended_unix_ms.unwrap_or(0))
            .collect();
        ends.sort_unstable_by(|a, b| b.cmp(a));
        let floor = ends[MAX_ENDED - 1];
        let mut room = MAX_ENDED;
        shown.retain(|j| {
            if j.state != OutsideState::Ended {
                return true;
            }
            if j.ended_unix_ms.unwrap_or(0) >= floor && room > 0 {
                room -= 1;
                true
            } else {
                false
            }
        });
    }
    Ok(shown)
}

/// Delete the records [`list_at`] leaves out, stale temporary files, and
/// the oldest jobs past [`MAX_JOBS`] and ended jobs past [`MAX_ENDED`].
/// Returns how many files it deleted. A file another writer deleted first
/// is not an error.
pub fn prune_at(dir: &Path, now_ms: u64) -> Result<usize> {
    let (jobs, stale_tmp) = read_jobs(dir, now_ms)?;
    let mut gone = Vec::new();
    let mut kept: Vec<(u64, String)> = Vec::new();
    for (id, job) in &jobs {
        if job.keep {
            let first = job
                .job
                .queued_unix_ms
                .or(job.job.started_unix_ms)
                .or(job.job.ended_unix_ms)
                .unwrap_or(0);
            kept.push((first, id.clone()));
        } else {
            gone.push(id.clone());
        }
    }
    // Ended jobs past MAX_ENDED, the earliest ended first.
    let mut ended: Vec<(u64, String)> = jobs
        .iter()
        .filter(|(_, j)| j.keep && j.job.state == OutsideState::Ended)
        .map(|(id, j)| (j.job.ended_unix_ms.unwrap_or(0), id.clone()))
        .collect();
    ended.sort();
    let over = ended.len().saturating_sub(MAX_ENDED);
    gone.extend(ended.iter().take(over).map(|k| k.1.clone()));
    kept.retain(|k| !gone.contains(&k.1));
    // Then any job past MAX_JOBS, oldest first.
    kept.sort();
    let over = kept.len().saturating_sub(MAX_JOBS);
    gone.extend(kept.iter().take(over).map(|k| k.1.clone()));
    let mut deleted = 0;
    for id in gone {
        for phase in [Phase::Wait, Phase::Run, Phase::End] {
            let path = dir.join(format!("{id}.{}.json", phase.file_word()));
            if std::fs::remove_file(&path).is_ok() {
                deleted += 1;
            }
        }
    }
    for tmp in stale_tmp {
        if std::fs::remove_file(&tmp).is_ok() {
            deleted += 1;
        }
    }
    Ok(deleted)
}

/// A job as read, and whether [`list_at`] shows it.
struct ReadJob {
    job: OutsideJob,
    keep: bool,
}

/// Every job in `dir`, merged from its phase files, with whether it is
/// kept; and the temporary files older than a minute (a writer that died
/// between write and rename).
fn read_jobs(dir: &Path, now_ms: u64) -> Result<(BTreeMap<String, ReadJob>, Vec<PathBuf>)> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok((BTreeMap::new(), Vec::new()));
        }
        Err(source) => {
            return Err(TrainError::Io {
                path: dir.to_path_buf(),
                source,
            });
        }
    };
    let mut marks: BTreeMap<String, Vec<Mark>> = BTreeMap::new();
    let mut stale_tmp = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.starts_with('.') && name.ends_with(".tmp") {
            let old = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age.as_secs() > 60);
            if old {
                stale_tmp.push(entry.path());
            }
            continue;
        }
        let Some(stem) = name.strip_suffix(".json") else {
            continue;
        };
        let Some((id, word)) = stem.rsplit_once('.') else {
            continue;
        };
        let Some(phase) = Phase::of_file_word(word) else {
            continue;
        };
        if check_id(id).is_err() {
            continue;
        }
        // A file being replaced or deleted under us is skipped, not an error.
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        let Ok(mark) = serde_json::from_slice::<Mark>(&bytes) else {
            continue;
        };
        if mark.id != id || mark.phase != phase || mark.schema != OUTSIDE_SCHEMA {
            continue;
        }
        marks.entry(id.to_string()).or_default().push(mark);
    }
    let mut jobs = BTreeMap::new();
    for (id, mut phases) in marks {
        phases.sort_by_key(|m| m.phase);
        let job = merge(&id, &phases);
        let newest = phases.iter().map(|m| m.at_unix_ms).max().unwrap_or(0);
        let keep = now_ms.saturating_sub(newest) <= MAX_AGE_MS
            && match job.state {
                OutsideState::Ended => job
                    .ended_unix_ms
                    .is_some_and(|at| now_ms.saturating_sub(at) <= ENDED_KEEP_MS),
                _ => phases.iter().any(|m| process_alive(m.pid, m.pid_start)),
            };
        jobs.insert(id, ReadJob { job, keep });
    }
    Ok((jobs, stale_tmp))
}

/// One job from its phases (sorted wait, run, end): each field from the
/// phase that carries it.
fn merge(id: &str, phases: &[Mark]) -> OutsideJob {
    let at = |phase: Phase| {
        phases
            .iter()
            .find(|m| m.phase == phase)
            .map(|m| m.at_unix_ms)
    };
    let first = |f: fn(&Mark) -> Option<String>| phases.iter().find_map(f);
    let state = if at(Phase::End).is_some() {
        OutsideState::Ended
    } else if at(Phase::Run).is_some() {
        OutsideState::Running
    } else {
        OutsideState::Waiting
    };
    let last = phases.last();
    OutsideJob {
        id: id.to_string(),
        pool: phases
            .iter()
            .map(|m| m.pool.clone())
            .find(|p| !p.is_empty())
            .unwrap_or_default(),
        state,
        pid: last.map(|m| m.pid).unwrap_or(0),
        command: first(|m| m.command.clone()),
        cwd: first(|m| m.cwd.clone()),
        session: first(|m| m.session.clone()),
        slot: first(|m| m.slot.clone()),
        queued_unix_ms: at(Phase::Wait),
        started_unix_ms: at(Phase::Run),
        ended_unix_ms: at(Phase::End),
        exit_code: phases.iter().find_map(|m| m.exit_code),
    }
}

/// A job id is `[A-Za-z0-9._-]`, 1 to [`MAX_ID`] characters, not starting
/// with a dot: it names files.
fn check_id(id: &str) -> Result<()> {
    let ok = !id.is_empty()
        && id.len() <= MAX_ID
        && !id.starts_with('.')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(TrainError::other(format!(
            "an outside job id is 1 to {MAX_ID} of [A-Za-z0-9._-], not starting with '.'"
        )))
    }
}

fn create_private_dir(dir: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder.create(dir).map_err(|source| TrainError::Io {
        path: dir.to_path_buf(),
        source,
    })
}

/// `text` without control characters, cut to [`MAX_TEXT`] characters (an
/// ellipsis marks a cut).
fn cut(text: &str) -> String {
    let clean: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if clean.chars().count() <= MAX_TEXT {
        clean
    } else {
        let mut out: String = clean.chars().take(MAX_TEXT - 1).collect();
        out.push('…');
        out
    }
}

/// The command as one line: its words joined by spaces, a word with a space
/// in it quoted, cut to [`MAX_TEXT`].
fn command_text(command: &[String]) -> String {
    let words: Vec<String> = command
        .iter()
        .map(|w| {
            if w.is_empty() || w.contains(char::is_whitespace) {
                format!("'{w}'")
            } else {
                w.clone()
            }
        })
        .collect();
    cut(&words.join(" "))
}

/// The session a job came from, read from its folder and its command:
///
/// - a Claude Code scratchpad (`…/claude-tmp/claude-<uid>/<project>/<session>/…`)
///   in either: `claude <project> <first 8 of session>`;
/// - an agent worktree (`…/<project>-worktrees/<name>`, `…/.claude/worktrees/<name>`
///   or `…/<project>/worktrees/<name>`) as the folder: `<project>/<name>`;
/// - else the folder's last two parts.
pub fn session_of(cwd: Option<&Path>, command: &[String]) -> Option<String> {
    let cwd_text = cwd.map(|p| p.to_string_lossy().into_owned());
    for text in cwd_text.iter().chain(command.iter()) {
        if let Some(session) = claude_session(text) {
            return Some(cut(&session));
        }
    }
    let cwd = cwd?;
    let parts: Vec<String> = cwd
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(p) => Some(p.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    for (i, part) in parts.iter().enumerate() {
        let Some(name) = parts.get(i + 1) else { break };
        if let Some(project) = part.strip_suffix("-worktrees").filter(|p| !p.is_empty()) {
            return Some(cut(&format!("{project}/{name}")));
        }
        if part == "worktrees" && i > 0 {
            let owner = &parts[i - 1];
            let project = if owner == ".claude" && i > 1 {
                &parts[i - 2]
            } else {
                owner
            };
            return Some(cut(&format!("{project}/{name}")));
        }
    }
    match parts.as_slice() {
        [] => None,
        [one] => Some(cut(one)),
        [.., a, b] => Some(cut(&format!("{a}/{b}"))),
    }
}

/// `claude <project> <session8>` from a path through a Claude Code
/// scratchpad, `…/claude-tmp/claude-<uid>/<project>/<session>/…`.
fn claude_session(text: &str) -> Option<String> {
    let at = text.find("claude-tmp/claude-")?;
    let mut parts = text[at..].split('/').skip(2);
    let project = parts.next().filter(|p| !p.is_empty())?;
    let session = parts.next().filter(|p| !p.is_empty())?;
    let project = project
        .rsplit('-')
        .find(|p| !p.is_empty())
        .unwrap_or(project);
    let short: String = session.chars().take(8).collect();
    Some(format!("claude {project} {short}"))
}

/// The start time of process `pid` in clock ticks since boot, where
/// `/proc` says it.
fn process_start(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // Field 2 (the name) may hold spaces and parentheses: count from the
    // last ')'. Field 22 is the 20th after it.
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// Whether process `pid` still runs and, when its start time was recorded,
/// is the same process. Without `/proc` (another OS) a pid cannot be
/// checked and counts as alive; [`MAX_AGE_MS`] bounds such records.
fn process_alive(pid: u32, start: Option<u64>) -> bool {
    if pid == 0 {
        return false;
    }
    if !Path::new("/proc/self/stat").exists() {
        return true;
    }
    match (process_start(pid), start) {
        (None, _) => false,
        (Some(now), Some(then)) => now == then,
        (Some(_), None) => true,
    }
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
#[path = "outside_tests.rs"]
mod tests;
