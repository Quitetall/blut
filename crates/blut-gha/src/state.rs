// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The state snapshot, `~/.local/state/blut-gha/snapshot.json`.
//!
//! One file is both the poller's memory between ticks (ETags, body hashes,
//! the jobs of each active run, the shadow tickets, the budget) and the view
//! `blut-gha status` and `ciq` read without calling the API. It holds no
//! token, no JWT and no key: none of its types has a field for one. It is
//! written atomically with mode 0600, under a directory of mode 0700.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::budget::Budget;
use crate::config::{GhaConfig, Mode};
use crate::github::{RunList, RunObs, days_from_civil};
use crate::reconcile::{Action, EndedTicket, JobObs, JobStatus, TicketObs, TicketState};
use crate::visibility::Visibility;

/// The snapshot's schema name.
pub const SCHEMA: &str = "blut-gha.state/v1";
/// The snapshot's file name.
pub const SNAPSHOT_FILE: &str = "snapshot.json";
/// The tick lock's file name.
pub const LOCK_FILE: &str = "tick.lock";

/// How the last tick ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Outcome {
    /// No tick has run.
    #[default]
    None,
    /// It polled every repository it could.
    Ok,
    /// The budget held it (reserve or back-off): no requests.
    Held,
    /// The installation's repositories differ from gha.toml: it acted on nothing.
    ScopeMismatch,
    /// A repository is refused, or GitHub refused the credential or a grant.
    Refused,
    /// The credential or the config cannot be used.
    ConfigError,
    /// A transient failure; the next tick retries.
    Failed,
}

/// The last tick.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TickRecord {
    /// When it started, Unix seconds.
    pub started_at: u64,
    /// How it ended.
    pub outcome: Outcome,
    /// Its exit code.
    pub exit_code: u8,
    /// What it said.
    #[serde(default)]
    pub message: String,
    /// Requests sent.
    pub requests: u32,
    /// Of those, answered 304.
    pub not_modified: u32,
    /// Some served repository had queued or running work.
    pub active: bool,
    /// Some list differed from the tick before.
    pub changed: bool,
}

/// The installation as the last tick saw it.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstallationRecord {
    /// Its id.
    pub id: u64,
    /// `all` or `selected`.
    pub repository_selection: String,
    /// The repositories it lists (`owner/repo`).
    pub repositories: Vec<String>,
    /// What the poll token was granted. The token itself is never stored.
    pub poll_permissions: BTreeMap<String, String>,
    /// When the poll token expires (it lives in memory only, for one tick).
    #[serde(default)]
    pub poll_token_expires_at: String,
}

/// One cached run list.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListCache {
    /// Its ETag.
    #[serde(default)]
    pub etag: Option<String>,
    /// SHA-256 of its body.
    #[serde(default)]
    pub hash: String,
    /// `total_count`.
    #[serde(default)]
    pub total: u64,
    /// Its runs.
    #[serde(default)]
    pub runs: Vec<RunObs>,
}

/// The cached jobs of one active run.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobsCache {
    /// The run's `updated_at` these jobs were read at.
    #[serde(default)]
    pub updated_at: String,
    /// The jobs list's ETag.
    #[serde(default)]
    pub etag: Option<String>,
    /// SHA-256 of its body.
    #[serde(default)]
    pub hash: String,
    /// The jobs.
    #[serde(default)]
    pub jobs: Vec<JobObs>,
}

/// Counts for `status` and `ciq`.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoSummary {
    /// Runs in the queued list.
    pub queued_runs: u64,
    /// Runs in the in-progress list.
    pub in_progress_runs: u64,
    /// Jobs waiting for a runner.
    pub queued_jobs: u64,
    /// Of those, ones this runner's labels can serve.
    pub matching_jobs: u64,
    /// Jobs on a runner.
    pub in_progress_jobs: u64,
    /// Waiting tickets.
    pub waiting_tickets: u64,
}

/// One served repository.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoState {
    /// `github.com/owner/repo`.
    #[serde(default)]
    pub project: String,
    /// `shadow` or `live`.
    #[serde(default)]
    pub mode: Mode,
    /// The runner labels.
    #[serde(default)]
    pub labels: Vec<String>,
    /// The blut pool.
    #[serde(default)]
    pub pool: String,
    /// The last visibility answer.
    #[serde(default)]
    pub visibility: Option<Visibility>,
    /// Whether the last tick served it.
    #[serde(default)]
    pub served: bool,
    /// When it was last read in full, Unix seconds.
    #[serde(default)]
    pub observed_at: Option<u64>,
    /// The run lists, by `queued` / `in_progress`.
    #[serde(default)]
    pub lists: BTreeMap<RunList, ListCache>,
    /// The jobs of each active run, by run id.
    #[serde(default)]
    pub jobs: BTreeMap<u64, JobsCache>,
    /// The tickets held (in shadow mode, the ones it would hold).
    #[serde(default)]
    pub tickets: Vec<TicketObs>,
    /// Tickets that ended while their job was still around.
    #[serde(default)]
    pub ended: Vec<EndedTicket>,
    /// The last tick's decisions for it.
    #[serde(default)]
    pub last_actions: Vec<Action>,
    /// When `last_actions` were decided.
    #[serde(default)]
    pub last_actions_at: Option<u64>,
    /// Counts.
    #[serde(default)]
    pub summary: RepoSummary,
}

impl RepoState {
    /// Every job of the cached active runs.
    pub fn all_jobs(&self) -> impl Iterator<Item = &JobObs> {
        self.jobs.values().flat_map(|c| c.jobs.iter())
    }

    /// Recount [`RepoState::summary`].
    pub fn recount(&mut self, runner_labels: &std::collections::BTreeSet<String>) {
        let count = |s: JobStatus| self.all_jobs().filter(|j| j.status == s).count() as u64;
        self.summary = RepoSummary {
            queued_runs: self
                .lists
                .get(&RunList::Queued)
                .map_or(0, |l| l.runs.len() as u64),
            in_progress_runs: self
                .lists
                .get(&RunList::InProgress)
                .map_or(0, |l| l.runs.len() as u64),
            queued_jobs: count(JobStatus::Queued),
            matching_jobs: self
                .all_jobs()
                .filter(|j| {
                    j.status == JobStatus::Queued
                        && crate::reconcile::labels_match(&j.labels, runner_labels)
                })
                .count() as u64,
            in_progress_jobs: count(JobStatus::InProgress),
            waiting_tickets: self
                .tickets
                .iter()
                .filter(|t| t.state == TicketState::Waiting)
                .count() as u64,
        };
    }
}

/// The whole snapshot.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    /// [`SCHEMA`].
    pub schema: String,
    /// When it was written, Unix seconds.
    #[serde(default)]
    pub written_at: u64,
    /// The last tick.
    #[serde(default)]
    pub tick: TickRecord,
    /// The budget and the cadence.
    #[serde(default)]
    pub budget: Budget,
    /// The installation.
    #[serde(default)]
    pub installation: Option<InstallationRecord>,
    /// By `owner/repo`.
    #[serde(default)]
    pub repos: BTreeMap<String, RepoState>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            schema: SCHEMA.to_string(),
            written_at: 0,
            tick: TickRecord::default(),
            budget: Budget::default(),
            installation: None,
            repos: BTreeMap::new(),
        }
    }
}

impl Snapshot {
    /// Read the snapshot in `dir`. `Ok(None)` when there is none yet.
    pub fn load(dir: &Path) -> Result<Option<Self>, String> {
        let path = dir.join(SNAPSHOT_FILE);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let snap: Snapshot = serde_json::from_slice(&bytes)
            .map_err(|e| format!("{} is not a snapshot: {e}", path.display()))?;
        if snap.schema != SCHEMA {
            return Err(format!(
                "{} has schema {:?}, not {SCHEMA:?}",
                path.display(),
                snap.schema
            ));
        }
        Ok(Some(snap))
    }

    /// Write it atomically to `dir`, mode 0600.
    pub fn save(&mut self, dir: &Path, now: u64) -> std::io::Result<()> {
        self.written_at = now;
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        write_private(&dir.join(SNAPSHOT_FILE), &bytes)
    }

    /// Follow the config: add new repositories, drop removed ones, and
    /// refresh what each one is configured as.
    pub fn sync_config(&mut self, cfg: &GhaConfig) {
        self.repos
            .retain(|name, _| cfg.repos.iter().any(|r| &r.name == name));
        for r in &cfg.repos {
            let st = self.repos.entry(r.name.clone()).or_default();
            st.project = r.project();
            st.mode = r.mode;
            st.pool = r.pool_name();
            if st.labels != r.label_key() {
                // Tickets were filed for other labels: they are not this key's.
                st.tickets.clear();
                st.labels = r.label_key();
            }
        }
    }
}

/// Write `bytes` to `path` atomically, mode 0600, creating the directory
/// with mode 0700.
pub fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| std::io::Error::other("no parent directory"))?;
    create_private_dir(dir)?;
    let name = path
        .file_name()
        .ok_or_else(|| std::io::Error::other("no file name"))?
        .to_string_lossy();
    let tmp = dir.join(format!(".{name}.tmp.{}", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let result = (|| {
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Create `dir` (and its parents) with mode 0700 for the last level.
pub fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        b.mode(0o700);
    }
    b.create(dir)
}

/// `$XDG_STATE_HOME/blut-gha`, else `~/.local/state/blut-gha`.
pub fn state_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    if let Some(x) = env("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(x).join("blut-gha"));
    }
    match env("HOME").filter(|v| !v.is_empty()) {
        Some(h) => Ok(PathBuf::from(h)
            .join(".local")
            .join("state")
            .join("blut-gha")),
        None => Err("neither XDG_STATE_HOME nor HOME is set".into()),
    }
}

/// An exclusive lock on the state directory for one tick.
pub struct TickLock {
    _file: File,
}

impl TickLock {
    /// Take the lock, or `Ok(None)` when another tick holds it.
    pub fn acquire(dir: &Path) -> std::io::Result<Option<Self>> {
        create_private_dir(dir)?;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            opts.mode(0o600);
        }
        let file = opts.open(dir.join(LOCK_FILE))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(e)) => Err(e),
        }
    }
}

/// Now, in Unix seconds.
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `2026-12-10T12:34:56Z`.
pub fn fmt_time(t: u64) -> String {
    let days = (t / 86_400) as i64;
    let secs = t % 86_400;
    // civil_from_days, the inverse of days_from_civil.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    debug_assert_eq!(days_from_civil(y, m, d), days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}

/// Retry `take` until it yields, for at most 10 s: for tests that take a
/// file lock right after dropping it.
///
/// Our locks are flocks, which belong to the open file description, and every
/// test runs in one process. When another test thread spawns a child, the
/// child gets a copy of the fd table, held locks included. The fds are
/// O_CLOEXEC, so the copy closes at execve, but between clone and execve that
/// child keeps a dropped lock alive; on a loaded machine for milliseconds
/// (#279). Production cannot hit this: each tick and each runner is its own
/// single-threaded process. The wait is bounded, so a lock that is never
/// released still fails the test.
#[cfg(test)]
pub(crate) fn eventually<T>(what: &str, mut take: impl FnMut() -> Option<T>) -> T {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if let Some(t) = take() {
            return t;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{what}: not free within 10 s"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::github::parse_time;

    #[test]
    fn times_round_trip() {
        for t in [0, 951_782_400, 1_796_906_096, 1_800_000_000, 4_102_444_800] {
            assert_eq!(parse_time(&fmt_time(t)), Some(t), "{}", fmt_time(t));
        }
        assert_eq!(fmt_time(1_796_906_096), "2026-12-10T12:34:56Z");
    }

    #[test]
    fn snapshot_round_trips_with_private_modes() {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state").join("blut-gha");
        assert_eq!(Snapshot::load(&state).unwrap(), None);
        let mut s = Snapshot::default();
        s.repos.insert("o/r".into(), RepoState::default());
        s.repos
            .get_mut("o/r")
            .unwrap()
            .jobs
            .insert(5, JobsCache::default());
        s.save(&state, 9).unwrap();
        let back = Snapshot::load(&state).unwrap().unwrap();
        assert_eq!(back, s);
        assert_eq!(back.written_at, 9);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&state.join(SNAPSHOT_FILE)), 0o600);
            assert_eq!(mode(&state), 0o700);
        }
        // No stray temp files.
        let names: Vec<_> = std::fs::read_dir(&state)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from(SNAPSHOT_FILE)]);
        // Another schema is refused, not misread.
        std::fs::write(state.join(SNAPSHOT_FILE), br#"{"schema":"other/v9"}"#).unwrap();
        assert!(Snapshot::load(&state).unwrap_err().contains("schema"));
    }

    #[test]
    fn the_tick_lock_is_exclusive() {
        let dir = tempfile::tempdir().unwrap();
        let a = TickLock::acquire(dir.path()).unwrap();
        assert!(a.is_some());
        assert!(TickLock::acquire(dir.path()).unwrap().is_none());
        drop(a);
        eventually("the dropped tick lock", || {
            TickLock::acquire(dir.path()).unwrap()
        });
    }

    #[test]
    fn state_dir_follows_xdg_then_home() {
        let env = |vars: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                vars.iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| OsString::from(v))
            }
        };
        assert_eq!(
            state_dir(&env(&[("HOME", "/h")])).unwrap(),
            PathBuf::from("/h/.local/state/blut-gha")
        );
        assert_eq!(
            state_dir(&env(&[("HOME", "/h"), ("XDG_STATE_HOME", "/s")])).unwrap(),
            PathBuf::from("/s/blut-gha")
        );
        assert!(state_dir(&env(&[])).is_err());
    }
}
