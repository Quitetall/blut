// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `track-state.json`: the sidecar's memory between polls.
//!
//! One entry per (root run, sink): the tracker's run id, whether the link is
//! recorded, the byte cursors into the track files and the last `seq`
//! delivered, which params were sent, and whether the tracker run is closed.
//! A cursor moves only after the sink accepted what it covers. The file holds
//! no token: no type here has a field for one. It is written atomically with
//! mode 0600 under a 0700 directory.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The file's schema name.
pub const SCHEMA: &str = "blut-track.state/v1";
/// The state file's name.
pub const STATE_FILE: &str = "track-state.json";
/// The poll lock's file name.
pub const LOCK_FILE: &str = "track.lock";

/// The whole file.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct State {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// Runs that started before this (Unix seconds) are not mirrored unless
    /// asked for (`sync --run`, `sync --all`): set when the file is created.
    pub since_unix: i64,
    /// When the last poll ended.
    #[serde(default)]
    pub last_poll_unix: i64,
    /// The entries, keyed `<root run uid> <sink>`.
    #[serde(default)]
    pub entries: BTreeMap<String, Entry>,
}

/// One root run in one sink.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// The root run.
    pub root_run_uid: String,
    /// The sink.
    pub sink: String,
    /// The tracker's run id, once opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_id: Option<String>,
    /// The tracker's experiment (or project) id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_id: Option<String>,
    /// The run's page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Whether `blut exp link` recorded the link.
    #[serde(default)]
    pub linked: bool,
    /// Bytes of `metrics.jsonl` delivered.
    #[serde(default)]
    pub metrics_offset: u64,
    /// Bytes of `params.jsonl` delivered.
    #[serde(default)]
    pub params_offset: u64,
    /// The highest metric `seq` delivered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seq: Option<u64>,
    /// The latest step seen, for a point that has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_step: Option<i64>,
    /// Param keys sent; a param is sent once.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub params_sent: BTreeSet<String>,
    /// The attempt (`run_uid`) whose tag was sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt_tagged: Option<String>,
    /// The attempt whose end closed the tracker run, once closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closed_for: Option<String>,
    /// Whether the sink was off the box when this entry was written: an
    /// entry written on the other side of the boundary is started again,
    /// so nothing a local sink was sent reaches it off-box (R1.5). `None`
    /// on an entry an older sidecar wrote, which is started again too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_box: Option<bool>,
    /// Why the sink never gets this run (custody), when it does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
    /// The last error, cleared by a clean poll of the entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    /// Points delivered.
    #[serde(default)]
    pub points_sent: u64,
    /// Values skipped: non-finite, or at or below the tracker's latest step.
    #[serde(default)]
    pub values_skipped: u64,
}

/// The key of (root, sink).
pub fn key(root: &str, sink: &str) -> String {
    format!("{root} {sink}")
}

impl State {
    /// A new state that mirrors runs started from `now`.
    pub fn new(now: i64) -> Self {
        Self {
            schema: SCHEMA.into(),
            since_unix: now,
            last_poll_unix: 0,
            entries: BTreeMap::new(),
        }
    }

    /// Read `dir`'s state, or `None` when there is none.
    pub fn load(dir: &Path) -> Result<Option<Self>, String> {
        let path = dir.join(STATE_FILE);
        match std::fs::read(&path) {
            Ok(bytes) => {
                let state: Self = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                if state.schema != SCHEMA {
                    return Err(format!(
                        "{}: schema {:?}, expected {SCHEMA:?}",
                        path.display(),
                        state.schema
                    ));
                }
                Ok(Some(state))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("read {}: {e}", path.display())),
        }
    }

    /// Write it to `dir` atomically, mode 0600.
    pub fn save(&self, dir: &Path) -> Result<(), String> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        write_private(&dir.join(STATE_FILE), &bytes)
            .map_err(|e| format!("write {}: {e}", dir.join(STATE_FILE).display()))
    }

    /// The entry of (root, sink), created when absent.
    pub fn entry(&mut self, root: &str, sink: &str) -> &mut Entry {
        self.entries
            .entry(key(root, sink))
            .or_insert_with(|| Entry {
                root_run_uid: root.into(),
                sink: sink.into(),
                ..Entry::default()
            })
    }
}

/// Write `bytes` to `path` atomically, mode 0600, creating the directory with
/// mode 0700.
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

/// Create `dir` and its parents, the last with mode 0700.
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

/// `$XDG_STATE_HOME/blut-track`, else `~/.local/state/blut-track`.
pub fn state_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    if let Some(x) = env("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(x).join("blut-track"));
    }
    match env("HOME").filter(|v| !v.is_empty()) {
        Some(h) => Ok(PathBuf::from(h)
            .join(".local")
            .join("state")
            .join("blut-track")),
        None => Err("neither XDG_STATE_HOME nor HOME is set".into()),
    }
}

/// An exclusive lock on the state directory: one poller at a time.
pub struct PollLock {
    _file: File,
}

impl PollLock {
    /// Take the lock, or `Ok(None)` when another poller holds it.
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

impl PollLock {
    /// Take the lock, waiting up to `wait` for another holder (a `sync`
    /// while `run` polls; a process forked by another thread that has not
    /// yet closed its copy of the lock file). `Ok(None)` if it stays held.
    pub fn acquire_within(dir: &Path, wait: std::time::Duration) -> std::io::Result<Option<Self>> {
        let deadline = std::time::Instant::now() + wait;
        loop {
            if let Some(lock) = Self::acquire(dir)? {
                return Ok(Some(lock));
            }
            if std::time::Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }
}

/// Now, in Unix seconds.
pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Now, in Unix milliseconds.
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_round_trips_privately() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("s");
        let mut state = State::new(7);
        state.entry("J", "lab").external_id = Some("abc".into());
        state.save(&sub).unwrap();
        let back = State::load(&sub).unwrap().unwrap();
        assert_eq!(back, state);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&sub.join(STATE_FILE)), 0o600);
            assert_eq!(mode(&sub), 0o700);
        }
        assert!(State::load(&dir.path().join("none")).unwrap().is_none());
    }

    #[test]
    fn the_poll_lock_is_exclusive() {
        let dir = tempfile::tempdir().unwrap();
        let held = PollLock::acquire(dir.path()).unwrap();
        assert!(held.is_some());
        assert!(PollLock::acquire(dir.path()).unwrap().is_none());
        drop(held);
        assert!(PollLock::acquire(dir.path()).unwrap().is_some());
    }
}
