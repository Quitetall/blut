// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The cgroup leaves a job's stages ran in: recorded, listed and stopped.

use super::*;

/// File listing the cgroup-v2 leaves a job's stages were placed in
/// ([`record_cgroup_leaf`]), one `<inode> <path>` per line.
pub(super) const CGROUP_LEAVES_FILE: &str = "cgroup_leaves";

/// How long [`cancel_cgroup_leaves`] waits after SIGTERM before it kills the
/// leaf (`cgroup.kill`): the grace a systemd unit gets (`TimeoutStopSec=10s`).
const CGROUP_STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(10);
/// How long it then waits for the killed leaf to empty.
const CGROUP_KILL_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// Record a cgroup-v2 `leaf` a stage of the job in `job_dir` is placed in,
/// before the stage's process starts, once. Under the `cgroup2` backend (no
/// systemd user bus) a stage's process runs in its own session inside the
/// leaf, so it keeps running when the BLUT process that started it is
/// SIGKILLed; the record is how `blut cancel` and `plan resume` find it.
///
/// The leaf's inode is recorded with it: a cgroup's inode is its cgroup id,
/// never reused while the system runs, so a later leaf of the same name (unit
/// names are `<unit>-<pid>-<seq>`, and pids are reused) is never taken for
/// this job's.
pub fn record_cgroup_leaf(job_dir: &Path, leaf: &Path) -> Result<()> {
    let leaf_str = leaf.to_str().filter(|s| !s.contains('\n'));
    let (Some(leaf_str), true) = (leaf_str, valid_leaf_path(leaf)) else {
        return Err(TrainError::other(format!(
            "not a cgroup leaf BLUT gives a stage: {}",
            leaf.display()
        )));
    };
    let inode = leaf_inode(leaf).ok_or_else(|| {
        TrainError::other(format!("stat cgroup leaf {}: not found", leaf.display()))
    })?;
    let line = format!("{inode} {leaf_str}");
    let path = job_dir.join(CGROUP_LEAVES_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == line) {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| TrainError::Io {
            path: path.clone(),
            source,
        })?;
    use std::io::Write;
    writeln!(f, "{line}").map_err(|source| TrainError::Io { path, source })
}

/// A leaf path as the `cgroup2` backend makes them: absolute, no `..`, and
/// named like a unit (`[A-Za-z0-9_-]`). Anything else in the record is
/// skipped, never written to or signalled.
fn valid_leaf_path(leaf: &Path) -> bool {
    leaf.is_absolute()
        && !leaf
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        && leaf
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(valid_unit_name)
}

#[cfg(unix)]
pub(super) fn leaf_inode(leaf: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata(leaf)
        .ok()
        .filter(|m| m.is_dir())
        .map(|m| m.ino())
}

#[cfg(not(unix))]
pub(super) fn leaf_inode(_leaf: &Path) -> Option<u64> {
    None
}

/// The cgroup leaves recorded in `job_dir` with their inodes.
fn recorded_cgroup_leaves(job_dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let path = job_dir.join(CGROUP_LEAVES_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .filter_map(|l| {
                let (inode, leaf) = l.split_once(' ')?;
                let leaf = PathBuf::from(leaf);
                Some((inode.parse().ok()?, leaf)).filter(|(_, leaf)| valid_leaf_path(leaf))
            })
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The cgroup leaves recorded for `job_id` ([`record_cgroup_leaf`]).
pub fn cgroup_leaf_paths(job_id: &str) -> Result<Vec<PathBuf>> {
    Ok(recorded_cgroup_leaves(&paths::jobs_dir()?.join(job_id))?
        .into_iter()
        .map(|(_, leaf)| leaf)
        .collect())
}

/// The live processes of a leaf: the pids in its `cgroup.procs` that still
/// exist. A cgroup lists only its members, so this is its whole list there.
fn leaf_pids(leaf: &Path) -> Vec<u32> {
    let procs = std::fs::read_to_string(leaf.join("cgroup.procs")).unwrap_or_default();
    procs
        .lines()
        .filter_map(|l| l.trim().parse::<u32>().ok())
        .filter(|&pid| pid_exists(pid))
        .collect()
}

#[cfg(unix)]
fn pid_exists(pid: u32) -> bool {
    !matches!(
        crate::python_kill::pid_alive(pid),
        crate::python_kill::PidStatus::Gone
    )
}

#[cfg(not(unix))]
fn pid_exists(_pid: u32) -> bool {
    false
}

/// The leaves recorded in `job_dir` that still hold processes and are the
/// ones recorded (same inode). A leaf that is gone, empty, or was recreated
/// under the same name does not count, so an old record never blocks.
pub(crate) fn live_cgroup_leaves_at(job_dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(recorded_cgroup_leaves(job_dir)?
        .into_iter()
        .filter(|(inode, leaf)| leaf_inode(leaf) == Some(*inode) && !leaf_pids(leaf).is_empty())
        .map(|(_, leaf)| leaf)
        .collect())
}

/// The cgroup leaves recorded for `job_id` that still hold processes.
pub fn live_cgroup_leaves(job_id: &str) -> Result<Vec<PathBuf>> {
    live_cgroup_leaves_at(&paths::jobs_dir()?.join(job_id))
}

/// Why `plan resume` must not start yet: a cgroup leaf a stage of `job_id`
/// was placed in still holds processes. `None` when there is none.
pub fn cgroup_resume_blocker(job_id: &str) -> Result<Option<String>> {
    cgroup_resume_blocker_at(job_id, &paths::jobs_dir()?.join(job_id))
}

pub(crate) fn cgroup_resume_blocker_at(job_id: &str, job_dir: &Path) -> Result<Option<String>> {
    let live = live_cgroup_leaves_at(job_dir)?;
    if live.is_empty() {
        return Ok(None);
    }
    let names: Vec<String> = live.iter().map(|l| l.display().to_string()).collect();
    Ok(Some(format!(
        "job {job_id} still has processes running in cgroup leaf(s) its stages were placed \
         in: {}. Stop them with `blut cancel {job_id}`, or wait for them to finish, then resume",
        names.join(", ")
    )))
}

/// Stop every process in the leaves recorded for `job_id` that still hold
/// any: SIGTERM to each, then, after a 10 s grace, `cgroup.kill` (SIGKILL to
/// the whole leaf at once; each pid when the kernel predates it),
/// as `systemctl stop` does for a unit. Emptied leaves are removed. Returns
/// the leaves stopped; errors naming any still populated.
pub fn cancel_cgroup_leaves(job_id: &str) -> Result<Vec<PathBuf>> {
    cancel_cgroup_leaves_at(&paths::jobs_dir()?.join(job_id), CGROUP_STOP_GRACE)
}

pub(crate) fn cancel_cgroup_leaves_at(
    job_dir: &Path,
    grace: std::time::Duration,
) -> Result<Vec<PathBuf>> {
    let live = live_cgroup_leaves_at(job_dir)?;
    if live.is_empty() {
        return Ok(live);
    }
    let all_empty = |deadline: std::time::Instant| {
        wait_until(deadline, || live.iter().all(|l| leaf_pids(l).is_empty()))
    };
    for leaf in &live {
        signal_pids(&leaf_pids(leaf), false);
    }
    if !all_empty(std::time::Instant::now() + grace) {
        for leaf in &live {
            if std::fs::write(leaf.join("cgroup.kill"), b"1").is_err() {
                signal_pids(&leaf_pids(leaf), true);
            }
        }
        all_empty(std::time::Instant::now() + CGROUP_KILL_WAIT);
    }
    let still: Vec<String> = live
        .iter()
        .filter(|l| !leaf_pids(l).is_empty())
        .map(|l| l.display().to_string())
        .collect();
    for leaf in &live {
        // rmdir succeeds only on an empty cgroup; a leftover is harmless.
        let _ = std::fs::remove_dir(leaf);
    }
    if !still.is_empty() {
        return Err(TrainError::other(format!(
            "cgroup leaf(s) {} still hold processes after SIGTERM and cgroup.kill",
            still.join(", ")
        )));
    }
    Ok(live)
}

fn wait_until(deadline: std::time::Instant, mut done: impl FnMut() -> bool) -> bool {
    loop {
        if done() {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[cfg(unix)]
pub(super) fn signal_pids(pids: &[u32], kill: bool) {
    use nix::sys::signal::{Signal, kill as send};
    use nix::unistd::Pid;
    let signal = if kill {
        Signal::SIGKILL
    } else {
        Signal::SIGTERM
    };
    for &pid in pids {
        let _ = send(Pid::from_raw(pid as i32), signal);
    }
}

#[cfg(not(unix))]
pub(super) fn signal_pids(_pids: &[u32], _kill: bool) {}

/// Stop the processes left in the job's recorded cgroup leaves and say what
/// happened. A stage placed in a leaf by the `cgroup2` backend keeps running
/// when the BLUT process that started it is killed.
pub(super) fn stop_cgroup_leaves(job_id: &str) {
    if cgroup_leaf_paths(job_id)
        .map(|n| n.is_empty())
        .unwrap_or(true)
    {
        return;
    }
    match cancel_cgroup_leaves(job_id) {
        Ok(leaves) if leaves.is_empty() => {}
        Ok(leaves) => {
            let names: Vec<String> = leaves.iter().map(|l| l.display().to_string()).collect();
            eprintln!("stopped cgroup leaf(s) {} of {job_id}", names.join(", "));
        }
        Err(e) => eprintln!("warning: could not stop the cgroup leaves of {job_id}: {e}"),
    }
}
