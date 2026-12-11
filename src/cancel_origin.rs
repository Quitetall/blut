// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Who cancelled a job (0.4 scheduling track, docs/HOST_SCHEDULING.md):
//! `<job_dir>/cancel_origin.json`, one [`CancelOrigin`] written before the
//! job is cancelled.
//!
//! The writers are `blut cancel` and the TUI's cancel ([`cancel_by_user`]),
//! supersede (`broker::supersede`) and the nested cascade
//! (`jobs::cancel_job` of a parent). Signals never write one: a driver ended
//! by SIGTERM, a logout, a shutdown, a crash or an OOM kill finishes
//! cancelled (or failed) with no record, which tells a reader such as
//! blut-gha that no person cancelled it. The first record wins; a later one
//! never replaces it.

use std::io::Write;
use std::path::{Path, PathBuf};

pub use blut_types::sched::{CANCEL_ORIGIN_FILE, CancelOrigin};

use crate::error::{Result, TrainError};

fn io_error(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// The directory of `job_id`, which must exist (nothing is created).
fn existing_job_dir(job_id: &str) -> Result<PathBuf> {
    if job_id.is_empty() || job_id == "." || job_id == ".." || job_id.contains(['/', '\\', '\0']) {
        return Err(TrainError::other(format!("not a job id: {job_id:?}")));
    }
    let dir = crate::paths::jobs_dir()?.join(job_id);
    if !dir.is_dir() {
        return Err(TrainError::other(format!(
            "no job {job_id}. Run `blut jobs` to list."
        )));
    }
    Ok(dir)
}

/// Record that `origin` cancels `job_id`, atomically. The first writer wins:
/// `Ok(false)` when a record is there already, which stays as it is.
pub fn record(job_id: &str, origin: &CancelOrigin) -> Result<bool> {
    let dir = existing_job_dir(job_id)?;
    let path = dir.join(CANCEL_ORIGIN_FILE);
    if path.exists() {
        return Ok(false);
    }
    let body = serde_json::to_vec_pretty(origin)
        .map_err(|e| TrainError::other(format!("encode {CANCEL_ORIGIN_FILE}: {e}")))?;
    let tmp = dir.join(format!(".{CANCEL_ORIGIN_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, body).map_err(|e| io_error(&tmp, e))?;
    // A hard link of the finished file appears whole or not at all, and
    // fails when a record exists: the first writer wins.
    let linked = std::fs::hard_link(&tmp, &path);
    let result = match linked {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        // A filesystem without hard links: create-new, then write.
        Err(_) => match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                let body = std::fs::read(&tmp).map_err(|e| io_error(&tmp, e))?;
                file.write_all(&body).map_err(|e| io_error(&path, e))?;
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
            Err(e) => Err(io_error(&path, e)),
        },
    };
    let _ = std::fs::remove_file(&tmp);
    result
}

/// The recorded origin of `job_id`'s cancel, if one was recorded and reads.
pub fn read(job_id: &str) -> Option<CancelOrigin> {
    let path = crate::paths::jobs_dir()
        .ok()?
        .join(job_id)
        .join(CANCEL_ORIGIN_FILE);
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// `user@host` of this process.
fn who() -> String {
    let user = ["USER", "USERNAME", "LOGNAME"]
        .iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.trim().is_empty()))
        .unwrap_or_else(|| "unknown".into());
    format!("{}@{}", user.trim(), crate::host_identity::hostname())
}

/// Whether `job_id` has finished and no driver of it is alive: a cancel
/// then only cleans up, and records nothing.
fn finished(job_id: &str) -> bool {
    matches!(
        crate::jobs::read_state(job_id),
        Ok(crate::jobs::JobState::Done
            | crate::jobs::JobState::Failed
            | crate::jobs::JobState::Cancelled)
    ) && crate::jobs::live_driver(job_id).is_none()
}

/// Cancel `job_id` for the user running this process: record
/// `CancelOrigin::User { by: user@host }`, then [`crate::jobs::cancel_job`].
/// A job that already finished gets its leftovers stopped and no record.
pub async fn cancel_by_user(job_id: &str, grace: std::time::Duration) -> Result<()> {
    if !finished(job_id)
        && let Err(e) = record(job_id, &CancelOrigin::user(who()))
    {
        tracing::warn!("record who cancelled {job_id}: {e}");
    }
    crate::jobs::cancel_job(job_id, grace).await
}
