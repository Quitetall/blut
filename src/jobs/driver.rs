// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The record of the blut process that drives a job in-process.

use super::*;

/// File naming the blut process that executes a job in-process.
pub(super) const DRIVER_FILE: &str = "driver";

/// Record THIS process as the driver of `job_id` until the returned guard
/// drops. The record is what lets a separate process tell a live job from a
/// dead one when no trainer child exists (`blut jobs`), stop it (`blut
/// cancel`), and refuse to resume it underneath itself (`blut plan resume`).
/// It survives only an abnormal exit (SIGKILL, OOM kill, power loss), which
/// is exactly the case it is there to detect. Recording is best-effort: a
/// failure is logged and the job runs as before.
///
/// The record reads `<pid>[ <start_time>] boot=<boot id>`. The boot id
/// ([`crate::host_identity::boot_id`]; left out on a host without one) is
/// how `blut queue recover` tells a job whose driver was lost to a reboot
/// from one that runs, or died, in this boot (#142).
pub fn record_driver(job_id: &str) -> DriverRecord {
    let me = crate::python_kill::capture_identity(std::process::id());
    let body = driver_record_body(&me, crate::host_identity::boot_id().as_deref());
    let written = paths::job_dir(job_id)
        .and_then(|dir| {
            let path = dir.join(DRIVER_FILE);
            std::fs::write(&path, body).map_err(|e| TrainError::Io { path, source: e })
        })
        .map_err(|e| tracing::warn!("record driver for {job_id}: {e}"))
        .is_ok();
    DriverRecord {
        job_id: job_id.to_string(),
        written,
    }
}

/// The body of a driver record for `me` in boot `boot`. A boot id with
/// whitespace in it would split into two tokens, so it is left out.
pub(crate) fn driver_record_body(
    me: &crate::python_kill::ChildIdentity,
    boot: Option<&str>,
) -> String {
    let mut body = match me.start_time {
        Some(start) => format!("{} {start}", me.pid),
        None => me.pid.to_string(),
    };
    if let Some(boot) = boot.filter(|b| !b.is_empty() && !b.chars().any(char::is_whitespace)) {
        body.push_str(" boot=");
        body.push_str(boot);
    }
    body
}

/// Guard returned by [`record_driver`]; removes the record on drop.
#[must_use = "the driver record is removed when this guard drops"]
pub struct DriverRecord {
    job_id: String,
    written: bool,
}

impl Drop for DriverRecord {
    fn drop(&mut self) {
        // Keep the record when the job is still marked `running`: the run
        // ended without recording a final state (the state write failed, e.g.
        // on a full disk), and the record is then the only thing that lets
        // `blut jobs` see that this process is gone.
        if self.written && read_state(&self.job_id).ok() != Some(JobState::Running) {
            let _ = clear_driver(&self.job_id);
        }
    }
}

/// A job's driver record ([`record_driver`]): the process and the boot it
/// ran in.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfo {
    /// The driver process: `pid` and, where the platform exposes it, the
    /// process start time that guards against pid reuse.
    pub identity: crate::python_kill::ChildIdentity,
    /// The boot the driver ran in; `None` for a record written before boot
    /// ids were recorded, or on a host without one.
    pub boot_id: Option<String>,
}

impl DriverInfo {
    /// A record of `identity` in boot `boot_id`.
    pub fn new(identity: crate::python_kill::ChildIdentity, boot_id: Option<String>) -> Self {
        Self { identity, boot_id }
    }
}

/// Parse a driver record body. The first token is the pid, the first later
/// bare number the start time and a `boot=` token the boot id, so `pid`,
/// `pid start`, `pid boot=x` and `pid start boot=x` all read; other tokens
/// are skipped. `None` when the first token is not a pid.
pub(crate) fn parse_driver_record(body: &str) -> Option<DriverInfo> {
    let mut parts = body.split_whitespace();
    let pid = parts.next()?.parse::<u32>().ok()?;
    let mut start_time = None;
    let mut boot_id = None;
    for part in parts {
        if let Some(boot) = part.strip_prefix("boot=") {
            if boot_id.is_none() && !boot.is_empty() {
                boot_id = Some(boot.to_string());
            }
        } else if start_time.is_none()
            && let Ok(start) = part.parse::<u64>()
        {
            start_time = Some(start);
        }
    }
    Some(DriverInfo {
        identity: crate::python_kill::ChildIdentity {
            pid,
            pgid: pid,
            start_time,
        },
        boot_id,
    })
}

/// The recorded driver of `job_id`, if any (`pid` and, where the platform
/// exposes it, the process start time that guards against pid reuse).
pub fn read_driver(job_id: &str) -> Result<Option<crate::python_kill::ChildIdentity>> {
    Ok(read_driver_info(job_id)?.map(|info| info.identity))
}

/// The recorded driver of `job_id` with the boot it ran in, if any.
pub fn read_driver_info(job_id: &str) -> Result<Option<DriverInfo>> {
    read_driver_info_at(&paths::job_dir(job_id)?)
}

/// [`read_driver_info`] of the job directory `job_dir`, by path: the
/// directory is not created.
pub fn read_driver_info_at(job_dir: &Path) -> Result<Option<DriverInfo>> {
    let path = job_dir.join(DRIVER_FILE);
    let body = match std::fs::read_to_string(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(TrainError::Io { path, source: e }),
    };
    Ok(parse_driver_record(&body))
}

pub(super) fn clear_driver(job_id: &str) -> Result<()> {
    let path = paths::job_dir(job_id)?.join(DRIVER_FILE);
    let _ = std::fs::remove_file(path);
    Ok(())
}

/// The pid of the process still executing `job_id`, or `None` when no
/// driver is recorded or the recorded one is gone (or its pid was reused).
pub fn live_driver(job_id: &str) -> Option<u32> {
    read_driver(job_id)
        .ok()
        .flatten()
        .filter(crate::python_kill::identity_alive)
        .map(|d| d.pid)
}

/// True only when the recorded driver is definitively not running. Off Unix
/// liveness cannot be probed, so this never claims a driver is gone there.
#[cfg(unix)]
pub(super) fn driver_gone(d: &crate::python_kill::ChildIdentity) -> bool {
    !crate::python_kill::identity_alive(d)
}

#[cfg(not(unix))]
pub(super) fn driver_gone(_d: &crate::python_kill::ChildIdentity) -> bool {
    false
}

/// Other `running` jobs whose recorded driver is the same live process.
pub(super) fn jobs_sharing_driver(
    job_id: &str,
    driver: &crate::python_kill::ChildIdentity,
) -> Vec<String> {
    let Ok(dir) = paths::jobs_dir() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let Ok(id) = entry.file_name().into_string() else {
            continue;
        };
        if id == job_id || !entry.path().join(DRIVER_FILE).is_file() {
            continue;
        }
        if read_state(&id).ok() == Some(JobState::Running)
            && read_driver(&id).ok().flatten().is_some_and(|other| {
                other.pid == driver.pid && other.start_time == driver.start_time
            })
        {
            out.push(id);
        }
    }
    out.sort();
    out
}
