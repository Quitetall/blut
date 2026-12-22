// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The systemd user units a job's stages were placed in: recorded, listed and stopped.

use super::*;

/// File listing, one per line, the systemd user units a job's stages were
/// placed in ([`record_systemd_unit`]).
pub(super) const SYSTEMD_UNITS_FILE: &str = "systemd_units";

/// A `systemctl` command: the program is `$BLUT_SYSTEMCTL` when set and
/// non-empty (a test shim), else `systemctl` from `PATH`.
pub(crate) fn systemctl_command() -> std::process::Command {
    let program = std::env::var_os("BLUT_SYSTEMCTL")
        .filter(|program| !program.is_empty())
        .unwrap_or_else(|| "systemctl".into());
    std::process::Command::new(program)
}

/// The `Description=` of a systemd unit recorded for the job in `job_dir`:
/// `blut job <job id>`. A recorded unit is only treated as the job's while
/// its description says so: a unit name is `<unit>-<pid>-<seq>`, and once the
/// recorded unit is gone, a later BLUT process given the same pid can start
/// a unit of the same name for another job.
pub(crate) fn systemd_unit_description(job_dir: &Path) -> String {
    let job = job_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("blut job {job}")
}

/// Record `unit` (a systemd user unit name, with or without `.service`) in
/// the job directory, once.
pub fn record_systemd_unit(job_dir: &Path, unit: &str) -> Result<()> {
    let unit = unit.strip_suffix(".service").unwrap_or(unit);
    if !valid_unit_name(unit) {
        return Err(TrainError::other(format!(
            "not a unit name BLUT gives a stage: {unit:?}"
        )));
    }
    let path = job_dir.join(SYSTEMD_UNITS_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == unit) {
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
    writeln!(f, "{unit}").map_err(|source| TrainError::Io { path, source })
}

/// File listing `<node idx> <unit>`, one per line: which plan node each
/// recorded systemd unit belongs to ([`record_systemd_unit_for_node`]).
const SYSTEMD_UNITS_BY_NODE_FILE: &str = "systemd_units_by_node";

/// Record that `unit` (with or without `.service`) runs plan node `node_idx`
/// of the job in `job_dir`, once. Recorded next to [`record_systemd_unit`].
pub fn record_systemd_unit_for_node(job_dir: &Path, node_idx: u32, unit: &str) -> Result<()> {
    let unit = unit.strip_suffix(".service").unwrap_or(unit);
    if !valid_unit_name(unit) {
        return Err(TrainError::other(format!(
            "not a unit name BLUT gives a stage: {unit:?}"
        )));
    }
    let line = format!("{node_idx} {unit}");
    let path = job_dir.join(SYSTEMD_UNITS_BY_NODE_FILE);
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

/// The systemd units recorded for node `node_idx` of `job_id`, without the
/// `.service` suffix.
pub fn systemd_units_for_node(job_id: &str, node_idx: u32) -> Result<Vec<String>> {
    let path = paths::jobs_dir()?
        .join(job_id)
        .join(SYSTEMD_UNITS_BY_NODE_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .filter_map(|l| l.trim().split_once(' '))
            .filter(|(idx, unit)| idx.parse::<u32>() == Ok(node_idx) && valid_unit_name(unit))
            .map(|(_, unit)| unit.to_string())
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// A unit name as `LocalSystemd::spawn_contained` makes them: `[A-Za-z0-9_-]`
/// only. Anything else in the record is skipped, never passed to `systemctl`.
pub(super) fn valid_unit_name(unit: &str) -> bool {
    !unit.is_empty()
        && unit
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// The systemd units recorded for `job_id`, without the `.service` suffix.
pub fn systemd_unit_names(job_id: &str) -> Result<Vec<String>> {
    let path = paths::jobs_dir()?.join(job_id).join(SYSTEMD_UNITS_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .map(str::trim)
            .filter(|l| valid_unit_name(l))
            .map(String::from)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The units recorded for `job_id` that are still running for it, as
/// `<name>.service`.
///
/// A unit counts while it is active, starting, stopping or reloading and its
/// description is the job's, `blut job <job id>`: a unit name is
/// `<unit>-<pid>-<seq>`, so once the recorded unit is gone a later BLUT
/// process given the same pid can start one of the same name for another
/// job. A unit that has stopped is gone (`--collect`) and does not count, so
/// its record never blocks anything. Errors when `systemctl --user` cannot be
/// asked (no user bus): then no user unit can be running here either, which
/// is why the resume check does not block on that error.
pub fn live_systemd_units(job_id: &str) -> Result<Vec<String>> {
    live_units_among(job_id, systemd_unit_names(job_id)?)
}

/// [`live_systemd_units`] restricted to the units recorded for plan node
/// `node_idx` ([`record_systemd_unit_for_node`]).
pub fn live_systemd_units_for_node(job_id: &str, node_idx: u32) -> Result<Vec<String>> {
    live_units_among(job_id, systemd_units_for_node(job_id, node_idx)?)
}

/// Which of `names` (unit names without `.service`) still run for `job_id`,
/// as `<name>.service`. See [`live_systemd_units`].
fn live_units_among(job_id: &str, names: Vec<String>) -> Result<Vec<String>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let description = systemd_unit_description(&paths::jobs_dir()?.join(job_id));
    let services: Vec<String> = names.iter().map(|n| format!("{n}.service")).collect();
    let out = systemctl_command()
        .args([
            "--user",
            "show",
            "--property=Id,ActiveState,Description",
            "--",
        ])
        .args(&services)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| TrainError::other(format!("systemctl invocation failed: {e}")))?;
    if !out.status.success() {
        return Err(TrainError::other(format!(
            "systemctl --user show failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let shown = parse_systemctl_show(&String::from_utf8_lossy(&out.stdout));
    Ok(services
        .into_iter()
        .filter(|s| shown.iter().any(|u| u.id == *s && u.runs_for(&description)))
        .collect())
}

/// One unit of `systemctl show --property=Id,ActiveState,Description`.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ShownUnit {
    pub(super) id: String,
    pub(super) active_state: String,
    pub(super) description: String,
}

impl ShownUnit {
    /// Whether the unit has processes that may be running and is the one
    /// whose description is `description`.
    pub(super) fn runs_for(&self, description: &str) -> bool {
        self.description == description
            && matches!(
                self.active_state.as_str(),
                "active" | "activating" | "deactivating" | "reloading" | "refreshing"
            )
    }
}

/// `systemctl show` prints one `Key=Value` block per unit, blocks separated
/// by an empty line.
pub(super) fn parse_systemctl_show(stdout: &str) -> Vec<ShownUnit> {
    let mut units = Vec::new();
    let mut unit = ShownUnit::default();
    for line in stdout.lines().chain(std::iter::once("")) {
        if line.trim().is_empty() {
            if !unit.id.is_empty() {
                units.push(std::mem::take(&mut unit));
            }
            unit = ShownUnit::default();
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "Id" => unit.id = value.to_string(),
            "ActiveState" => unit.active_state = value.to_string(),
            "Description" => unit.description = value.to_string(),
            _ => {}
        }
    }
    units
}

/// Why `plan resume` must not start yet: a systemd unit a stage of `job_id`
/// was placed in still runs. `None` when there is none.
pub fn systemd_resume_blocker(job_id: &str) -> Result<Option<String>> {
    let live = live_systemd_units(job_id)?;
    if live.is_empty() {
        return Ok(None);
    }
    Ok(Some(format!(
        "job {job_id} still has systemd unit(s) running that its stages started: {}. \
         Stop them with `blut cancel {job_id}`, or wait for them to finish, then resume",
        live.join(", ")
    )))
}

/// How long [`cancel_systemd_units`] waits for `systemctl --user stop`. A
/// unit BLUT starts is SIGKILLed 10 s into its stop; this leaves room for
/// that and for a unit started without that stop timeout.
const SYSTEMD_STOP_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// `systemctl --user stop` every unit recorded for `job_id` that still runs
/// for it ([`live_systemd_units`]), and wait for them to stop: SIGTERM to
/// every process in the unit, SIGKILL after the unit's stop timeout. Returns
/// the units stopped, as `<name>.service`; errors naming any still running.
///
/// The units are thawed first (`systemctl --user thaw`, #142): a process of
/// a paused, frozen unit cannot handle its SIGTERM until it is thawed.
pub fn cancel_systemd_units(job_id: &str) -> Result<Vec<String>> {
    let live = live_systemd_units(job_id)?;
    if live.is_empty() {
        return Ok(live);
    }
    crate::containment::freezer::thaw_all(&live);
    let mut stop = systemctl_command()
        .args(["--user", "stop", "--"])
        .args(&live)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| TrainError::other(format!("systemctl invocation failed: {e}")))?;
    // The exit status is not the answer: a unit that stopped by itself
    // between the check and the stop makes `systemctl stop` fail with "not
    // loaded". What still runs afterwards is.
    let deadline = std::time::Instant::now() + SYSTEMD_STOP_WAIT;
    loop {
        match stop.try_wait() {
            Ok(Some(_)) | Err(_) => break,
            Ok(None) if std::time::Instant::now() >= deadline => {
                // The stop job stays queued in the user manager.
                let _ = stop.kill();
                let _ = stop.wait();
                break;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    }
    let still = live_systemd_units(job_id)?;
    if !still.is_empty() {
        return Err(TrainError::other(format!(
            "systemd unit(s) {} still running {SYSTEMD_STOP_WAIT:?} after `systemctl --user stop`",
            still.join(", ")
        )));
    }
    Ok(live)
}

/// Stop the job's recorded systemd units and say what happened. The
/// transient service a stage runs in keeps running when the BLUT process that
/// started it is killed, so stopping a BLUT job has to stop it too.
pub(super) fn stop_systemd_units(job_id: &str) {
    if systemd_unit_names(job_id)
        .map(|n| n.is_empty())
        .unwrap_or(true)
    {
        return;
    }
    match cancel_systemd_units(job_id) {
        Ok(units) if units.is_empty() => {}
        Ok(units) => eprintln!("stopped systemd unit(s) {} of {job_id}", units.join(", ")),
        Err(e) => eprintln!("warning: could not stop the systemd units of {job_id}: {e}"),
    }
}
