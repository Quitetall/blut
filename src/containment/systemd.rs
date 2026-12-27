// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! systemd `--user` + cgroup-v2 containment — the original BLUT path, moved
//! here from the lamquant runner so all backends share one implementation.
//! Runs the kernel inside a transient, memory-capped `systemd-run --user
//! --pipe --wait` unit. Best on a developer systemd Linux box.
//!
//! The availability probe (`systemctl --user show-environment`) is the BUS
//! probe — it is the fix for the old binary-only `which systemd-run` check
//! that reported "available" on cloud boxes with no user bus and then failed.
//!
//! A stopped unit's processes get SIGTERM and, 10 s later, SIGKILL
//! (`TimeoutStopSec=10s`). The unit survives a SIGKILL of the process that
//! started it; `LocalSystemd::spawn_contained` records it with the BLUT job so
//! `blut cancel` can still stop it (`jobs::cancel_systemd_units`).
//!
//! A plan node's slice and CPU and IO caps (`containment::node_caps`, #138)
//! go on the same transient `.service` unit: `--slice=`, `-p CPUQuota=`,
//! `-p CPUWeight=` and `-p IOWeight=`. So do its class's settings (0.4,
//! docs/HOST_SCHEDULING.md section S1a): `-p CPUWeight=idle` (`CPUWeight=1`
//! before systemd 252, with a warning), `-p OOMScoreAdjust=` and
//! `-p OOMPolicy=`. systemd enforces them; BLUT writes no cgroup files.
//! `systemd_run_argv` builds the whole command line.
//!
//! BLUT owns these transient units, so setting their properties needs no
//! one's consent. CPU weights and `cpu.idle` are work-conserving: an idle
//! unit gets every CPU nothing else wants.
//!
//! **OOM backstop** (docs/PARTICIPATION.md P14). Every unit asks for
//! `OOMScoreAdjust=500` (raised to the user manager's own, which an
//! unprivileged manager cannot go below) and `OOMPolicy=kill` unless its
//! class sets either: when the host runs out of
//! memory the kernel kills a BLUT job before the desktop's processes, which
//! inherit the manager's 100, and kills every process of the unit at once
//! (`memory.oom.group`), so its memory comes back in one step rather than
//! one victim at a time (systemd's own default, `stop`, ends the unit only
//! afterwards).

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::memsize::{parse_memory_peak_line, parse_unit_result_oom, resolve_mem_knob};
pub(crate) use super::valid_slice_name;
use super::{Availability, CapSpec, Containment, PeakSource, TeardownHandle, WrappedRun};
use crate::config::broker::classes::OomPolicy;
use crate::error::{Result, TrainError};

#[derive(Debug, Default)]
pub struct SystemdCgroup;

/// Probe the systemd `--user` manager once per process (cached). Availability
/// does not change mid-process, so a high-throughput scheduler probes exactly
/// once. Distinguishes `Unavailable` (no `systemd-run` binary) from
/// `BusOffline` (binary present, `--user` bus unreachable — the k8s/CI case).
fn probe() -> Availability {
    static AVAIL: OnceLock<Availability> = OnceLock::new();
    *AVAIL.get_or_init(|| {
        // No binary at all → Unavailable.
        if which::which("systemd-run").is_err() {
            return Availability::Unavailable;
        }
        // Binary present; is the --user bus up? This is the load-bearing
        // probe (the old code checked only the binary).
        let bus_ok = std::process::Command::new("systemctl")
            .args(["--user", "show-environment"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if bus_ok {
            Availability::Present
        } else {
            Availability::BusOffline
        }
    })
}

/// The first systemd release whose `systemd-run --setenv=NAME` (no `=VALUE`)
/// imports the value from systemd-run's own environment.
pub(crate) const SETENV_BY_NAME_SINCE: u32 = 250;

/// The installed `systemd-run`'s version (`systemd 262 (262.1-1-arch)` →
/// 262), probed once. `None` when it cannot be run or parsed.
pub(crate) fn systemd_run_version() -> Option<u32> {
    static VERSION: OnceLock<Option<u32>> = OnceLock::new();
    *VERSION.get_or_init(|| {
        let out = std::process::Command::new("systemd-run")
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        parse_systemd_version(&String::from_utf8_lossy(&out.stdout))
    })
}

fn parse_systemd_version(text: &str) -> Option<u32> {
    let mut words = text.lines().next()?.split_whitespace();
    (words.next()? == "systemd").then_some(())?;
    words.next()?.parse().ok()
}

/// Whether `systemd-run --setenv=NAME` imports values by name here.
pub(crate) fn imports_env_by_name() -> bool {
    systemd_run_version().is_some_and(|v| v >= SETENV_BY_NAME_SINCE)
}

/// The first systemd release with `systemd-run --expand-environment=`.
pub(crate) const EXPAND_ENVIRONMENT_SINCE: u32 = 254;

/// Whether this systemd-run can pass a service's arguments unexpanded.
pub(crate) fn expansion_can_be_disabled() -> bool {
    systemd_run_version().is_some_and(|v| v >= EXPAND_ENVIRONMENT_SINCE)
}

/// The first systemd release that takes `CPUWeight=idle`.
pub(crate) const CPU_WEIGHT_IDLE_SINCE: u32 = 252;

/// Whether systemd-run `version` takes `CPUWeight=idle`. An unknown version
/// does not: `CPUWeight=1` is what every release takes.
pub(crate) fn cpu_idle_supported(version: Option<u32>) -> bool {
    version.is_some_and(|v| v >= CPU_WEIGHT_IDLE_SINCE)
}

/// An argument that survives `ExecStart=` expansion unchanged: every `$`
/// doubled, which the expansion turns back into one.
pub(crate) fn escape_dollars(arg: &str) -> String {
    arg.replace('$', "$$")
}

/// Variables systemd sets for a service itself, or that describe the
/// caller's own service: never forwarded.
const NOT_FORWARDED: &[&str] = &[
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "LISTEN_FDNAMES",
    "LISTEN_FDS",
    "LISTEN_PID",
    "MAINPID",
    "MANAGERPID",
    "MEMORY_PRESSURE_WATCH",
    "MEMORY_PRESSURE_WRITE",
    "NOTIFY_SOCKET",
    "SYSTEMD_EXEC_PID",
    "WATCHDOG_PID",
    "WATCHDOG_USEC",
];

/// This process's environment as a list a transient service can be given,
/// with `extra` added last (an `extra` name replaces the inherited value).
///
/// A `systemd-run --user` service starts from the user manager's
/// environment, not the caller's; every other backend's child inherits the
/// caller's. Passing the caller's environment explicitly, and unsetting the
/// manager's variables it does not hold ([`names_to_unset`]), makes a
/// systemd-contained stage see what a directly spawned one would. Skipped:
/// variables that are not valid UTF-8, whose name is not a portable shell
/// identifier (exported shell functions such as `BASH_FUNC_x%%`), whose
/// value holds a control character other than tab or newline (systemd refuses
/// the assignment), and the ones systemd manages ([`NOT_FORWARDED`]).
pub(crate) fn inherited_env(extra: &[(String, String)]) -> Vec<(String, String)> {
    let valid_value = |v: &str| !v.chars().any(|c| c.is_control() && c != '\t' && c != '\n');
    let mut out: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, v)| {
            valid_env_name(k)
                && valid_value(v)
                && !NOT_FORWARDED.contains(&k.as_str())
                && !extra.iter().any(|(e, _)| e == k)
        })
        .collect();
    out.sort();
    out.extend(extra.iter().cloned());
    out
}

/// The names in the user manager's environment block, which every unit it
/// starts begins with (`systemctl --user show-environment`, the manager
/// `systemd-run --user` talks to). Err says why they could not be read.
pub(crate) fn user_manager_env_names() -> std::result::Result<Vec<String>, String> {
    read_user_manager_env_names(std::process::Command::new("systemctl"))
}

/// [`user_manager_env_names`], through `systemctl`.
fn read_user_manager_env_names(
    mut systemctl: std::process::Command,
) -> std::result::Result<Vec<String>, String> {
    let out = systemctl
        .args(["--user", "show-environment"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("`systemctl --user show-environment` did not run: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "`systemctl --user show-environment` failed ({})",
            out.status
        ));
    }
    Ok(parse_env_names(&String::from_utf8_lossy(&out.stdout)))
}

/// The variable names in `systemctl show-environment` output: what comes
/// before the first `=` of a line, when that is a portable name. systemd
/// prints each variable on one line, quoting a value that holds a newline
/// as `$'…'`; a line that names no variable is skipped.
fn parse_env_names(text: &str) -> Vec<String> {
    let mut names: Vec<String> = text
        .lines()
        .filter_map(|line| line.split_once('=').map(|(name, _)| name))
        .filter(|name| valid_env_name(name))
        .map(str::to_string)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Whether `name` is a portable environment variable name: a letter or
/// `_`, then letters, digits and `_`.
fn valid_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The variables of the user manager's environment block (`manager`) that a
/// unit given the variables `given` must have unset, sorted: every one it is
/// not given, except those systemd sets for each unit itself
/// ([`NOT_FORWARDED`]). A unit starts from that block, and `--setenv` only
/// adds to it, so without this a variable the run does not have (one a
/// caller removed, or one a clean command stage does not pass) would reach
/// the unit with the manager's value. `UnsetEnvironment=` is applied last,
/// after `--setenv`, so a name given is never in it.
pub(crate) fn names_to_unset<'a>(
    manager: &[String],
    given: impl IntoIterator<Item = &'a str>,
) -> Vec<String> {
    let given: std::collections::BTreeSet<&str> = given.into_iter().collect();
    let mut unset: Vec<String> = manager
        .iter()
        .filter(|name| {
            valid_env_name(name)
                && !given.contains(name.as_str())
                && !NOT_FORWARDED.contains(&name.as_str())
        })
        .cloned()
        .collect();
    unset.sort();
    unset.dedup();
    unset
}

impl Containment for SystemdCgroup {
    fn kind(&self) -> &'static str {
        "systemd"
    }

    fn available(&self) -> Availability {
        probe()
    }

    fn wrap_command(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env: &[(String, String)],
        unit: &str,
        caps: &CapSpec,
    ) -> Result<WrappedRun> {
        self.wrap_described(program, args, cwd, env, unit, caps, None)
    }

    fn parse_peak(&self, line: &str) -> Option<u64> {
        parse_memory_peak_line(line)
    }

    fn parse_oom_kill(&self, line: &str) -> Option<bool> {
        parse_unit_result_oom(line)
    }

    fn cancel(&self, unit: &str, _teardown: &TeardownHandle) -> Option<tokio::process::Command> {
        // Stop the transient unit; the cgroup reaps the whole tree. Processes
        // that ignore SIGTERM are SIGKILLed after STOP_TIMEOUT.
        let mut c = tokio::process::Command::new("systemctl");
        c.arg("--user").arg("stop").arg(format!("{unit}.service"));
        Some(c)
    }
}

/// How long a stopped unit's processes get after SIGTERM before systemd
/// SIGKILLs them (`TimeoutStopSec=`): the 10 s that the `rlimit`/`bare` path
/// and `blut cancel` give a process group. Without it a unit inherits the user
/// manager's `DefaultTimeoutStopSec=` (90 s unless configured otherwise), so
/// a trainer that ignores SIGTERM lingered that long after a cancel. A
/// transient service has accepted `TimeoutStopSec=` long before systemd 250,
/// this backend's floor.
pub(crate) const STOP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

impl SystemdCgroup {
    /// [`Containment::wrap_command`], with the unit's `Description=` set to
    /// `description` when given (`systemd-run` otherwise describes a unit by
    /// its command line). `LocalSystemd::spawn_contained` names the BLUT job
    /// there, which is how `blut cancel` tells the job's unit from a later
    /// one that got the same name.
    ///
    /// The unit gets `PATH`, `HOME` and `env`, and nothing else of the user
    /// manager's environment block: every other variable there is unset
    /// ([`names_to_unset`]). Refused when that block cannot be read.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wrap_described(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env: &[(String, String)],
        unit: &str,
        caps: &CapSpec,
        description: Option<&str>,
    ) -> Result<WrappedRun> {
        self.wrap_in_manager(
            program,
            args,
            cwd,
            env,
            unit,
            caps,
            description,
            user_manager_env_names,
        )
    }

    /// [`SystemdCgroup::wrap_described`] for a user manager whose
    /// environment block holds the names `manager_env` gives, read once the
    /// caps have been checked.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wrap_in_manager(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env: &[(String, String)],
        unit: &str,
        caps: &CapSpec,
        description: Option<&str>,
        manager_env: impl FnOnce() -> std::result::Result<Vec<String>, String>,
    ) -> Result<WrappedRun> {
        if program.as_os_str().is_empty() {
            return Err(TrainError::other("systemd wrap: empty program"));
        }
        let program = program_for_unit(program, cwd)?;
        let program = program.as_path();
        let version = systemd_run_version();
        for note in unit_preflight(caps, version, user_manager_oom_score_adjust)? {
            tracing::warn!("{unit}: {note}");
        }
        // After the preflight: the backstop's own score is never below the
        // manager's, and an unread manager is no reason to warn on every unit.
        let caps = &with_oom_backstop(caps, user_manager_oom_score_adjust);
        // Resolve each cgroup knob: TYPED bytes (wins) → env → default. The
        // typed field is the load-bearing transport — it MUST NOT travel via
        // the child env (`--setenv`, dead for the `-p MemoryMax=` param).
        let mem_max = mem_knob(caps.mem_max, "MEMMAX", "44G");
        let mem_high = mem_knob(caps.mem_high, "MEMHIGH", "40G");
        // A SMALL swap ceiling (default 2G) so a residual overshoot OOM-kills
        // the UNIT fast instead of thrashing host swap.
        let swap_max = mem_knob(caps.swap_max, "SWAPMAX", "2G");
        // PATH + HOME are forwarded too: a clean request may not name them.
        let home_and_path: Vec<(&str, String)> = ["PATH", "HOME"]
            .into_iter()
            .filter_map(|key| Some((key, std::env::var(key).ok()?)))
            .collect();
        // The unit starts from the manager's environment block: what the run
        // does not have is unset, so a variable the caller removed (or a
        // clean request leaves out) does not come back with the manager's
        // value.
        let manager = manager_env().map_err(|why| {
            TrainError::other(format!(
                "systemd containment: the user manager's environment cannot be read ({why}), \
                 so {unit} would start with its variables, which this run does not have"
            ))
        })?;
        let unset = names_to_unset(
            &manager,
            home_and_path
                .iter()
                .map(|(k, _)| *k)
                .chain(env.iter().map(|(k, _)| k.as_str())),
        );
        let env_by_name = imports_env_by_name();
        let argv = systemd_run_argv(&SystemdRun {
            unit,
            cwd,
            description,
            mem_max: &mem_max,
            mem_high: &mem_high,
            swap_max: &swap_max,
            caps,
            home_and_path: &home_and_path,
            env,
            unset: &unset,
            env_by_name,
            verbatim: expansion_can_be_disabled(),
            cpu_idle_supported: cpu_idle_supported(version),
            program,
            args,
        });

        let mut c = tokio::process::Command::new("systemd-run");
        c.args(argv);
        // Imported by name: the invocation's values ride the client's own
        // environment, which only its owner can read (`PATH` and `HOME` are
        // the client's already).
        if env_by_name {
            for (k, v) in env {
                c.env(k, v);
            }
        }
        Ok(WrappedRun {
            command: c,
            peak_source: PeakSource::StderrLine,
            teardown: TeardownHandle::default(),
        })
    }
}

/// The program a unit with working directory `cwd` runs, as `systemd-run`
/// must be given it (#180).
///
/// `systemd-run` resolves a relative program against its own folder, not the
/// unit's `--working-directory=`, while the other backends start the program
/// after changing to `cwd`. So a relative program that contains a slash
/// (`bin/p`, `./p`) is joined to `cwd` and made absolute, with `cwd` itself
/// made absolute against this process's folder as `systemd-run` does with
/// `--working-directory=`. Symlinks are not resolved. A bare name (`python3`)
/// and an absolute path are returned unchanged; a bare name is still found
/// through `PATH`.
pub(crate) fn program_for_unit(program: &Path, cwd: &Path) -> Result<PathBuf> {
    let has_slash = program.as_os_str().as_encoded_bytes().contains(&b'/');
    if program.is_absolute() || !has_slash {
        return Ok(program.to_path_buf());
    }
    std::path::absolute(cwd.join(program)).map_err(|e| {
        TrainError::other(format!(
            "systemd wrap: resolve {} against {}: {e}",
            program.display(),
            cwd.display()
        ))
    })
}

/// [`resolve_mem_knob`], with `u64::MAX` bytes as systemd's `infinity`.
fn mem_knob(typed: Option<u64>, env_key: &str, default: &str) -> String {
    match typed {
        Some(u64::MAX) => "infinity".to_string(),
        typed => resolve_mem_knob(typed, env_key, default),
    }
}

/// What is checked before a unit is started from `caps`, on systemd-run
/// `version` with the user manager's `OOMScoreAdjust=` from `oom_floor`
/// (read only when `caps` sets one): [`check_unit_caps`], then
/// [`check_oom_floor`]. Ok holds the warnings to print: an `OOMScoreAdjust=`
/// that could not be checked, and an idle CPU weight this systemd-run cannot
/// set ([`cpu_idle_note`]).
pub(crate) fn unit_preflight(
    caps: &CapSpec,
    version: Option<u32>,
    oom_floor: impl FnOnce() -> std::result::Result<i32, String>,
) -> Result<Vec<String>> {
    check_unit_caps(caps)?;
    let mut notes = Vec::new();
    if let Some(adjust) = caps.oom_score_adjust {
        notes.extend(check_oom_floor(adjust, &oom_floor())?);
    }
    notes.extend(cpu_idle_note(caps, version));
    Ok(notes)
}

/// The warning for an idle CPU weight on a systemd-run `version` that
/// cannot set one ([`CPU_WEIGHT_IDLE_SINCE`]): the unit gets `CPUWeight=1`.
pub(crate) fn cpu_idle_note(caps: &CapSpec, version: Option<u32>) -> Option<String> {
    (caps.cpu_idle && !cpu_idle_supported(version)).then(|| {
        let version = version.map_or_else(|| "of unknown version".to_string(), |v| v.to_string());
        format!(
            "systemd-run {version} is older than {CPU_WEIGHT_IDLE_SINCE}, which takes \
             CPUWeight=idle; the unit gets CPUWeight=1, the lowest weight, which still \
             competes with the desktop"
        )
    })
}

/// The user manager's own `OOMScoreAdjust=`, from `systemctl show
/// user@<uid>.service` ([`crate::jobs::systemctl_command`], so
/// `$BLUT_SYSTEMCTL` in tests), read once per process. An unprivileged
/// manager cannot give a unit less than this: Linux keeps a process's
/// `oom_score_adj` at or above the `oom_score_adj_min` it started with.
/// Err says why it could not be read.
pub(crate) fn user_manager_oom_score_adjust() -> std::result::Result<i32, String> {
    static FLOOR: OnceLock<std::result::Result<i32, String>> = OnceLock::new();
    FLOOR
        .get_or_init(|| read_user_manager_oom_score_adjust(crate::jobs::systemctl_command()))
        .clone()
}

/// [`user_manager_oom_score_adjust`], uncached, through `systemctl`.
fn read_user_manager_oom_score_adjust(
    mut systemctl: std::process::Command,
) -> std::result::Result<i32, String> {
    let uid = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| parse_real_uid(&status))
        .ok_or("this process's uid is not in /proc/self/status")?;
    let unit = format!("user@{uid}.service");
    let out = systemctl
        .args(["show", "-p", "OOMScoreAdjust", "--", &unit])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("`systemctl show {unit}` did not run: {e}"))?;
    if !out.status.success() {
        return Err(format!("`systemctl show {unit}` failed ({})", out.status));
    }
    parse_oom_score_adjust(&String::from_utf8_lossy(&out.stdout))
        .ok_or_else(|| format!("`systemctl show {unit}` printed no OOMScoreAdjust"))
}

/// The real uid in a `/proc/<pid>/status` text (`Uid:` real, effective,
/// saved, filesystem).
fn parse_real_uid(status: &str) -> Option<u32> {
    status.lines().find_map(|line| {
        line.strip_prefix("Uid:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

/// `N` of an `OOMScoreAdjust=N` line in `systemctl show` output.
fn parse_oom_score_adjust(text: &str) -> Option<i32> {
    text.lines().find_map(|line| {
        line.trim()
            .strip_prefix("OOMScoreAdjust=")?
            .trim()
            .parse()
            .ok()
    })
}

/// Refuse an `OOMScoreAdjust=` below the user manager's own (`floor`),
/// naming both: systemd would refuse the unit or run it at the manager's
/// value, and either way the class's setting would not hold. A floor that
/// could not be read is a warning (Ok with it), not a refusal.
pub(crate) fn check_oom_floor(
    adjust: u16,
    floor: &std::result::Result<i32, String>,
) -> Result<Option<String>> {
    match floor {
        Ok(floor) if i32::from(adjust) < *floor => Err(TrainError::other(format!(
            "systemd containment: OOMScoreAdjust={adjust} is below {floor}, the user \
             manager's own OOMScoreAdjust; an unprivileged manager cannot give a unit less \
             than its own. Set the class's oom_score_adjust to {floor} or more"
        ))),
        Ok(_) => Ok(None),
        Err(why) => Ok(Some(format!(
            "OOMScoreAdjust={adjust} is not checked against the user manager's own: {why}"
        ))),
    }
}

/// Everything a `systemd-run` command line is built from, with every host
/// dependency already resolved: the memory knobs, the forwarded variables,
/// and what the installed `systemd-run` can do. [`systemd_run_argv`] reads
/// nothing else, so its output is a function of these fields alone.
pub(crate) struct SystemdRun<'a> {
    /// Unit name (`--unit=`), without the `.service` suffix.
    pub(crate) unit: &'a str,
    /// The service's working directory.
    pub(crate) cwd: &'a Path,
    /// The unit's `Description=`, when given.
    pub(crate) description: Option<&'a str>,
    /// `MemoryMax=`, as a systemd memory size.
    pub(crate) mem_max: &'a str,
    /// `MemoryHigh=`, as a systemd memory size.
    pub(crate) mem_high: &'a str,
    /// `MemorySwapMax=`, as a systemd memory size.
    pub(crate) swap_max: &'a str,
    /// The slice and the CPU and IO properties; the memory knobs above are
    /// already resolved from it. Checked with [`check_unit_caps`].
    pub(crate) caps: &'a CapSpec,
    /// `PATH` and `HOME` with their values, when set; forwarded first.
    pub(crate) home_and_path: &'a [(&'a str, String)],
    /// The invocation's variables, forwarded after them.
    pub(crate) env: &'a [(String, String)],
    /// The user manager's variables the unit must not get
    /// ([`names_to_unset`]): `UnsetEnvironment=`, when there are any.
    pub(crate) unset: &'a [String],
    /// Whether `--setenv=NAME` imports the value from the client's
    /// environment ([`imports_env_by_name`]).
    pub(crate) env_by_name: bool,
    /// Whether `--expand-environment=no` is available
    /// ([`EXPAND_ENVIRONMENT_SINCE`]).
    pub(crate) verbatim: bool,
    /// Whether `CPUWeight=idle` is available ([`CPU_WEIGHT_IDLE_SINCE`]);
    /// without it an idle unit gets `CPUWeight=1`.
    pub(crate) cpu_idle_supported: bool,
    /// The program the service runs.
    pub(crate) program: &'a Path,
    /// The program's arguments.
    pub(crate) args: &'a [String],
}

/// The `systemd-run` arguments (after the program name) for `run`.
///
/// The unit is a transient `.service`, the form `jobs::live_systemd_units`
/// queries. `--slice=` and the `CPUQuota=`, `CPUWeight=`, `IOWeight=`,
/// `OOMScoreAdjust=` and `OOMPolicy=` properties appear only when `run.caps`
/// sets them, so a run without them gets exactly the arguments it got before
/// they existed. An idle CPU weight is `CPUWeight=idle`, or `CPUWeight=1`
/// where `run.cpu_idle_supported` is false. The caller checks `run.caps` with
/// [`check_unit_caps`] first. `UnsetEnvironment=` appears only when
/// `run.unset` names a variable, after the other properties.
///
/// Where `run.env_by_name`, a variable goes on the command line by name only
/// and the caller puts its value on the client's environment: a command line
/// is readable by every user on the host, an environment only by its owner.
pub(crate) fn systemd_run_argv(run: &SystemdRun<'_>) -> Vec<OsString> {
    let mut argv: Vec<OsString> = vec![
        "--user".into(),
        "--pipe".into(),
        "--wait".into(),
        "--collect".into(),
        format!("--unit={}", run.unit).into(),
    ];
    if let Some(slice) = &run.caps.slice {
        argv.push(format!("--slice={slice}").into());
    }
    let mut properties = vec![
        "MemoryAccounting=yes".to_string(),
        format!("MemoryMax={}", run.mem_max),
        format!("MemoryHigh={}", run.mem_high),
        format!("MemorySwapMax={}", run.swap_max),
        format!("TimeoutStopSec={}s", STOP_TIMEOUT.as_secs()),
    ];
    if let Some(pct) = run.caps.cpu_quota_pct {
        properties.push(format!("CPUQuota={pct}%"));
    }
    if run.caps.cpu_idle {
        properties.push(if run.cpu_idle_supported {
            "CPUWeight=idle".to_string()
        } else {
            "CPUWeight=1".to_string()
        });
    } else if let Some(weight) = run.caps.cpu_weight {
        properties.push(format!("CPUWeight={weight}"));
    }
    if let Some(weight) = run.caps.io_weight {
        properties.push(format!("IOWeight={weight}"));
    }
    if let Some(adjust) = run.caps.oom_score_adjust {
        properties.push(format!("OOMScoreAdjust={adjust}"));
    }
    if let Some(policy) = run.caps.oom_policy {
        properties.push(format!("OOMPolicy={}", oom_policy_name(policy)));
    }
    // Names only (portable identifiers), split at spaces by systemd-run.
    if !run.unset.is_empty() {
        properties.push(format!("UnsetEnvironment={}", run.unset.join(" ")));
    }
    for property in properties {
        argv.push("-p".into());
        argv.push(property.into());
    }
    argv.push(format!("--working-directory={}", run.cwd.display()).into());
    if let Some(description) = run.description {
        argv.push(format!("--description={description}").into());
    }
    // PATH + HOME, then the invocation env (incl. PYTHONPATH + BLUT_*
    // identity).
    let forwarded = run
        .home_and_path
        .iter()
        .map(|(k, v)| (*k, v.as_str()))
        .chain(run.env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
    for (k, v) in forwarded {
        argv.push(if run.env_by_name {
            format!("--setenv={k}").into()
        } else {
            format!("--setenv={k}={v}").into()
        });
    }
    // A service's command line is expanded like `ExecStart=`: `$VAR`,
    // `${VAR}` and `$$` are rewritten, so an argument holding a `$` (a
    // JSON spec, a password, a regex) would reach the stage changed.
    // Turn expansion off where systemd-run can; escape `$` elsewhere.
    if run.verbatim {
        argv.push("--expand-environment=no".into());
    }
    // Terminator, then the actual kernel command (program + full argv).
    argv.push("--".into());
    argv.push(match run.program.to_str() {
        Some(p) if !run.verbatim => escape_dollars(p).into(),
        _ => run.program.as_os_str().to_os_string(),
    });
    argv.extend(run.args.iter().map(|a| {
        if run.verbatim {
            OsString::from(a)
        } else {
            escape_dollars(a).into()
        }
    }));
    argv
}

/// `OOMPolicy=`'s value for `policy`.
fn oom_policy_name(policy: OomPolicy) -> &'static str {
    match policy {
        OomPolicy::Kill => "kill",
        OomPolicy::Stop => "stop",
        OomPolicy::Continue => "continue",
    }
}

/// The largest weight systemd accepts for `CPUWeight=` and `IOWeight=`.
const MAX_UNIT_WEIGHT: u64 = 10_000;

/// The largest `OOMScoreAdjust=` (the kernel's `oom_score_adj` range ends
/// there). BLUT sets none below 0: an unprivileged user manager cannot.
const MAX_OOM_SCORE_ADJUST: u16 = 1000;

/// The `OOMScoreAdjust=` a unit gets when its class sets none (P14): well
/// above the 100 a user manager's own processes (the desktop) inherit, so
/// the kernel's OOM killer picks a BLUT job first.
pub(crate) const DEFAULT_OOM_SCORE_ADJUST: u16 = 500;

/// `caps` with the OOM backstop filled in where its class set nothing:
/// `OOMScoreAdjust=` [`DEFAULT_OOM_SCORE_ADJUST`], raised to the user
/// manager's own from `oom_floor` (read only then) so a default is never
/// refused, and `OOMPolicy=kill`. What a class sets is kept as it is.
pub(crate) fn with_oom_backstop(
    caps: &CapSpec,
    oom_floor: impl FnOnce() -> std::result::Result<i32, String>,
) -> CapSpec {
    let mut caps = caps.clone();
    if caps.oom_score_adjust.is_none() {
        let floor = oom_floor()
            .ok()
            .and_then(|f| u16::try_from(f).ok())
            .unwrap_or(0);
        caps.oom_score_adjust = Some(
            DEFAULT_OOM_SCORE_ADJUST
                .max(floor)
                .min(MAX_OOM_SCORE_ADJUST),
        );
    }
    if caps.oom_policy.is_none() {
        caps.oom_policy = Some(OomPolicy::Kill);
    }
    caps
}

/// The OOM backstop ([`with_oom_backstop`] of no caps) as `systemd-run -p`
/// properties: `OOMScoreAdjust=` and `OOMPolicy=kill`. For the units BLUT
/// starts with a `systemd-run` line of its own rather than through
/// [`SystemdCgroup::wrap_in_manager`] (a recovered job's runner, an
/// experiment's driver), which host the engine and every library stage it
/// runs in process: the kernel's OOM killer picks them before the desktop
/// too (P14, M4).
pub(crate) fn oom_backstop_properties(
    oom_floor: impl FnOnce() -> std::result::Result<i32, String>,
) -> Vec<String> {
    let caps = with_oom_backstop(&CapSpec::default(), oom_floor);
    let mut properties = Vec::new();
    if let Some(adjust) = caps.oom_score_adjust {
        properties.push(format!("OOMScoreAdjust={adjust}"));
    }
    if let Some(policy) = caps.oom_policy {
        properties.push(format!("OOMPolicy={}", oom_policy_name(policy)));
    }
    properties
}

/// Refuse caps that systemd would reject or misread: a slice that is not a
/// slice unit name ([`valid_slice_name`]), a CPU or IO weight outside
/// 1..=10000, the idle CPU weight together with a numeric one, an
/// `OOMScoreAdjust=` outside 0..=1000, or a 0 % CPU quota.
pub(crate) fn check_unit_caps(caps: &CapSpec) -> Result<()> {
    if let Some(slice) = &caps.slice
        && !valid_slice_name(slice)
    {
        return Err(TrainError::other(format!(
            "systemd containment: slice {slice:?} is not a slice unit name \
             ([A-Za-z0-9_.:-], ending in .slice)"
        )));
    }
    for (name, weight) in [("CPUWeight", caps.cpu_weight), ("IOWeight", caps.io_weight)] {
        if let Some(w) = weight
            && !(1..=MAX_UNIT_WEIGHT).contains(&w)
        {
            return Err(TrainError::other(format!(
                "systemd containment: {name}={w} is outside 1..={MAX_UNIT_WEIGHT}"
            )));
        }
    }
    if caps.cpu_idle
        && let Some(weight) = caps.cpu_weight
    {
        return Err(TrainError::other(format!(
            "systemd containment: CPUWeight=idle and CPUWeight={weight} are both set; \
             a unit takes one"
        )));
    }
    if let Some(adjust) = caps.oom_score_adjust
        && adjust > MAX_OOM_SCORE_ADJUST
    {
        return Err(TrainError::other(format!(
            "systemd containment: OOMScoreAdjust={adjust} is outside 0..={MAX_OOM_SCORE_ADJUST}"
        )));
    }
    if caps.cpu_quota_pct == Some(0) {
        return Err(TrainError::other(
            "systemd containment: CPUQuota=0% would never let the unit run; \
             leave the quota unset for none",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use blut_types::admission::QueueClass;

    use crate::config::broker::BrokerConfig;
    use crate::config::broker::classes::class_settings_for;
    use crate::jobs::NodeScope;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// `systemd_run_argv` for a fixed run: unit `blut-job-stage-7-1` in
    /// `/tmp/job`, described, 8G/40G/2G memory, PATH and HOME plus two
    /// invocation variables, `python3 train.py a$b`.
    fn golden_argv(caps: &CapSpec, env_by_name: bool, verbatim: bool) -> Vec<String> {
        golden_argv_unsetting(caps, env_by_name, verbatim, &[])
    }

    /// [`golden_argv`], with the manager's variables `unset` unset.
    fn golden_argv_unsetting(
        caps: &CapSpec,
        env_by_name: bool,
        verbatim: bool,
        unset: &[String],
    ) -> Vec<String> {
        let home_and_path = [
            ("PATH", "/usr/bin".to_string()),
            ("HOME", "/home/u".to_string()),
        ];
        let env = [
            ("PYTHONPATH".to_string(), "/x".to_string()),
            ("BLUT_JOB".to_string(), "j1".to_string()),
        ];
        let args = ["train.py".to_string(), "a$b".to_string()];
        systemd_run_argv(&SystemdRun {
            unit: "blut-job-stage-7-1",
            cwd: Path::new("/tmp/job"),
            description: Some("blut job 20261209-000000-000000001"),
            mem_max: "8G",
            mem_high: "40G",
            swap_max: "2G",
            caps,
            home_and_path: &home_and_path,
            env: &env,
            unset,
            env_by_name,
            verbatim,
            cpu_idle_supported: true,
            program: Path::new("python3"),
            args: &args,
        })
        .into_iter()
        .map(|a| a.into_string().unwrap())
        .collect()
    }

    /// Without a slice or CPU and IO properties the argv is the one
    /// `wrap_described` built before they existed (recorded from it on
    /// systemd 262, which imports by name and can turn expansion off).
    #[test]
    fn argv_without_the_new_fields_is_unchanged() {
        let caps = CapSpec::new().with_mem_max(Some(8 * GIB));
        assert_eq!(
            golden_argv(&caps, true, true),
            [
                "--user",
                "--pipe",
                "--wait",
                "--collect",
                "--unit=blut-job-stage-7-1",
                "-p",
                "MemoryAccounting=yes",
                "-p",
                "MemoryMax=8G",
                "-p",
                "MemoryHigh=40G",
                "-p",
                "MemorySwapMax=2G",
                "-p",
                "TimeoutStopSec=10s",
                "--working-directory=/tmp/job",
                "--description=blut job 20261209-000000-000000001",
                "--setenv=PATH",
                "--setenv=HOME",
                "--setenv=PYTHONPATH",
                "--setenv=BLUT_JOB",
                "--expand-environment=no",
                "--",
                "python3",
                "train.py",
                "a$b",
            ]
        );
        // An older systemd-run: values on the command line, `$` escaped.
        assert_eq!(
            golden_argv(&caps, false, false),
            [
                "--user",
                "--pipe",
                "--wait",
                "--collect",
                "--unit=blut-job-stage-7-1",
                "-p",
                "MemoryAccounting=yes",
                "-p",
                "MemoryMax=8G",
                "-p",
                "MemoryHigh=40G",
                "-p",
                "MemorySwapMax=2G",
                "-p",
                "TimeoutStopSec=10s",
                "--working-directory=/tmp/job",
                "--description=blut job 20261209-000000-000000001",
                "--setenv=PATH=/usr/bin",
                "--setenv=HOME=/home/u",
                "--setenv=PYTHONPATH=/x",
                "--setenv=BLUT_JOB=j1",
                "--",
                "python3",
                "train.py",
                "a$$b",
            ]
        );
    }

    /// The manager's variables the run lacks are unset by one property,
    /// after the others and before the variables the unit is given.
    #[test]
    fn argv_unsets_the_managers_variables_the_run_lacks() {
        let caps = CapSpec::new().with_mem_max(Some(8 * GIB));
        let unset = ["TMPDIR".to_string(), "XDG_CONFIG_HOME".to_string()];
        assert_eq!(
            golden_argv_unsetting(&caps, true, true, &unset),
            [
                "--user",
                "--pipe",
                "--wait",
                "--collect",
                "--unit=blut-job-stage-7-1",
                "-p",
                "MemoryAccounting=yes",
                "-p",
                "MemoryMax=8G",
                "-p",
                "MemoryHigh=40G",
                "-p",
                "MemorySwapMax=2G",
                "-p",
                "TimeoutStopSec=10s",
                "-p",
                "UnsetEnvironment=TMPDIR XDG_CONFIG_HOME",
                "--working-directory=/tmp/job",
                "--description=blut job 20261209-000000-000000001",
                "--setenv=PATH",
                "--setenv=HOME",
                "--setenv=PYTHONPATH",
                "--setenv=BLUT_JOB",
                "--expand-environment=no",
                "--",
                "python3",
                "train.py",
                "a$b",
            ]
        );
    }

    #[test]
    fn argv_places_the_unit_in_its_slice_with_cpu_and_io_properties() {
        let caps = CapSpec::new()
            .with_mem_max(Some(8 * GIB))
            .with_slice(Some("blut-ci.slice".into()))
            .with_cpu_quota_pct(Some(400))
            .with_cpu_weight(Some(50))
            .with_io_weight(Some(200));
        assert_eq!(
            golden_argv(&caps, true, true),
            [
                "--user",
                "--pipe",
                "--wait",
                "--collect",
                "--unit=blut-job-stage-7-1",
                "--slice=blut-ci.slice",
                "-p",
                "MemoryAccounting=yes",
                "-p",
                "MemoryMax=8G",
                "-p",
                "MemoryHigh=40G",
                "-p",
                "MemorySwapMax=2G",
                "-p",
                "TimeoutStopSec=10s",
                "-p",
                "CPUQuota=400%",
                "-p",
                "CPUWeight=50",
                "-p",
                "IOWeight=200",
                "--working-directory=/tmp/job",
                "--description=blut job 20261209-000000-000000001",
                "--setenv=PATH",
                "--setenv=HOME",
                "--setenv=PYTHONPATH",
                "--setenv=BLUT_JOB",
                "--expand-environment=no",
                "--",
                "python3",
                "train.py",
                "a$b",
            ]
        );
        // Each one alone, in its place, and still a `.service` unit.
        let slice_only = golden_argv(
            &CapSpec::new().with_slice(Some("a.slice".into())),
            true,
            true,
        );
        assert_eq!(
            slice_only[4..6],
            ["--unit=blut-job-stage-7-1", "--slice=a.slice"]
        );
        assert!(
            !slice_only
                .iter()
                .any(|a| a.starts_with("CPU") || a.starts_with("IO"))
        );
        assert!(!slice_only.iter().any(|a| a.contains("--scope")));
        let io_only = golden_argv(&CapSpec::new().with_io_weight(Some(1)), true, true);
        let at = io_only.iter().position(|a| a == "IOWeight=1").unwrap();
        assert_eq!(io_only[at - 1], "-p");
        assert!(!io_only.iter().any(|a| a.starts_with("--slice")));
    }

    #[test]
    fn invalid_slice_names_are_rejected() {
        for good in ["ci.slice", "blut-test.slice", "a_b.c:d-e.slice", "-.slice"] {
            assert!(valid_slice_name(good), "{good}");
        }
        let long = format!("{}.slice", "a".repeat(250));
        for bad in [
            "",
            ".slice",
            "ci",
            "ci.service",
            "ci.slice ",
            "ci slice.slice",
            "../ci.slice",
            "ci.slice\n",
            "c=i.slice",
            "çi.slice",
            long.as_str(),
        ] {
            assert!(!valid_slice_name(bad), "{bad:?}");
            let err = SystemdCgroup
                .wrap_command(
                    Path::new("sleep"),
                    &["1".into()],
                    Path::new("/tmp/job"),
                    &[],
                    "blut-job-stage",
                    &CapSpec::new().with_slice(Some(bad.to_string())),
                )
                .err()
                .unwrap_or_else(|| panic!("slice {bad:?} accepted"));
            assert!(err.to_string().contains("not a slice unit name"), "{err}");
        }
    }

    #[test]
    fn weights_and_quotas_systemd_would_refuse_are_rejected() {
        let wrap = |caps: CapSpec| {
            SystemdCgroup.wrap_in_manager(
                Path::new("sleep"),
                &["1".into()],
                Path::new("/tmp/job"),
                &[],
                "blut-job-stage",
                &caps,
                None,
                || Ok(Vec::new()),
            )
        };
        for caps in [
            CapSpec::new().with_cpu_weight(Some(0)),
            CapSpec::new().with_cpu_weight(Some(10_001)),
            CapSpec::new().with_io_weight(Some(0)),
            CapSpec::new().with_io_weight(Some(10_001)),
            CapSpec::new().with_cpu_quota_pct(Some(0)),
        ] {
            assert!(wrap(caps.clone()).is_err(), "{caps:?} accepted");
        }
        for caps in [
            CapSpec::new().with_cpu_weight(Some(1)),
            CapSpec::new().with_io_weight(Some(10_000)),
            CapSpec::new().with_cpu_quota_pct(Some(1)),
            CapSpec::new().with_cpu_quota_pct(Some(6400)),
        ] {
            assert!(wrap(caps.clone()).is_ok(), "{caps:?} refused");
        }
    }

    #[test]
    fn a_relative_program_with_a_slash_resolves_against_cwd() {
        let resolve = |program: &str, cwd: &str| {
            program_for_unit(Path::new(program), Path::new(cwd)).unwrap()
        };
        assert_eq!(
            resolve("bin/p", "/tmp/job"),
            PathBuf::from("/tmp/job/bin/p")
        );
        assert_eq!(resolve("./p", "/tmp/job"), PathBuf::from("/tmp/job/p"));
        // `..` is kept and symlinks are not resolved.
        assert_eq!(
            resolve("../bin/p", "/tmp/job"),
            PathBuf::from("/tmp/job/../bin/p")
        );
        // A bare name goes through PATH; an absolute path is used as given.
        assert_eq!(resolve("python3", "/tmp/job"), PathBuf::from("python3"));
        assert_eq!(
            resolve("/usr/bin/env", "/tmp/job"),
            PathBuf::from("/usr/bin/env")
        );
        // A relative cwd is absolute against this process's folder, as
        // `systemd-run` makes `--working-directory=` absolute.
        let here = std::env::current_dir().unwrap();
        assert_eq!(resolve("bin/p", "job"), here.join("job/bin/p"));
    }

    #[test]
    fn wrap_shapes_systemd_run_argv() {
        let be = SystemdCgroup;
        let caps = CapSpec {
            mem_max: Some(8 * 1024 * 1024 * 1024),
            mem_high: None,
            swap_max: None,
            ..Default::default()
        };
        let wr = be
            .wrap_in_manager(
                &PathBuf::from("python3"),
                &["train.py".into(), "--epochs".into(), "5".into()],
                &PathBuf::from("/tmp/job"),
                &[("PYTHONPATH".into(), "/x".into())],
                "blut-job-stage",
                &caps,
                None,
                || Ok(Vec::new()),
            )
            .unwrap();
        let std = wr.command.as_std();
        assert_eq!(std.get_program(), "systemd-run");
        let argv: Vec<String> = std
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(argv.contains(&"--user".to_string()));
        assert!(argv.contains(&"--unit=blut-job-stage".to_string()));
        assert!(argv.contains(&"MemoryMax=8G".to_string()));
        // A cancel escalates to SIGKILL after 10 s, not the manager's default.
        let timeout = argv
            .iter()
            .position(|a| a == "TimeoutStopSec=10s")
            .expect("TimeoutStopSec set");
        assert_eq!(argv[timeout - 1], "-p");
        // systemd-run's own description (the command line) unless given one.
        assert!(!argv.iter().any(|a| a.starts_with("--description")));
        if imports_env_by_name() {
            // Name only on the command line; the value rides the client's env.
            assert!(argv.contains(&"--setenv=PYTHONPATH".to_string()));
            assert!(
                !argv.iter().any(|a| a.contains("/x")),
                "value leaked: {argv:?}"
            );
            let env: Vec<_> = std
                .get_envs()
                .map(|(k, v)| (k.to_os_string(), v.map(|v| v.to_os_string())))
                .collect();
            assert!(env.contains(&("PYTHONPATH".into(), Some("/x".into()))));
        } else {
            assert!(argv.contains(&"--setenv=PYTHONPATH=/x".to_string()));
        }
        assert_eq!(
            argv.contains(&"--expand-environment=no".to_string()),
            expansion_can_be_disabled()
        );
        // kernel command comes after `--`.
        let dd = argv.iter().position(|a| a == "--").unwrap();
        assert_eq!(argv[dd + 1], "python3");
        assert_eq!(argv[dd + 2], "train.py");
        assert_eq!(wr.peak_source, PeakSource::StderrLine);
    }

    #[test]
    fn a_description_goes_before_the_command() {
        let wr = SystemdCgroup
            .wrap_in_manager(
                &PathBuf::from("sleep"),
                &["--description=not-an-option".into()],
                &PathBuf::from("/tmp/job"),
                &[],
                "blut-job-stage",
                &CapSpec::default(),
                Some("blut job 20261030-000000-000000001"),
                || Ok(Vec::new()),
            )
            .unwrap();
        let argv: Vec<String> = wr
            .command
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let dd = argv.iter().position(|a| a == "--").unwrap();
        let described = argv
            .iter()
            .position(|a| a == "--description=blut job 20261030-000000-000000001")
            .expect("description set");
        assert!(described < dd, "{argv:?}");
        assert_eq!(argv[dd + 2], "--description=not-an-option");
    }

    /// The `systemd-run` arguments [`SystemdCgroup::wrap_in_manager`]
    /// builds for `env` under a user manager whose environment block holds
    /// `manager`.
    fn argv_under(manager: &[&str], env: &[(String, String)]) -> Vec<String> {
        let manager: Vec<String> = manager.iter().map(|n| n.to_string()).collect();
        let wr = SystemdCgroup
            .wrap_in_manager(
                Path::new("python3"),
                &["train.py".into()],
                Path::new("/tmp/job"),
                env,
                "blut-job-stage",
                &CapSpec::default(),
                None,
                || Ok(manager),
            )
            .unwrap();
        wr.command
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    /// The names of the `UnsetEnvironment=` property in `argv`, `None` when
    /// it has none.
    fn unset_in(argv: &[String]) -> Option<Vec<String>> {
        let at = argv
            .iter()
            .position(|a| a.starts_with("UnsetEnvironment="))?;
        assert_eq!(argv[at - 1], "-p", "{argv:?}");
        let dd = argv.iter().position(|a| a == "--").unwrap();
        assert!(at < dd, "after the command: {argv:?}");
        Some(
            argv[at]["UnsetEnvironment=".len()..]
                .split(' ')
                .map(str::to_string)
                .collect(),
        )
    }

    /// A unit starts from the user manager's environment block, and
    /// `--setenv` only adds to it: a variable the run does not have (one a
    /// caller such as blut-web removed, `TMPDIR` here) is unset, or the unit
    /// would get the manager's value.
    #[test]
    fn a_unit_gets_none_of_the_managers_variables_the_run_does_not_have() {
        let env = [
            ("PYTHONPATH".to_string(), "/x".to_string()),
            ("LANG".to_string(), "C.UTF-8".to_string()),
        ];
        let argv = argv_under(
            &[
                "LANG",
                "PYTHONPATH",
                "TMPDIR",
                "XDG_CONFIG_HOME",
                "INVOCATION_ID",
                "PATH",
                "HOME",
            ],
            &env,
        );
        let unset = unset_in(&argv).expect("UnsetEnvironment= set");
        // What the run has is given, and stays; what systemd sets for the
        // unit itself is left to it. `PATH` and `HOME` are forwarded when
        // this process has them.
        let mut expect = vec!["TMPDIR".to_string(), "XDG_CONFIG_HOME".to_string()];
        for name in ["HOME", "PATH"] {
            if std::env::var(name).is_err() {
                expect.push(name.to_string());
            }
        }
        expect.sort();
        assert_eq!(unset, expect, "{argv:?}");
        for given in ["PYTHONPATH", "LANG"] {
            assert!(
                argv.contains(&format!("--setenv={given}"))
                    || argv
                        .iter()
                        .any(|a| a.starts_with(&format!("--setenv={given}="))),
                "{argv:?}"
            );
        }
        // A manager with nothing more than the run has: no property at all.
        let argv = argv_under(&["LANG", "PYTHONPATH"], &env);
        assert_eq!(unset_in(&argv), None, "{argv:?}");
    }

    #[test]
    fn a_unit_is_refused_when_the_managers_environment_cannot_be_read() {
        let err = SystemdCgroup
            .wrap_in_manager(
                Path::new("python3"),
                &[],
                Path::new("/tmp/job"),
                &[],
                "blut-job-stage",
                &CapSpec::default(),
                None,
                || Err("no bus".to_string()),
            )
            .err()
            .expect("started without the manager's environment");
        let why = err.to_string();
        assert!(
            why.contains("the user manager's environment cannot be read (no bus)"),
            "{why}"
        );
    }

    #[test]
    fn the_unset_list_names_only_what_the_unit_is_not_given() {
        let manager: Vec<String> = [
            "TMPDIR",
            "A",
            "PATH",
            "MANAGERPID",
            "NOTIFY_SOCKET",
            "BASH_FUNC_x%%",
            "A",
        ]
        .iter()
        .map(|n| n.to_string())
        .collect();
        assert_eq!(
            names_to_unset(&manager, ["PATH", "B"]),
            ["A".to_string(), "TMPDIR".to_string()]
        );
        assert_eq!(
            names_to_unset(&manager, ["PATH", "A", "TMPDIR"]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn show_environment_output_gives_the_names() {
        let text = "HOME=/home/u\nTMPDIR=/tmp\nGREETING=$'a\\nb=c'\n\
                    not a variable\n=x\n1BAD=y\nEMPTY=\nPATH=/usr/bin\n";
        assert_eq!(
            parse_env_names(text),
            ["EMPTY", "GREETING", "HOME", "PATH", "TMPDIR"]
        );
    }

    /// The names are read from `systemctl --user show-environment`; a
    /// failed one is an error, not an empty list.
    #[cfg(unix)]
    #[test]
    fn the_managers_names_are_read_from_systemctl() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let shim = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        // It prints the names when asked for exactly `--user show-environment`.
        let ok = shim(
            "ok",
            r#"[ "$1 $2" = "--user show-environment" ] || exit 3
printf 'TMPDIR=/srv/ws/tmp\nPATH=/usr/bin\n'"#,
        );
        let failing = shim("failing", "exit 1");
        let read = |path: &Path| {
            // ETXTBSY while another test's fork holds a fresh script open.
            for _ in 0..50 {
                match read_user_manager_env_names(std::process::Command::new(path)) {
                    Err(why) if why.contains("Text file busy") => {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    other => return other,
                }
            }
            panic!("{} stayed busy", path.display())
        };
        assert_eq!(read(&ok).unwrap(), ["PATH", "TMPDIR"]);
        let why = read(&failing).unwrap_err();
        assert!(why.contains("failed"), "{why}");
        let why = read(&dir.path().join("missing")).unwrap_err();
        assert!(why.contains("did not run"), "{why}");
    }

    #[test]
    fn dollars_are_escaped_for_execstart_expansion() {
        assert_eq!(
            escape_dollars(r#"{"pw":"a$b","x":"$$"}"#),
            r#"{"pw":"a$$b","x":"$$$$"}"#
        );
        assert_eq!(escape_dollars("plain"), "plain");
    }

    #[test]
    fn systemd_versions_parse() {
        assert_eq!(
            parse_systemd_version("systemd 262 (262.1-1-arch)\n+PAM"),
            Some(262)
        );
        assert_eq!(
            parse_systemd_version("systemd 249 (249.11-0ubuntu3)"),
            Some(249)
        );
        assert_eq!(parse_systemd_version("not systemd"), None);
        assert_eq!(parse_systemd_version(""), None);
    }

    #[test]
    fn inherited_env_keeps_the_callers_and_lets_extra_win() {
        // Every test process has PATH; HOME is set on any CI runner.
        let env = inherited_env(&[
            ("PATH".into(), "/override".into()),
            ("BLUT_X".into(), "1".into()),
        ]);
        let paths: Vec<_> = env.iter().filter(|(k, _)| k == "PATH").collect();
        assert_eq!(paths, [&("PATH".to_string(), "/override".to_string())]);
        assert!(env.iter().any(|(k, v)| k == "BLUT_X" && v == "1"));
        assert!(
            env.iter()
                .all(|(k, _)| !NOT_FORWARDED.contains(&k.as_str()))
        );
        assert!(env.iter().all(|(k, _)| !k.contains('%') && !k.is_empty()));
    }

    #[test]
    fn parse_peak_reads_the_line_systemd_262_prints() {
        let be = SystemdCgroup;
        assert_eq!(
            be.parse_peak("                   Memory peak: 2.4M (swap: 0B)"),
            Some((2.4 * 1024.0 * 1024.0) as u64)
        );
    }

    #[test]
    fn parse_peak_delegates() {
        let be = SystemdCgroup;
        assert_eq!(
            be.parse_peak("Memory peak: 4G"),
            Some(4 * 1024 * 1024 * 1024)
        );
        assert_eq!(be.parse_peak("nope"), None);
    }

    // ── Per-class settings (S1a) ────────────────────────────────────────

    /// Class tables for the goldens (fixtures: the engine ships no values).
    /// `interactive` has none.
    const CLASS_TABLES: &str = r#"
[queue.class.ci]
cpu_weight = 200
oom_score_adjust = 400
cpu_quota_from_needs = true

[queue.class.batch]
cpu_weight = "idle"
oom_score_adjust = 700
oom_policy = "kill"
cpu_quota_from_needs = false
"#;

    /// The caps of a `cpu=4,ram=8G` node of `class` under [`CLASS_TABLES`],
    /// from the launcher's default 44G/40G/12G.
    fn class_caps(class: QueueClass) -> CapSpec {
        let cfg: BrokerConfig = toml::from_str(CLASS_TABLES).unwrap();
        let scope = NodeScope::new(3, class)
            .with_needs(Some("cpu=4,ram=8G".parse().unwrap()))
            .with_class_settings(class_settings_for(&cfg, class));
        let base = CapSpec::new()
            .with_mem_max(Some(44 * GIB))
            .with_mem_high(Some(40 * GIB))
            .with_swap_max(Some(12 * GIB));
        crate::containment::node_caps::apply_node_scope(base, Some(&scope), "systemd").unwrap()
    }

    /// `systemd_run_argv` for `caps` as systemd-run `version` would get it
    /// from `wrap_described`: the memory knobs resolved from the caps, and
    /// what `version` can do. No environment, no description.
    fn argv_on(caps: &CapSpec, version: u32) -> Vec<String> {
        let mem_max = mem_knob(caps.mem_max, "MEMMAX", "44G");
        let mem_high = mem_knob(caps.mem_high, "MEMHIGH", "40G");
        let swap_max = mem_knob(caps.swap_max, "SWAPMAX", "2G");
        systemd_run_argv(&SystemdRun {
            unit: "blut-job-stage-7-1",
            cwd: Path::new("/tmp/job"),
            description: None,
            mem_max: &mem_max,
            mem_high: &mem_high,
            swap_max: &swap_max,
            caps,
            home_and_path: &[],
            env: &[],
            unset: &[],
            env_by_name: version >= SETENV_BY_NAME_SINCE,
            verbatim: version >= EXPAND_ENVIRONMENT_SINCE,
            cpu_idle_supported: cpu_idle_supported(Some(version)),
            program: Path::new("python3"),
            args: &["train.py".to_string()],
        })
        .into_iter()
        .map(|a| a.into_string().unwrap())
        .collect()
    }

    /// The start of every golden below: the unit and its memory properties.
    const HEAD: [&str; 15] = [
        "--user",
        "--pipe",
        "--wait",
        "--collect",
        "--unit=blut-job-stage-7-1",
        "-p",
        "MemoryAccounting=yes",
        "-p",
        "MemoryMax=8G",
        "-p",
        "MemoryHigh=40G",
        "-p",
        "MemorySwapMax=12G",
        "-p",
        "TimeoutStopSec=10s",
    ];

    fn golden(properties: &[&str], tail: &[&str]) -> Vec<String> {
        let mut argv: Vec<String> = HEAD.iter().map(|a| a.to_string()).collect();
        for property in properties {
            argv.push("-p".into());
            argv.push(property.to_string());
        }
        argv.extend(tail.iter().map(|a| a.to_string()));
        argv
    }

    const TAIL_262: [&str; 5] = [
        "--working-directory=/tmp/job",
        "--expand-environment=no",
        "--",
        "python3",
        "train.py",
    ];

    #[test]
    fn class_goldens_on_systemd_262() {
        assert_eq!(
            argv_on(&class_caps(QueueClass::Batch), 262),
            golden(
                &["CPUWeight=idle", "OOMScoreAdjust=700", "OOMPolicy=kill"],
                &TAIL_262
            )
        );
        assert_eq!(
            argv_on(&class_caps(QueueClass::Ci), 262),
            golden(
                &["CPUQuota=400%", "CPUWeight=200", "OOMScoreAdjust=400"],
                &TAIL_262
            )
        );
        // No table: the defaults. cpu= maps to no CPUQuota= unless a class
        // turns cpu_quota_from_needs on.
        assert_eq!(
            argv_on(&class_caps(QueueClass::Interactive), 262),
            golden(&[], &TAIL_262)
        );
        // 262 sets the idle weight with no warning.
        let caps = class_caps(QueueClass::Batch);
        assert_eq!(
            unit_preflight(&caps, Some(262), || Ok(100)).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn before_252_idle_is_cpu_weight_1_with_a_note() {
        let caps = class_caps(QueueClass::Batch);
        assert_eq!(
            argv_on(&caps, 251),
            golden(
                &["CPUWeight=1", "OOMScoreAdjust=700", "OOMPolicy=kill"],
                &["--working-directory=/tmp/job", "--", "python3", "train.py"]
            )
        );
        assert_eq!(
            unit_preflight(&caps, Some(251), || Ok(100)).unwrap(),
            [
                "systemd-run 251 is older than 252, which takes CPUWeight=idle; the unit gets \
              CPUWeight=1, the lowest weight, which still competes with the desktop"
            ]
        );
        // An unknown version is treated the same way.
        let notes = unit_preflight(&caps, None, || Ok(100)).unwrap();
        assert!(
            notes.len() == 1 && notes[0].starts_with("systemd-run of unknown version"),
            "{notes:?}"
        );
        assert!(!cpu_idle_supported(None) && cpu_idle_supported(Some(252)));
        // No idle weight, no note.
        assert!(cpu_idle_note(&class_caps(QueueClass::Ci), Some(200)).is_none());
    }

    #[test]
    fn idle_with_a_numeric_weight_and_oom_scores_above_1000_are_refused() {
        let idle_and_weight = CapSpec::new().with_cpu_idle(true).with_cpu_weight(Some(50));
        let err = check_unit_caps(&idle_and_weight).unwrap_err().to_string();
        assert_eq!(
            err,
            "systemd containment: CPUWeight=idle and CPUWeight=50 are both set; a unit takes one"
        );
        let err = check_unit_caps(&CapSpec::new().with_oom_score_adjust(Some(1001)))
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "systemd containment: OOMScoreAdjust=1001 is outside 0..=1000"
        );
        // -1 cannot be built: the field is a u16, and `broker.toml` refuses a
        // negative value at parse (tests/class_caps.rs).
        for ok in [
            CapSpec::new().with_cpu_idle(true),
            CapSpec::new().with_oom_score_adjust(Some(0)),
            CapSpec::new().with_oom_score_adjust(Some(1000)),
        ] {
            check_unit_caps(&ok).unwrap_or_else(|e| panic!("{ok:?}: {e}"));
        }
        // A launch checks before it builds anything (no floor is read: the
        // refusal comes first).
        for caps in [
            idle_and_weight,
            CapSpec::new().with_oom_score_adjust(Some(1001)),
        ] {
            assert!(
                SystemdCgroup
                    .wrap_command(
                        Path::new("sleep"),
                        &["1".into()],
                        Path::new("/tmp/job"),
                        &[],
                        "blut-job-stage",
                        &caps,
                    )
                    .is_err(),
                "{caps:?} accepted"
            );
        }
    }

    #[test]
    fn oom_policies_render_by_name() {
        for (policy, name) in [
            (OomPolicy::Kill, "OOMPolicy=kill"),
            (OomPolicy::Stop, "OOMPolicy=stop"),
            (OomPolicy::Continue, "OOMPolicy=continue"),
        ] {
            let argv = argv_on(&CapSpec::new().with_oom_policy(Some(policy)), 262);
            let at = argv.iter().position(|a| a == name).expect(name);
            assert_eq!(argv[at - 1], "-p");
        }
    }

    #[test]
    fn infinity_is_rendered_by_name() {
        assert_eq!(mem_knob(Some(u64::MAX), "MEMHIGH", "40G"), "infinity");
        assert_eq!(mem_knob(Some(16 * GIB), "MEMHIGH", "40G"), "16G");
    }

    /// Sets `BLUT_SYSTEMCTL` under the crate's env lock; restores it on drop.
    struct SystemctlShim {
        dir: tempfile::TempDir,
        saved: Option<std::ffi::OsString>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl SystemctlShim {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            Self {
                dir: tempfile::tempdir().unwrap(),
                saved: std::env::var_os("BLUT_SYSTEMCTL"),
                _lock: lock,
            }
        }

        /// Make `$BLUT_SYSTEMCTL` a script running `body`, which may log its
        /// arguments to `$0.args`.
        fn answer(&self, name: &str, body: &str) {
            use std::os::unix::fs::PermissionsExt as _;
            let script = self.dir.path().join(name);
            std::fs::write(
                &script,
                format!("#!/bin/sh\nprintf '%s ' \"$@\" > \"$0.args\"\n{body}\n"),
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            // SAFETY: TEST_ENV_LOCK is held; restored on drop.
            unsafe { std::env::set_var("BLUT_SYSTEMCTL", &script) };
        }

        fn args(&self, name: &str) -> String {
            std::fs::read_to_string(self.dir.path().join(format!("{name}.args"))).unwrap()
        }
    }

    impl Drop for SystemctlShim {
        fn drop(&mut self) {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match self.saved.take() {
                    Some(v) => std::env::set_var("BLUT_SYSTEMCTL", v),
                    None => std::env::remove_var("BLUT_SYSTEMCTL"),
                }
            }
        }
    }

    #[test]
    fn a_class_below_the_user_managers_oom_score_adjust_is_refused() {
        let shim = SystemctlShim::new();
        shim.answer("answers", "echo OOMScoreAdjust=100");
        let floor = read_user_manager_oom_score_adjust(crate::jobs::systemctl_command());
        assert_eq!(floor, Ok(100));
        let uid = parse_real_uid(&std::fs::read_to_string("/proc/self/status").unwrap()).unwrap();
        assert_eq!(
            shim.args("answers"),
            format!("show -p OOMScoreAdjust -- user@{uid}.service ")
        );
        let caps = |adjust| CapSpec::new().with_oom_score_adjust(Some(adjust));
        let err = unit_preflight(&caps(50), Some(262), || floor.clone())
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "systemd containment: OOMScoreAdjust=50 is below 100, the user manager's own \
             OOMScoreAdjust; an unprivileged manager cannot give a unit less than its own. Set \
             the class's oom_score_adjust to 100 or more"
        );
        for adjust in [100, 400, 1000] {
            assert_eq!(
                unit_preflight(&caps(adjust), Some(262), || floor.clone()).unwrap(),
                Vec::<String>::new(),
                "{adjust}"
            );
        }
        // No OOMScoreAdjust: the floor is never read.
        unit_preflight(
            &CapSpec::new(),
            Some(262),
            || -> std::result::Result<i32, String> {
                panic!("read the floor with no OOMScoreAdjust")
            },
        )
        .unwrap();
    }

    #[test]
    fn a_unit_with_no_oom_settings_gets_the_backstop() {
        // Nothing set: 500 and kill, raised to a manager floor above 500,
        // and never refused for it.
        let caps = with_oom_backstop(&CapSpec::new(), || Ok(100));
        assert_eq!(caps.oom_score_adjust, Some(DEFAULT_OOM_SCORE_ADJUST));
        assert_eq!(caps.oom_policy, Some(OomPolicy::Kill));
        let high = with_oom_backstop(&CapSpec::new(), || Ok(800));
        assert_eq!(high.oom_score_adjust, Some(800));
        assert!(unit_preflight(&high, Some(262), || Ok(800)).is_ok());
        let unread = with_oom_backstop(&CapSpec::new(), || Err("no bus".into()));
        assert_eq!(unread.oom_score_adjust, Some(DEFAULT_OOM_SCORE_ADJUST));
        // A class's own settings are kept, and its floor is not read.
        let class = CapSpec::new()
            .with_oom_score_adjust(Some(200))
            .with_oom_policy(Some(OomPolicy::Continue));
        let kept = with_oom_backstop(&class, || -> std::result::Result<i32, String> {
            panic!("read the floor for a class's own OOMScoreAdjust")
        });
        assert_eq!(kept.oom_score_adjust, Some(200));
        assert_eq!(kept.oom_policy, Some(OomPolicy::Continue));
        // The unit's command line carries them.
        let wr = SystemdCgroup
            .wrap_in_manager(
                Path::new("sleep"),
                &["1".into()],
                Path::new("/tmp/job"),
                &[],
                "blut-job-stage",
                &class.clone().with_oom_score_adjust(None),
                None,
                || Ok(Vec::new()),
            )
            .unwrap();
        let argv: Vec<String> = wr
            .command
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(argv.contains(&"OOMPolicy=continue".to_string()), "{argv:?}");
        assert!(
            argv.iter().any(|a| a
                .strip_prefix("OOMScoreAdjust=")
                .and_then(|n| n.parse::<u16>().ok())
                .is_some_and(|n| n >= DEFAULT_OOM_SCORE_ADJUST)),
            "{argv:?}"
        );
    }

    #[test]
    fn an_unreadable_oom_floor_is_a_warning_not_a_refusal() {
        let shim = SystemctlShim::new();
        let mut whys = Vec::new();
        for (name, body) in [
            ("fails", "exit 1"),
            ("silent", "echo Id=user@1000.service"),
            ("garbled", "echo OOMScoreAdjust=lots"),
        ] {
            shim.answer(name, body);
            let floor = read_user_manager_oom_score_adjust(crate::jobs::systemctl_command());
            let why = floor.clone().expect_err(name);
            let notes = unit_preflight(
                &CapSpec::new().with_oom_score_adjust(Some(50)),
                Some(262),
                || floor,
            )
            .unwrap_or_else(|e| panic!("{name}: refused: {e}"));
            assert_eq!(
                notes,
                [format!(
                    "OOMScoreAdjust=50 is not checked against the user manager's own: {why}"
                )],
                "{name}"
            );
            whys.push(why);
        }
        assert!(whys[0].contains("failed"), "{}", whys[0]);
        assert!(
            whys[1].ends_with("printed no OOMScoreAdjust"),
            "{}",
            whys[1]
        );
        let missing = std::process::Command::new(shim.dir.path().join("no-such-systemctl"));
        let why = read_user_manager_oom_score_adjust(missing).unwrap_err();
        assert!(why.contains("did not run"), "{why}");
    }

    #[test]
    fn systemctl_show_and_status_lines_parse() {
        assert_eq!(parse_oom_score_adjust("OOMScoreAdjust=100\n"), Some(100));
        assert_eq!(
            parse_oom_score_adjust("Id=x\nOOMScoreAdjust=-50\n"),
            Some(-50)
        );
        assert_eq!(parse_oom_score_adjust("OOMScoreAdjust=\n"), None);
        assert_eq!(parse_oom_score_adjust(""), None);
        assert_eq!(
            parse_real_uid("Name:\tx\nUid:\t1000\t1001\t1002\t1003\n"),
            Some(1000)
        );
        assert_eq!(parse_real_uid("Gid:\t5\n"), None);
    }
}
