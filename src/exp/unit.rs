// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Starts a trial's driver as a transient systemd user unit. Written by
//! package EX-launch.
//!
//! The driver is `blut exp trial run <exp> <trial>` in a unit of its own,
//! started with `systemd-run --user` (docs/EXPERIMENTS.md, "EX-launch"):
//!
//! - the unit name is `blut-trial-<exp8>-<trial>`, deterministic, so a second
//!   start of a live trial finds the first ([`SpawnResult::AlreadyLive`]);
//! - it runs in the slice of its queue class (`[queue.slices]`), not in
//!   systemd-run's default `app.slice`, which the host scheduler reads as the
//!   desktop: the driver scores and bootstraps in-process;
//! - systemd restarts it when it fails, at most `attempts` more times within
//!   an hour, and `--collect` unloads it when it ends, failed or not;
//! - it gets `PATH`, `HOME` and the variables that point BLUT at its stores,
//!   so a detached driver writes where its caller would. Credentials and the
//!   nested-lease markers are never passed.
//!
//! `$BLUT_SYSTEMD_RUN` replaces `systemd-run` (a test shim), and its
//! `--version` decides how variables are passed and whether `$` is escaped,
//! as for node units. Nothing here enables lingering.

#[cfg(target_os = "linux")]
use std::ffi::{OsStr, OsString};
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use anyhow::bail;
#[cfg(target_os = "linux")]
use anyhow::{Context, anyhow};
use blut_types::admission::QueueClass;
use sha2::{Digest, Sha256};

#[cfg(target_os = "linux")]
use crate::containment::systemd::{EXPAND_ENVIRONMENT_SINCE, SETENV_BY_NAME_SINCE, escape_dollars};

// Unix only: the scheduler lock and stores are pinned through XDG variables,
// which Windows does not read.
#[cfg(all(test, unix))]
mod launch_seam_tests;

/// Replaces the `systemd-run` program, like `$BLUT_SYSTEMCTL` does
/// `systemctl`.
pub const SYSTEMD_RUN_ENV: &str = "BLUT_SYSTEMD_RUN";

/// Every driver unit's name starts with this.
pub const UNIT_PREFIX: &str = "blut-trial-";

/// The most characters of the trial id a unit name keeps.
const TRIAL_PART_MAX: usize = 64;

/// How long `systemd-run` and `systemctl` may take to answer.
const COMMAND_WAIT: Duration = Duration::from_secs(30);

#[cfg(target_os = "linux")]
/// Variables a driver gets when its caller has them, in this order.
const FORWARDED: &[&str] = &[
    "PATH",
    "HOME",
    "BLUT_TRAIN_DATA_DIR",
    "LAMU_TRAIN_DATA_DIR",
    "BLUT_TRAIN_JOBS_DIR",
    "LAMU_TRAIN_JOBS_DIR",
    "BLUT_REGISTRY_DB",
    "BLUT_EXP_STATE_DIR",
    "BLUT_EXP_DIR",
    "BLUT_ADMISSION_DIR",
    "BLUT_BROKER_CONFIG",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "BLUT_ACTOR",
    "BLUT_MODEL_GOVERNED_ALIASES",
    "BLUT_CODE_DIR",
    "BLUT_COOKBOOKS_FILE",
];

#[cfg(target_os = "linux")]
/// Forwarded by prefix, after [`FORWARDED`]: every `BLUT_CACHE_*` and
/// `LAMU_CACHE_*` (its pre-0.4 name), sorted.
const FORWARDED_PREFIXES: &[&str] = &["BLUT_CACHE_", "LAMU_CACHE_"];

#[cfg(target_os = "linux")]
/// Never forwarded: a trial is always top-level, so it must not look nested
/// under the lease of whatever started it (S4-nest's markers).
const NEVER_FORWARDED: &[&str] = &["BLUT_PARENT_LEASE", "BLUT_PARENT_JOB"];

#[cfg(target_os = "linux")]
/// Names ending in one of these hold credentials and are never forwarded.
const SECRET_ENDINGS: &[&str] = &["_TOKEN", "_KEY", "_SECRET"];

/// What [`spawn_driver`] did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpawnResult {
    /// The driver runs as this unit.
    Spawned {
        /// The unit's name.
        unit: String,
    },
    /// The trial already has a driver. Nothing was started.
    AlreadyLive {
        /// The unit's name.
        unit: String,
    },
}

/// Start the driver of `trial_id`, in the slice of `class`. systemd starts it
/// again up to `attempts` times when it could record nothing.
///
/// The working directory is the experiment's spec directory
/// ([`crate::exp::spec::find_spec_dir`] from this process's places); an
/// experiment whose spec cannot be found is refused before anything starts.
pub fn spawn_driver(
    exp: &str,
    trial_id: &str,
    attempts: u32,
    class: QueueClass,
) -> anyhow::Result<SpawnResult> {
    check_id("experiment", exp)?;
    check_id("trial", trial_id)?;
    spawn_unit(exp, trial_id, attempts, class)
}

/// [`spawn_driver`] off Linux: there is no user systemd to start it.
#[cfg(not(target_os = "linux"))]
fn spawn_unit(
    _exp: &str,
    trial_id: &str,
    _attempts: u32,
    _class: QueueClass,
) -> anyhow::Result<SpawnResult> {
    bail!("the driver of trial {trial_id} runs as a systemd user unit, which needs Linux")
}

/// [`spawn_driver`] past its checks.
#[cfg(target_os = "linux")]
fn spawn_unit(
    exp: &str,
    trial_id: &str,
    attempts: u32,
    class: QueueClass,
) -> anyhow::Result<SpawnResult> {
    let unit = driver_unit_name(exp, trial_id);
    if unit_is_live(&unit)? {
        return Ok(SpawnResult::AlreadyLive { unit });
    }
    let cfg = crate::config::broker::load().map_err(|e| anyhow!("{e}"))?;
    let slice = crate::config::broker::pools::slice_for(&cfg, class);
    let search = crate::exp::spec::SpecSearch::from_env(None)?;
    let spec_dir = crate::exp::spec::find_spec_dir(exp, "", &search)
        .with_context(|| format!("the driver of trial {trial_id} needs the spec of {exp}"))?
        .dir;
    let exe = std::env::current_exe().context("find the blut binary")?;
    let program = systemd_run_program();
    let version = systemd_run_version_of(&program);
    let env = forwarded_env(std::env::vars_os());
    let argv = DriverUnit {
        unit: &unit,
        exp,
        trial_id,
        attempts,
        slice: slice.as_deref(),
        spec_dir: &spec_dir,
        exe: &exe,
        env: &env,
        version,
        oom: &crate::containment::systemd::oom_backstop_properties(
            crate::containment::systemd::user_manager_oom_score_adjust,
        ),
    }
    .argv();

    let mut cmd = std::process::Command::new(&program);
    cmd.args(&argv)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = run_bounded(cmd).with_context(|| program.to_string_lossy().into_owned())?;
    if out.status.success() {
        return Ok(SpawnResult::Spawned { unit });
    }
    // Another process may have started the same trial between the check
    // above and this start: systemd refuses a second unit of one name.
    if unit_is_live(&unit)? {
        return Ok(SpawnResult::AlreadyLive { unit });
    }
    bail!(
        "{} --user --unit={unit} failed ({}): {}",
        program.to_string_lossy(),
        out.status,
        String::from_utf8_lossy(&out.stderr).trim()
    )
}

/// The driver unit of `trial_id` in `exp`: `blut-trial-<exp8>-<trial>`.
/// `<exp8>` is the first 8 hex digits of the experiment name's SHA-256. The
/// trial id keeps letters, digits, `-` and `_`, every other character turned
/// into `_`, and at most 64 characters; one that was changed gets the first
/// 8 hex digits of its own SHA-256 appended, so two ids never share a name.
pub fn driver_unit_name(exp: &str, trial_id: &str) -> String {
    let exp8 = &sha256_hex(exp)[..8];
    let mut safe: String = trial_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(TRIAL_PART_MAX)
        .collect();
    if safe != trial_id {
        safe.push('-');
        safe.push_str(&sha256_hex(trial_id)[..8]);
    }
    format!("{UNIT_PREFIX}{exp8}-{safe}")
}

/// Whether the user has lingering on: a file check of
/// `/var/lib/systemd/linger/$USER`. Without it the user's units, drivers
/// included, stop when the user's last session ends. Never turned on here.
pub fn linger_enabled() -> bool {
    let user = std::env::var_os("USER")
        .or_else(|| std::env::var_os("LOGNAME"))
        .filter(|user| !user.is_empty());
    user.is_some_and(|user| Path::new("/var/lib/systemd/linger").join(user).is_file())
}

/// Whether the user's systemd manager answers (`systemctl --user
/// show-environment`, through `$BLUT_SYSTEMCTL` when set).
pub fn user_bus_available() -> bool {
    let mut cmd = crate::jobs::systemctl_command();
    cmd.args(["--user", "show-environment"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    run_bounded(cmd).is_ok_and(|out| out.status.success())
}

#[cfg(target_os = "linux")]
/// One driver unit's `systemd-run` arguments.
struct DriverUnit<'a> {
    unit: &'a str,
    exp: &'a str,
    trial_id: &'a str,
    attempts: u32,
    slice: Option<&'a str>,
    spec_dir: &'a Path,
    exe: &'a Path,
    env: &'a [(String, OsString)],
    /// The systemd-run release; `None` when it could not be read.
    version: Option<u32>,
    /// The OOM backstop's properties
    /// ([`oom_backstop_properties`](crate::containment::systemd::oom_backstop_properties)):
    /// the driver runs the engine and its library stages (M4).
    oom: &'a [String],
}

#[cfg(target_os = "linux")]
impl DriverUnit<'_> {
    fn argv(&self) -> Vec<OsString> {
        let by_name = self.version.is_some_and(|v| v >= SETENV_BY_NAME_SINCE);
        let verbatim = self.version.is_some_and(|v| v >= EXPAND_ENVIRONMENT_SINCE);
        let mut argv: Vec<OsString> = vec![
            "--user".into(),
            "--collect".into(),
            format!("--unit={}", self.unit).into(),
            format!(
                "--description=blut trial {} of experiment {}",
                self.trial_id, self.exp
            )
            .into(),
        ];
        if let Some(slice) = self.slice {
            argv.push(format!("--slice={slice}").into());
        }
        for property in [
            "Restart=on-failure".to_string(),
            "RestartSec=30".to_string(),
            "StartLimitIntervalSec=1h".to_string(),
            format!("StartLimitBurst={}", self.attempts.saturating_add(1)),
            "TimeoutStopSec=60".to_string(),
        ]
        .into_iter()
        .chain(self.oom.iter().cloned())
        {
            argv.push("-p".into());
            argv.push(property.into());
        }
        for (name, value) in self.env {
            let mut arg = OsString::from(format!("--setenv={name}"));
            if !by_name {
                arg.push("=");
                arg.push(value);
            }
            argv.push(arg);
        }
        if verbatim {
            argv.push("--expand-environment=no".into());
        }
        let mut working_directory = OsString::from("--working-directory=");
        working_directory.push(self.spec_dir);
        argv.push(working_directory);
        argv.push("--".into());
        let command = [
            self.exe.as_os_str(),
            OsStr::new("exp"),
            OsStr::new("trial"),
            OsStr::new("run"),
            OsStr::new(self.exp),
            OsStr::new(self.trial_id),
        ];
        for arg in command {
            argv.push(if verbatim {
                arg.to_owned()
            } else {
                escape_dollars(&arg.to_string_lossy()).into()
            });
        }
        argv
    }
}

#[cfg(target_os = "linux")]
/// The variables of `vars` a driver gets, in [`FORWARDED`] order and then the
/// `BLUT_CACHE_*` and `LAMU_CACHE_*` names sorted.
fn forwarded_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(String, OsString)> {
    let mut named: Vec<Option<OsString>> = vec![None; FORWARDED.len()];
    let mut caches: Vec<(String, OsString)> = Vec::new();
    for (name, value) in vars {
        let Some(name) = name.to_str() else { continue };
        if !may_forward(name) {
            continue;
        }
        if let Some(i) = FORWARDED.iter().position(|known| *known == name) {
            named[i] = Some(value);
        } else if FORWARDED_PREFIXES.iter().any(|p| name.starts_with(p)) {
            caches.push((name.to_string(), value));
        }
    }
    caches.sort();
    FORWARDED
        .iter()
        .zip(named)
        .filter_map(|(name, value)| Some(((*name).to_string(), value?)))
        .chain(caches)
        .collect()
}

#[cfg(target_os = "linux")]
/// Whether `name` may reach a driver at all.
fn may_forward(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    !NEVER_FORWARDED.contains(&upper.as_str())
        && !SECRET_ENDINGS.iter().any(|end| upper.ends_with(end))
}

/// Refuse an id that would not survive as one argument.
fn check_id(what: &str, id: &str) -> anyhow::Result<()> {
    if id.is_empty() || id.starts_with('-') || id.chars().any(char::is_control) {
        bail!("{what} id {id:?} cannot name a driver unit");
    }
    Ok(())
}

#[cfg(target_os = "linux")]
/// Whether `unit` (without `.service`) is active, activating (between
/// restarts too), reloading or deactivating.
fn unit_is_live(unit: &str) -> anyhow::Result<bool> {
    let mut cmd = crate::jobs::systemctl_command();
    cmd.args(["--user", "show", "--property=ActiveState", "--value"])
        .arg(format!("{unit}.service"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let out = match run_bounded(cmd) {
        Ok(out) => out,
        // No systemctl: nothing can be live, and systemd-run says the rest.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e).context("systemctl --user show"),
    };
    let state = String::from_utf8_lossy(&out.stdout);
    Ok(matches!(
        state.trim(),
        "active" | "activating" | "reloading" | "deactivating" | "refreshing"
    ))
}

#[cfg(target_os = "linux")]
/// `$BLUT_SYSTEMD_RUN` when set and not empty, else `systemd-run`.
fn systemd_run_program() -> OsString {
    std::env::var_os(SYSTEMD_RUN_ENV)
        .filter(|program| !program.is_empty())
        .unwrap_or_else(|| "systemd-run".into())
}

#[cfg(target_os = "linux")]
/// The release of `program` (`systemd 256 (256.1-1-arch)` → 256), `None`
/// when it cannot be run or read. Not cached: the program may change.
fn systemd_run_version_of(program: &OsStr) -> Option<u32> {
    let mut cmd = std::process::Command::new(program);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let out = run_bounded(cmd).ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut words = text.lines().next()?.split_whitespace();
    (words.next()? == "systemd").then_some(())?;
    words.next()?.parse().ok()
}

fn sha256_hex(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Run `cmd` to its end, killing it after [`COMMAND_WAIT`].
fn run_bounded(mut cmd: std::process::Command) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    fn drain(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        })
    }
    let mut child = cmd.spawn()?;
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());
    let deadline = std::time::Instant::now() + COMMAND_WAIT;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("no answer within {}s", COMMAND_WAIT.as_secs()),
            ));
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    Ok(std::process::Output {
        status,
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_names_are_sanitised_capped_and_distinct() {
        let plain = driver_unit_name("digits", "t-0001_a");
        assert!(plain.starts_with(UNIT_PREFIX), "{plain}");
        assert!(plain.ends_with("-t-0001_a"), "{plain}");
        assert_eq!(plain, driver_unit_name("digits", "t-0001_a"));

        let odd = driver_unit_name("digits", "a/b c");
        let other = driver_unit_name("digits", "a.b_c");
        assert!(odd.contains("-a_b_c-"), "{odd}");
        assert_ne!(odd, other, "sanitised ids keep distinct names");
        assert!(
            odd.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "{odd}"
        );

        let long = "x".repeat(500);
        let capped = driver_unit_name("digits", &long);
        assert!(capped.len() <= UNIT_PREFIX.len() + 8 + 1 + TRIAL_PART_MAX + 9);
        assert_ne!(capped, driver_unit_name("digits", &"x".repeat(501)));
        assert_ne!(
            driver_unit_name("a", "t"),
            driver_unit_name("b", "t"),
            "the experiment is part of the name"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn credentials_and_parent_markers_are_never_forwarded() {
        let vars = [
            ("HOME", "/h"),
            ("BLUT_PARENT_LEASE", "lease"),
            ("BLUT_PARENT_JOB", "job"),
            ("HF_TOKEN", "t"),
            ("AWS_SECRET", "s"),
            ("LAMU_CACHE_KEY", "k"),
            ("LAMU_CACHE_DIR", "/c"),
            ("BLUT_CACHE_DIR", "/c2"),
            ("BLUT_CACHE_KEY", "k"),
            ("BLUT_TRAIN_JOBS_DIR", "/j"),
            ("PATH", "/bin"),
            ("UNRELATED", "u"),
        ]
        .map(|(n, v)| (OsString::from(n), OsString::from(v)));
        let names: Vec<String> = forwarded_env(vars.into_iter())
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(
            names,
            [
                "PATH",
                "HOME",
                "BLUT_TRAIN_JOBS_DIR",
                "BLUT_CACHE_DIR",
                "LAMU_CACHE_DIR"
            ]
        );
    }
}
