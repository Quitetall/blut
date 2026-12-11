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
//! `-p CPUWeight=` and `-p IOWeight=`. systemd enforces them; BLUT writes no
//! cgroup files. `systemd_run_argv` builds the whole command line.

use std::ffi::OsString;
use std::path::Path;
use std::sync::OnceLock;

use super::memsize::{parse_memory_peak_line, parse_unit_result_oom, resolve_mem_knob};
use super::{Availability, CapSpec, Containment, PeakSource, TeardownHandle, WrappedRun};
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
/// A `systemd-run --user` service starts from the user manager's minimal
/// environment, not the caller's; every other backend's child inherits the
/// caller's. Passing the caller's environment explicitly makes a
/// systemd-contained stage see what a directly spawned one would. Skipped:
/// variables that are not valid UTF-8, whose name is not a portable shell
/// identifier (exported shell functions such as `BASH_FUNC_x%%`), whose
/// value holds a control character other than tab or newline (systemd refuses
/// the assignment), and the ones systemd manages ([`NOT_FORWARDED`]).
pub(crate) fn inherited_env(extra: &[(String, String)]) -> Vec<(String, String)> {
    let valid_name = |k: &str| {
        let mut chars = k.chars();
        chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let valid_value = |v: &str| !v.chars().any(|c| c.is_control() && c != '\t' && c != '\n');
    let mut out: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(k, v)| {
            valid_name(k)
                && valid_value(v)
                && !NOT_FORWARDED.contains(&k.as_str())
                && !extra.iter().any(|(e, _)| e == k)
        })
        .collect();
    out.sort();
    out.extend(extra.iter().cloned());
    out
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
        if program.as_os_str().is_empty() {
            return Err(TrainError::other("systemd wrap: empty program"));
        }
        check_unit_caps(caps)?;
        // Resolve each cgroup knob: TYPED bytes (wins) → env → default. The
        // typed field is the load-bearing transport — it MUST NOT travel via
        // the child env (`--setenv`, dead for the `-p MemoryMax=` param).
        let mem_max = resolve_mem_knob(caps.mem_max, "MEMMAX", "44G");
        let mem_high = resolve_mem_knob(caps.mem_high, "MEMHIGH", "40G");
        // A SMALL swap ceiling (default 2G) so a residual overshoot OOM-kills
        // the UNIT fast instead of thrashing host swap.
        let swap_max = resolve_mem_knob(caps.swap_max, "SWAPMAX", "2G");
        // PATH + HOME are forwarded too: the --user manager's environment is
        // minimal otherwise.
        let home_and_path: Vec<(&str, String)> = ["PATH", "HOME"]
            .into_iter()
            .filter_map(|key| Some((key, std::env::var(key).ok()?)))
            .collect();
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
            env_by_name,
            verbatim: expansion_can_be_disabled(),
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
    /// Whether `--setenv=NAME` imports the value from the client's
    /// environment ([`imports_env_by_name`]).
    pub(crate) env_by_name: bool,
    /// Whether `--expand-environment=no` is available
    /// ([`EXPAND_ENVIRONMENT_SINCE`]).
    pub(crate) verbatim: bool,
    /// The program the service runs.
    pub(crate) program: &'a Path,
    /// The program's arguments.
    pub(crate) args: &'a [String],
}

/// The `systemd-run` arguments (after the program name) for `run`.
///
/// The unit is a transient `.service`, the form `jobs::live_systemd_units`
/// queries. `--slice=` and the `CPUQuota=`, `CPUWeight=` and `IOWeight=`
/// properties appear only when `run.caps` sets them, so a run without them
/// gets exactly the arguments it got before they existed. The caller checks
/// `run.caps` with [`check_unit_caps`] first.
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
    if let Some(weight) = run.caps.cpu_weight {
        properties.push(format!("CPUWeight={weight}"));
    }
    if let Some(weight) = run.caps.io_weight {
        properties.push(format!("IOWeight={weight}"));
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

/// The largest weight systemd accepts for `CPUWeight=` and `IOWeight=`.
const MAX_UNIT_WEIGHT: u64 = 10_000;

/// Refuse caps that systemd would reject or misread: a slice that is not a
/// slice unit name ([`valid_slice_name`]), a CPU or IO weight outside
/// 1..=10000, or a 0 % CPU quota.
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
    if caps.cpu_quota_pct == Some(0) {
        return Err(TrainError::other(
            "systemd containment: CPUQuota=0% would never let the unit run; \
             leave the quota unset for none",
        ));
    }
    Ok(())
}

/// Whether `--slice=` takes `name` as one slice unit: `[A-Za-z0-9_.:-]+`
/// ending in `.slice`, with something before the suffix, at most 255 bytes
/// (systemd's unit-name limit). A `-` separates the levels of a slice
/// hierarchy: `blut-test.slice` sits under `blut.slice`.
pub(crate) fn valid_slice_name(name: &str) -> bool {
    name.len() <= 255
        && name
            .strip_suffix(".slice")
            .is_some_and(|stem| !stem.is_empty())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// `systemd_run_argv` for a fixed run: unit `blut-job-stage-7-1` in
    /// `/tmp/job`, described, 8G/40G/2G memory, PATH and HOME plus two
    /// invocation variables, `python3 train.py a$b`.
    fn golden_argv(caps: &CapSpec, env_by_name: bool, verbatim: bool) -> Vec<String> {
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
            env_by_name,
            verbatim,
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
            SystemdCgroup.wrap_command(
                Path::new("sleep"),
                &["1".into()],
                Path::new("/tmp/job"),
                &[],
                "blut-job-stage",
                &caps,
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
    fn wrap_shapes_systemd_run_argv() {
        let be = SystemdCgroup;
        let caps = CapSpec {
            mem_max: Some(8 * 1024 * 1024 * 1024),
            mem_high: None,
            swap_max: None,
            ..Default::default()
        };
        let wr = be
            .wrap_command(
                &PathBuf::from("python3"),
                &["train.py".into(), "--epochs".into(), "5".into()],
                &PathBuf::from("/tmp/job"),
                &[("PYTHONPATH".into(), "/x".into())],
                "blut-job-stage",
                &caps,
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
            .wrap_described(
                &PathBuf::from("sleep"),
                &["--description=not-an-option".into()],
                &PathBuf::from("/tmp/job"),
                &[],
                "blut-job-stage",
                &CapSpec::default(),
                Some("blut job 20261030-000000-000000001"),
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
}
