// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue prune-jobs` (S5-retention, docs/HOST_SCHEDULING.md) through
//! the public CLI, in a child process (this test binary re-executed) whose
//! output is read, and the contrib units that run it.
//!
//! Each case builds a host in a temp dir: job directories under a temp
//! `LAMU_TRAIN_JOBS_DIR`, a `systemctl` shim that answers `show` from files
//! and logs every call, and every state directory pinned into the temp dir.
//! Linux only: the shim is a shell script, and driver liveness, the ledger
//! and the prune lock rest on /proc and flock.
#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use blut::framework::cookbook::Registry;
use serde_json::Value;

const CHILD_ARGS_ENV: &str = "BLUT_PRUNE_JOBS_TEST_CLI_ARGS";
const BEGIN: &str = "PRUNE-JOBS-CLI-BEGIN";
const END: &str = "PRUNE-JOBS-CLI-END";
const BOOT: &str = "prune-jobs-boot";
const HOUR: u64 = 3600;
const DAY: u64 = 86_400;

/// Answers `systemctl --user show [--property=..] [--] UNIT...` from
/// `$ROOT/units/<unit>` (`LoadState=not-found` without a file). Any other
/// verb fails. Every call is logged.
const SYSTEMCTL_SHIM: &str = r#"#!/bin/bash
export PATH=/usr/bin:/bin
root='@ROOT@'
printf '%s\n' "$*" >> "$root/systemctl.log"
verb=""
units=()
after=0
for a in "$@"; do
  if [ "$after" = 1 ]; then units+=("$a"); continue; fi
  case "$a" in
    --) after=1 ;;
    -*) ;;
    *) if [ -z "$verb" ]; then verb=$a; else units+=("$a"); fi ;;
  esac
done
if [ "$verb" != show ]; then echo "shim: unexpected verb '$verb'" >&2; exit 1; fi
first=1
for u in "${units[@]}"; do
  [ "$first" = 1 ] || echo
  first=0
  f="$root/units/$u"
  if [ -f "$f" ]; then cat "$f"; else printf 'Id=%s\nLoadState=not-found\nActiveState=inactive\n' "$u"; fi
done
"#;

/// A host in a temp dir.
struct Host {
    dir: tempfile::TempDir,
}

/// What a child run printed.
struct Out {
    code: i32,
    body: String,
    stderr: String,
}

impl Out {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("not JSON: {e}\n{}\n{}", self.body, self.stderr))
    }
}

/// The ids under `key` (`pruned` or `kept`) of a `--json` report.
fn ids(report: &Value, key: &str) -> Vec<String> {
    report[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} in {report:#}"))
        .iter()
        .map(|entry| entry["job_id"].as_str().unwrap().to_string())
        .collect()
}

fn set(ids: &[&str]) -> BTreeSet<String> {
    ids.iter().map(|id| id.to_string()).collect()
}

/// The start time of this process, as a driver record names it.
fn own_start_time() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let after_comm = stat.rsplit_once(')').unwrap().1;
    after_comm
        .split_whitespace()
        .nth(19)
        .unwrap()
        .parse()
        .unwrap()
}

impl Host {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for sub in ["bin", "home", "jobs", "data", "units"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        let shim = root.join("systemctl");
        std::fs::write(
            &shim,
            SYSTEMCTL_SHIM.replace("@ROOT@", &root.display().to_string()),
        )
        .unwrap();
        std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
        Self { dir }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn jobs(&self) -> PathBuf {
        self.root().join("jobs")
    }

    fn admission(&self) -> PathBuf {
        self.root().join("admission")
    }

    /// A job directory as a shimmed build leaves it: `launch.json` (with
    /// `retain_secs` when `retain` is given), a status stream, a stage log,
    /// and `state` written `ago` before now.
    fn job(&self, id: &str, retain: Option<u64>, state: Option<&str>, ago: Duration) -> PathBuf {
        let dir = self.jobs().join(id);
        std::fs::create_dir_all(dir.join("stages").join("0")).unwrap();
        let mut launch = serde_json::json!({
            "schema": "blut.launch/v1",
            "class": "ci",
            "code_identity": "00",
            "host": "test-host",
        });
        if let Some(retain) = retain {
            launch["retain_secs"] = retain.into();
        }
        std::fs::write(dir.join("launch.json"), launch.to_string()).unwrap();
        std::fs::write(dir.join("status.jsonl"), "{\"type\":\"started\"}\n").unwrap();
        std::fs::write(dir.join("stages/0/stdout.log"), "y".repeat(4096)).unwrap();
        if let Some(state) = state {
            let path = dir.join("state");
            std::fs::write(&path, state).unwrap();
            File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(SystemTime::now() - ago)
                .unwrap();
        }
        dir
    }

    /// A unit the shim reports, `ActiveState=state`, for job `job`.
    fn unit(&self, job: &str, unit: &str, state: &str) {
        std::fs::write(
            self.jobs().join(job).join("systemd_units"),
            format!("{unit}\n"),
        )
        .unwrap();
        std::fs::write(
            self.root().join("units").join(format!("{unit}.service")),
            format!("Id={unit}.service\nActiveState={state}\nDescription=blut job {job}\n"),
        )
        .unwrap();
    }

    /// A lease in the host ledger naming `job`.
    fn lease(&self, job: &str, stem: &str) -> PathBuf {
        let leases = self.admission().join("leases");
        std::fs::create_dir_all(&leases).unwrap();
        let lease = serde_json::json!({
            "schema": "blut.ledger.lease/v1",
            "job_id": job,
            "node_idx": 0,
            "stage": "command",
            "class": "ci",
            "needs": {"cpu_millis": 1000},
            "enqueued_ms": 1_796_119_501_000u64,
            "pid": 4243,
            "boot_id": BOOT,
            "host": "test-host",
            "lease_id": stem,
            "admitted_ms": 1_796_119_501_500u64,
        });
        std::fs::write(leases.join(format!("{stem}.json")), lease.to_string()).unwrap();
        leases.join(format!("{stem}.lock"))
    }

    fn command(&self, args: &[&str]) -> std::process::Command {
        let root = self.root();
        let mut argv = vec!["queue", "prune-jobs"];
        argv.extend_from_slice(args);
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
            .env("PATH", root.join("bin"))
            .env("HOME", root.join("home"))
            .env("BLUT_SYSTEMCTL", root.join("systemctl"))
            .env("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"))
            .env("BLUT_BROKER_CONFIG", root.join("broker.toml"))
            .env("BLUT_ADMISSION_DIR", self.admission())
            .env("BLUT_REGISTRY_DB", root.join("registry.db"))
            .env("BLUT_EXP_STATE_DIR", root.join("exp-state"))
            .env("BLUT_EXP_DIR", root.join("exp"))
            .env("BLUT_BOOT_ID", BOOT)
            .env("LAMU_TRAIN_JOBS_DIR", self.jobs())
            .env("LAMU_TRAIN_DATA_DIR", root.join("data"))
            .env("XDG_CONFIG_HOME", root.join("xdg-config"))
            .env("XDG_DATA_HOME", root.join("xdg-data"))
            .env("XDG_STATE_HOME", root.join("xdg-state"))
            .env("XDG_CACHE_HOME", root.join("xdg-cache"))
            .env("XDG_RUNTIME_DIR", root.join("xdg-runtime"))
            .env_remove("BLUT_CGROUP_ROOT")
            .env_remove("BLUT_PROC_PRESSURE")
            .env_remove("BLUT_LOGINCTL")
            .env_remove("BLUT_AUTO_REBUILD")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        cmd
    }

    fn read(&self, out: std::process::Output) -> Out {
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let body = stdout
            .split_once(&format!("\n{BEGIN}\n"))
            .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
            .map(|(body, _)| body.to_string())
            .unwrap_or_else(|| {
                panic!(
                    "no CLI output between the markers:\n{stdout}\n{}",
                    String::from_utf8_lossy(&out.stderr)
                )
            });
        Out {
            code: out.status.code().unwrap_or(-1),
            body,
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// `blut queue prune-jobs <args>` in a child process.
    fn prune(&self, args: &[&str]) -> Out {
        self.read(self.command(args).output().unwrap())
    }

    /// Every line of the prune log.
    fn log_lines(&self) -> Vec<Value> {
        std::fs::read_to_string(self.admission().join("prune-jobs.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    /// Every `systemctl` call so far.
    fn systemctl_calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.root().join("systemctl.log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    /// Every file under the root with its length and modification time.
    fn tree(&self) -> BTreeMap<PathBuf, (u64, SystemTime)> {
        fn walk(dir: &Path, out: &mut BTreeMap<PathBuf, (u64, SystemTime)>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let meta = std::fs::symlink_metadata(entry.path()).unwrap();
                out.insert(entry.path(), (meta.len(), meta.modified().unwrap()));
                if meta.is_dir() {
                    walk(&entry.path(), out);
                }
            }
        }
        let mut out = BTreeMap::new();
        walk(self.root(), &mut out);
        out
    }
}

/// Run the CLI with the arguments in `CHILD_ARGS_ENV`, between two marker
/// lines, and exit with its exit code. A no-op in a normal test run.
#[test]
fn cli_child() {
    use std::io::Write;
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let argv: Vec<String> = std::iter::once("blut".to_string()).chain(args).collect();
    println!("\n{BEGIN}");
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Registry::new(), argv));
    println!("{END}");
    std::io::stdout().flush().unwrap();
    if let Err(error) = &result {
        eprintln!("child error: {error:#}");
    }
    std::process::exit(result.as_ref().err().map_or(0, blut::cli::exit_code_of));
}

#[test]
fn only_retained_terminal_jobs_past_their_retention_with_nothing_live_are_removed() {
    let host = Host::new();
    let old = Duration::from_secs(3 * DAY);
    // Removed.
    host.job("expired-done", Some(2 * DAY), Some("done"), old);
    host.job("expired-failed", Some(2 * DAY), Some("failed"), old);
    host.job(
        "expired-cancelled",
        Some(HOUR),
        Some("cancelled"),
        Duration::from_secs(2 * HOUR),
    );
    let stale = host.job("stale-driver", Some(DAY), Some("done"), old);
    // This process's pid with another start time: the pid was reused.
    std::fs::write(
        stale.join("driver"),
        format!("{} 1 boot={BOOT}", std::process::id()),
    )
    .unwrap();
    host.job("gone-unit", Some(DAY), Some("done"), old);
    host.unit("gone-unit", "blut-gone-1-0", "inactive");
    host.job("dead-lease", Some(DAY), Some("done"), old);
    host.lease("dead-lease", "1796119501500-9999-0");
    // An earlier run stopped part-way: launch.json and the state are gone,
    // its marker is left.
    let interrupted = host.job("interrupted", None, None, old);
    std::fs::remove_file(interrupted.join("launch.json")).unwrap();
    let marker = serde_json::json!({
        "event": "prune",
        "at_unix": 1_796_000_000,
        "jobs_dir": host.jobs(),
        "job_id": "interrupted",
        "state": "failed",
        "ended_unix": 1_795_000_000,
        "retain_secs": DAY,
        "bytes": 8192,
    });
    std::fs::write(interrupted.join(".pruning"), marker.to_string()).unwrap();
    // A marker that is not a record of its own job is ignored.
    let foreign = host.job("foreign-marker", None, Some("done"), old);
    std::fs::write(foreign.join(".pruning"), "{}").unwrap();
    // Kept.
    host.job(
        "young",
        Some(2 * DAY),
        Some("done"),
        Duration::from_secs(HOUR),
    );
    host.job("running", Some(1), Some("running"), old);
    host.job("no-state", Some(1), None, old);
    host.job("paused", Some(1), Some("done"), old);
    std::fs::create_dir_all(host.admission().join("pause").join("paused")).unwrap();
    std::fs::write(host.admission().join("pause/paused/0.json"), "{}").unwrap();
    let live = host.job("live-driver", Some(1), Some("done"), old);
    std::fs::write(
        live.join("driver"),
        format!("{} {} boot={BOOT}", std::process::id(), own_start_time()),
    )
    .unwrap();
    host.job("live-unit", Some(1), Some("done"), old);
    host.unit("live-unit", "blut-live-1-0", "active");
    host.job("leased", Some(1), Some("done"), old);
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(host.lease("leased", "1796119501500-4243-0"))
        .unwrap();
    lock.try_lock().expect("the lease lock is free");
    // Never looked at: launched without --retain, or before launch.json.
    host.job(
        "no-retain",
        None,
        Some("done"),
        Duration::from_secs(30 * DAY),
    );
    let no_launch = host.job("no-launch", Some(1), Some("done"), old);
    std::fs::remove_file(no_launch.join("launch.json")).unwrap();
    std::fs::write(host.jobs().join("stray-file"), "not a job").unwrap();

    let out = host.prune(&["--json"]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let report = out.json();
    assert_eq!(report["schema"], "blut.queue-prune-jobs/v1");
    assert_eq!(report["dry_run"], false);
    assert_eq!(report["busy"], false);
    let removed = set(&[
        "expired-done",
        "expired-failed",
        "expired-cancelled",
        "stale-driver",
        "gone-unit",
        "dead-lease",
        "interrupted",
    ]);
    let pruned = ids(&report, "pruned");
    assert_eq!(pruned.iter().cloned().collect::<BTreeSet<_>>(), removed);
    assert_eq!(pruned.len(), removed.len(), "each once: {pruned:?}");
    assert_eq!(
        pruned[0], "interrupted",
        "an interrupted removal goes first"
    );
    assert_eq!(report["pruned"][0]["resumed"], true);
    assert_eq!(report["pruned"][0]["state"], "failed", "from the marker");
    let kept: BTreeMap<String, String> = report["kept"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| {
            (
                k["job_id"].as_str().unwrap().to_string(),
                k["reason"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let expected: BTreeMap<String, String> = [
        ("young", "young"),
        ("running", "not_terminal"),
        ("no-state", "not_terminal"),
        ("paused", "paused"),
        ("live-driver", "live_driver"),
        ("live-unit", "live_units"),
        ("leased", "ledger"),
    ]
    .into_iter()
    .map(|(id, why)| (id.to_string(), why.to_string()))
    .collect();
    assert_eq!(kept, expected, "{:#}", report["kept"]);
    assert_eq!(report["not_retained"], 3);
    assert_eq!(report["deferred"], 0);

    for id in &removed {
        assert!(!host.jobs().join(id).exists(), "{id} removed");
    }
    for id in
        expected
            .keys()
            .map(String::as_str)
            .chain(["no-retain", "no-launch", "foreign-marker"])
    {
        let dir = host.jobs().join(id);
        assert!(dir.join("stages/0/stdout.log").is_file(), "{id} untouched");
    }
    assert!(host.jobs().join("stray-file").is_file());

    // One `prune` record per removed directory.
    let logged: Vec<String> = host
        .log_lines()
        .iter()
        .map(|line| {
            assert_eq!(line["event"], "prune");
            line["job_id"].as_str().unwrap().to_string()
        })
        .collect();
    assert_eq!(logged.len(), removed.len(), "{logged:?}");
    assert_eq!(logged.into_iter().collect::<BTreeSet<_>>(), removed);

    // The unit checks only ever asked.
    let calls = host.systemctl_calls();
    assert!(!calls.is_empty(), "the recorded units were looked up");
    assert!(
        calls.iter().all(|call| call.starts_with("--user show ")),
        "{calls:?}"
    );

    // A second run finds nothing more to do while the lease lives; once its
    // process is gone, the job goes too.
    let again = host.prune(&["--json"]).json();
    assert!(ids(&again, "pruned").is_empty(), "{again:#}");
    assert_eq!(host.log_lines().len(), removed.len());
    drop(lock);
    let after = host.prune(&["--json"]).json();
    assert_eq!(ids(&after, "pruned"), ["leased"], "{after:#}");
    assert_eq!(host.log_lines().len(), removed.len() + 1);
}

#[test]
fn a_dry_run_removes_and_writes_nothing_and_lists_what_it_would_remove() {
    let host = Host::new();
    let old = Duration::from_secs(3 * DAY);
    host.job("expired", Some(DAY), Some("done"), old);
    host.job("also-expired", Some(DAY), Some("failed"), old);
    host.job("young", Some(DAY), Some("done"), Duration::from_secs(HOUR));
    host.job("no-retain", None, Some("done"), old);
    let before = host.tree();

    let out = host.prune(&["--dry-run", "--json"]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let report = out.json();
    assert_eq!(report["dry_run"], true);
    assert_eq!(
        ids(&report, "pruned").into_iter().collect::<BTreeSet<_>>(),
        set(&["expired", "also-expired"])
    );
    assert_eq!(ids(&report, "kept"), ["young"]);
    assert_eq!(host.tree(), before, "a dry run writes nothing");

    let out = host.prune(&["--dry-run"]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let lines: Vec<&str> = out.body.lines().collect();
    assert_eq!(lines.len(), 3, "{}", out.body);
    assert!(lines[0].starts_with("would prune ") && lines[1].starts_with("would prune "));
    assert!(
        lines
            .iter()
            .any(|l| l.starts_with("would prune expired done ended="))
    );
    assert!(
        lines[2].starts_with("would prune 2 job dir(s), "),
        "{}",
        out.body
    );
    assert_eq!(host.tree(), before, "a dry run writes nothing");
}

#[test]
fn the_text_output_has_one_prune_line_per_removed_directory() {
    let host = Host::new();
    let old = Duration::from_secs(3 * DAY);
    host.job("a", Some(DAY), Some("done"), old);
    host.job("b", Some(DAY), Some("cancelled"), old);
    host.job("c", Some(DAY), Some("done"), Duration::from_secs(HOUR));
    let out = host.prune(&[]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let prunes: Vec<&str> = out
        .body
        .lines()
        .filter(|line| line.starts_with("prune "))
        .collect();
    assert_eq!(prunes.len(), 2, "{}", out.body);
    assert!(prunes[0].starts_with("prune a done ended="), "{}", out.body);
    assert!(
        prunes[1].starts_with("prune b cancelled ended="),
        "{}",
        out.body
    );
    assert!(
        prunes
            .iter()
            .all(|line| line.contains(" retain=86400s bytes="))
    );
    assert!(
        out.body
            .ends_with("; kept 1 retained; 0 without --retain\n"),
        "{}",
        out.body
    );
    assert!(host.jobs().join("c").is_dir());
}

#[test]
fn two_concurrent_runs_remove_each_directory_once() {
    let host = Host::new();
    let old = Duration::from_secs(3 * DAY);
    let all: BTreeSet<String> = (0..40).map(|i| format!("job-{i:02}")).collect();
    for id in &all {
        host.job(id, Some(DAY), Some("done"), old);
    }
    let first = host.command(&["--json"]).spawn().unwrap();
    let second = host.command(&["--json"]).spawn().unwrap();
    let reports = [first, second].map(|child| {
        let out = host.read(child.wait_with_output().unwrap());
        assert_eq!(out.code, 0, "{}", out.stderr);
        out.json()
    });
    let mut pruned: Vec<String> = Vec::new();
    for report in &reports {
        if report["busy"] == true {
            assert!(ids(report, "pruned").is_empty(), "{report:#}");
        }
        pruned.extend(ids(report, "pruned"));
    }
    assert_eq!(pruned.len(), all.len(), "each once: {pruned:?}");
    assert_eq!(pruned.into_iter().collect::<BTreeSet<_>>(), all);
    let logged: Vec<String> = host
        .log_lines()
        .iter()
        .map(|line| line["job_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(logged.len(), all.len(), "{logged:?}");
    assert_eq!(logged.into_iter().collect::<BTreeSet<_>>(), all);
    assert_eq!(std::fs::read_dir(host.jobs()).unwrap().count(), 0);
}

#[test]
fn a_run_removes_at_most_500_directories() {
    let host = Host::new();
    let old = Duration::from_secs(3 * DAY);
    for i in 0..502 {
        host.job(&format!("job-{i:03}"), Some(DAY), Some("done"), old);
    }
    let first = host.prune(&["--json"]).json();
    assert_eq!(ids(&first, "pruned").len(), 500);
    assert_eq!(first["deferred"], 2);
    let second = host.prune(&["--json"]).json();
    assert_eq!(ids(&second, "pruned").len(), 2);
    assert_eq!(second["deferred"], 0);
    assert_eq!(std::fs::read_dir(host.jobs()).unwrap().count(), 0);
    assert_eq!(host.log_lines().len(), 502);
}

const SERVICE_GOLDEN: &str = "\
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# Removes the job directories of jobs launched with --retain once they have
# been finished that long (docs/HOST_SCHEDULING.md, S5-retention). Jobs
# launched without --retain are never touched. Started by
# blut-prune-jobs.timer; it has no [Install] section of its own.
#
# Install (H2): copy this file and blut-prune-jobs.timer into
# ~/.config/systemd/user/. Installing enables nothing. The owner enables the
# timer: systemctl --user daemon-reload && systemctl --user enable --now blut-prune-jobs.timer

[Unit]
Description=blut: prune retained job directories

[Service]
Type=oneshot
ExecStart=%h/.local/bin/blut queue prune-jobs
Nice=19
IOSchedulingClass=idle
";

const TIMER_GOLDEN: &str = "\
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Brian Lam
#
# Runs blut-prune-jobs.service every 6 hours (docs/HOST_SCHEDULING.md,
# S5-retention). Installing it enables nothing; the owner enables it:
# systemctl --user enable --now blut-prune-jobs.timer

[Unit]
Description=blut: prune retained job directories every 6 hours

[Timer]
OnBootSec=15min
OnUnitActiveSec=6h
RandomizedDelaySec=10min
Unit=blut-prune-jobs.service

[Install]
WantedBy=timers.target
";

/// The unit's directives (`Key=Value` lines outside comments) by section.
fn directives(unit: &str) -> Vec<(String, String)> {
    let mut section = String::new();
    let mut out = Vec::new();
    for line in unit.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            section = name.to_string();
            continue;
        }
        out.push((section.clone(), line.to_string()));
    }
    out
}

#[test]
fn the_contrib_units_match_their_goldens_and_installing_them_enables_nothing() {
    let units = Path::new(env!("CARGO_MANIFEST_DIR")).join("contrib/systemd");
    let service = std::fs::read_to_string(units.join("blut-prune-jobs.service")).unwrap();
    let timer = std::fs::read_to_string(units.join("blut-prune-jobs.timer")).unwrap();
    assert_eq!(service, SERVICE_GOLDEN);
    assert_eq!(timer, TIMER_GOLDEN);

    // The service is a oneshot of the real run, wanted by nothing: enabling
    // it, let alone installing it, starts nothing.
    let service = directives(&service);
    assert!(service.iter().all(|(section, _)| section != "Install"));
    assert!(service.contains(&("Service".into(), "Type=oneshot".into())));
    assert!(service.contains(&(
        "Service".into(),
        "ExecStart=%h/.local/bin/blut queue prune-jobs".into()
    )));
    // The timer runs it every 6 h, and only once the owner enables it: its
    // one install target is timers.target, never default.target.
    let timer = directives(&timer);
    assert!(timer.contains(&("Timer".into(), "OnUnitActiveSec=6h".into())));
    assert!(timer.contains(&("Timer".into(), "Unit=blut-prune-jobs.service".into())));
    let install: Vec<&String> = timer
        .iter()
        .filter(|(section, _)| section == "Install")
        .map(|(_, line)| line)
        .collect();
    assert_eq!(install, ["WantedBy=timers.target"]);
    assert!(
        timer
            .iter()
            .chain(&service)
            .all(|(_, line)| !line.contains("default.target") && !line.starts_with("Also=")),
    );
}
