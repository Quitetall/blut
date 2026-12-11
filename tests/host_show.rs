// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host show` (S1b-host-show, docs/HOST_SCHEDULING.md) through the
//! public CLI, in a child process (this test binary re-executed) whose output
//! is read.
//!
//! Each case builds a host in a temp dir from tests/fixtures/host: a
//! `systemctl` shim answering `show` from fixture files (the measured state
//! of the owner's desktop on 2026-12-10) and logging every call, a sysfs tree
//! for `$BLUT_SYSFS_ROOT`, a `systemd-run` on `PATH` that prints `systemd
//! 262`, and every state directory pinned into the temp dir. Linux only: the
//! shims are shell scripts and the ledger's liveness is a flock.
#![cfg(target_os = "linux")]

use std::fs::File;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use blut::framework::cookbook::Registry;
use serde_json::Value;
use sha2::{Digest, Sha256};

const CHILD_ARGS_ENV: &str = "BLUT_HOST_SHOW_TEST_CLI_ARGS";
const BEGIN: &str = "HOST-SHOW-CLI-BEGIN";
const END: &str = "HOST-SHOW-CLI-END";
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/host");

/// `blut host show --json` of the measured host, with the temp dir as `$ROOT`.
const MEASURED_GOLDEN: &str = include_str!("fixtures/host/measured.json");
/// The sha256 of [`MEASURED_GOLDEN`]: the golden cannot change unnoticed.
const MEASURED_GOLDEN_SHA256: &str =
    "15f63df2f740ffaa9ea08ec1200b56b5204499d4843e51ebafa1235cea3caf3f";

/// Answers `systemctl [--user] show [--property=..] [-- UNIT|PATTERN...]` from
/// `$ROOT/units/<user|system>/`: a unit's own file, `_glob<suffix>` for a
/// pattern `*<suffix>`, `_manager` without units, and `LoadState=not-found`
/// for a unit without a file. Any other verb fails. Every call is logged.
const SYSTEMCTL_SHIM: &str = r#"#!/bin/bash
export PATH=/usr/bin:/bin
root='@ROOT@'
printf '%s\n' "$*" >> "$root/systemctl.log"
scope=system
if [ "${1:-}" = --user ]; then scope=user; shift; fi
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
dir="$root/units/$scope"
if [ "${#units[@]}" = 0 ]; then cat "$dir/_manager"; exit 0; fi
first=1
for u in "${units[@]}"; do
  case "$u" in
    \**) f="$dir/_glob${u#\*}"; [ -f "$f" ] || continue ;;
    *) f="$dir/$u" ;;
  esac
  [ "$first" = 1 ] || echo
  first=0
  if [ -f "$f" ]; then cat "$f"; else printf 'Id=%s\nLoadState=not-found\nActiveState=inactive\n' "$u"; fi
done
"#;

const SYSTEMD_RUN_SHIM: &str = "#!/bin/sh\n\
[ \"$1\" = --version ] && { echo 'systemd 262 (262.2-1-arch)'; echo '+PAM +AUDIT'; exit 0; }\n\
exit 1\n";

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn write_executable(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A host in a temp dir, as measured, with `broker.toml` from the fixtures.
struct Host {
    dir: tempfile::TempDir,
}

impl Host {
    fn measured() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        copy_tree(&Path::new(FIXTURES).join("systemctl"), &root.join("units"));
        copy_tree(&Path::new(FIXTURES).join("sysfs"), &root.join("sysfs"));
        std::fs::copy(
            Path::new(FIXTURES).join("broker.toml"),
            root.join("broker.toml"),
        )
        .unwrap();
        for sub in ["bin", "home", "cargo/bin", "jobs", "data"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        write_executable(
            &root.join("systemctl"),
            &SYSTEMCTL_SHIM.replace("@ROOT@", &root.display().to_string()),
        );
        write_executable(&root.join("bin").join("systemd-run"), SYSTEMD_RUN_SHIM);
        Self { dir }
    }

    fn root(&self) -> &Path {
        self.dir.path()
    }

    fn broker(&self, text: &str) {
        std::fs::write(self.root().join("broker.toml"), text).unwrap();
    }

    fn manifest_path(&self) -> PathBuf {
        self.root()
            .join("xdg-state")
            .join("blut")
            .join("install-manifest.json")
    }

    /// `blut host show <args>` in a child process.
    fn show(&self, args: &[&str]) -> Shown {
        let root = self.root();
        let mut argv = vec!["host", "show"];
        argv.extend_from_slice(args);
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
            .env("PATH", root.join("bin"))
            .env("HOME", root.join("home"))
            .env("CARGO_HOME", root.join("cargo"))
            .env("BLUT_SYSTEMCTL", root.join("systemctl"))
            .env("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"))
            .env("BLUT_SYSFS_ROOT", root.join("sysfs"))
            .env("BLUT_BROKER_CONFIG", root.join("broker.toml"))
            .env("BLUT_ADMISSION_DIR", root.join("admission"))
            .env("BLUT_REGISTRY_DB", root.join("registry.db"))
            .env("BLUT_EXP_STATE_DIR", root.join("exp-state"))
            .env("BLUT_EXP_DIR", root.join("exp"))
            .env("BLUT_BOOT_ID", "host-show-boot")
            .env("LAMU_TRAIN_JOBS_DIR", root.join("jobs"))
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
            .stdin(std::process::Stdio::null());
        let out = cmd.output().unwrap();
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
        Shown {
            code: out.status.code().unwrap_or(-1),
            body: body.replace(&root.display().to_string(), "$ROOT"),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// Every `systemctl` call so far, one line each.
    fn systemctl_calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.root().join("systemctl.log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    /// Lock each ledger entry's `<stem>.lock`, as the live process that filed
    /// it would: the ledger counts an entry live while its lock is held.
    fn hold_ledger_locks(&self) -> Vec<File> {
        let mut held = Vec::new();
        for sub in ["tickets", "leases"] {
            let Ok(entries) = std::fs::read_dir(self.root().join("admission").join(sub)) else {
                continue;
            };
            for entry in entries {
                let path = entry.unwrap().path();
                if path.extension().is_some_and(|x| x == "json") {
                    let file = File::options()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(false)
                        .open(path.with_extension("lock"))
                        .unwrap();
                    file.try_lock().expect("the entry lock is free");
                    held.push(file);
                }
            }
        }
        held
    }
}

struct Shown {
    code: i32,
    body: String,
    stderr: String,
}

impl Shown {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("not JSON: {e}\n{}\n{}", self.body, self.stderr))
    }
}

/// The findings of `report` with `id`.
fn with_id<'a>(report: &'a Value, id: &str) -> Vec<&'a Value> {
    report["findings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|f| f["id"] == id)
        .collect()
}

/// The one finding of `report` with `id`.
fn one<'a>(report: &'a Value, id: &str) -> &'a Value {
    let found = with_id(report, id);
    assert_eq!(
        found.len(),
        1,
        "one {id} finding in {:#}",
        report["findings"]
    );
    found[0]
}

/// Every call used a read verb: `show` (or `cat`), never anything else.
fn assert_read_only_verbs(calls: &[String]) {
    assert!(!calls.is_empty(), "systemctl was called");
    for call in calls {
        let verb = call
            .split_whitespace()
            .find(|w| !w.starts_with('-'))
            .unwrap_or("");
        assert!(
            matches!(verb, "show" | "cat"),
            "only show and cat verbs, got {call:?}"
        );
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
fn the_measured_host_matches_its_golden() {
    let host = Host::measured();
    let shown = host.show(&["--json"]);
    assert_eq!(
        shown.code, 0,
        "no error on the measured host:\n{}",
        shown.stderr
    );
    let actual = shown.body.clone();
    let golden = MEASURED_GOLDEN.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "the report differs from tests/fixtures/host/measured.json; update it only if \
         the change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
    let sum = faster_hex::hex_string(&Sha256::digest(golden.as_bytes()));
    assert_eq!(sum, MEASURED_GOLDEN_SHA256, "the golden's sha256");

    let report = shown.json();
    assert_eq!(report["schema"], "blut.host/v1");
    assert_eq!(report["systemd_version"], 262);
    let ci = report["slices"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["unit"] == "ci.slice")
        .unwrap();
    assert_eq!(ci["properties"]["CPUWeight"], "20");
    assert_eq!(ci["properties"]["MemoryHigh"], "42949672960", "40G");
    assert_eq!(ci["classes"], serde_json::json!(["batch", "ci"]));

    let low = one(&report, "memory_low.inert");
    assert_eq!(
        low["severity"], "info",
        "no user slice asks for MemoryLow yet"
    );
    assert_eq!(
        low["message"],
        "MemoryLow on user slices has no effect: user.slice, user-1000.slice and \
         user@1000.service have MemoryLow=0"
    );
    let floor = one(&report, "oom.floor");
    assert_eq!(floor["severity"], "info");
    assert!(
        floor["message"]
            .as_str()
            .unwrap()
            .starts_with("user@1000.service OOMScoreAdjust=100"),
        "{floor}"
    );
    assert!(
        with_id(&report, "oom.below_floor").is_empty(),
        "400 and 700 clear 100"
    );
    let oomd = one(&report, "oomd.inactive");
    assert_eq!(
        oomd["severity"], "warn",
        "the slices carry ManagedOOM*=kill"
    );
    assert_eq!(report["oomd"], "inactive");
    let io = one(&report, "io.weight_inert");
    assert_eq!(
        io["message"],
        "IOWeight has no effect on nvme0n1 and nvme1n1: scheduler none and iocost off"
    );
    assert_eq!(report["io"]["cost_qos"], "empty");
    let devices: Vec<&str> = report["io"]["devices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        devices,
        ["nvme0n1", "nvme1n1"],
        "loop and zram are not drives"
    );
    let units: Vec<&str> = report["transient_units"]
        .as_array()
        .unwrap()
        .iter()
        .map(|u| u["unit"].as_str().unwrap())
        .collect();
    assert_eq!(
        units,
        [
            "ci-ext-gate3.service",
            "lq-optimum-cmp.service",
            "hpr-quiet-confirm.service"
        ],
        "running systemd-run units in app.slice, largest first"
    );
    assert!(
        report["findings"]
            .as_array()
            .unwrap()
            .iter()
            .all(|f| f["severity"] != "error")
    );
    assert_read_only_verbs(&host.systemctl_calls());
}

#[test]
fn the_table_shows_the_same_host() {
    let host = Host::measured();
    let shown = host.show(&[]);
    assert_eq!(shown.code, 0, "{}", shown.stderr);
    let table = &shown.body;
    for needle in [
        "systemd 262",
        "ci.slice",
        "batch,ci",
        "40G",
        "user@1000.service",
        "OOMScoreAdjust 100",
        "systemd-oomd: inactive",
        "scheduler none",
        "IOWeight inert",
        "ci-ext-gate3.service",
        "warn   io.weight_inert:",
        "0 errors,",
    ] {
        assert!(table.contains(needle), "{needle:?} in:\n{table}");
    }
    assert_read_only_verbs(&host.systemctl_calls());
}

#[test]
fn a_missing_or_misspelt_mapped_slice_is_an_error_and_exits_1() {
    for (mapping, unit, why) in [
        ("ci = \"ci-typo.slice\"", "ci-typo.slice", "no unit file"),
        (
            "batch = \"gone.slice\"",
            "gone.slice",
            "LoadState=not-found",
        ),
    ] {
        let host = Host::measured();
        host.broker(&format!("[queue.slices]\n{mapping}\n"));
        let shown = host.show(&["--json"]);
        assert_eq!(shown.code, 1, "{mapping}: an error exits 1");
        assert!(
            shown.stderr.contains("1 error finding"),
            "{mapping}: {}",
            shown.stderr
        );
        let report = shown.json();
        let missing = one(&report, "slice.missing");
        assert_eq!(missing["severity"], "error");
        let message = missing["message"].as_str().unwrap();
        assert!(
            message.starts_with(&format!("{unit} (class ")) && message.contains(why),
            "{mapping}: {message}"
        );
        assert!(
            missing["evidence"][0]
                .as_str()
                .unwrap()
                .contains(&format!("[queue.slices] {mapping}")),
            "{missing}"
        );
        assert_read_only_verbs(&host.systemctl_calls());
    }
}

#[test]
fn a_class_below_the_oom_floor_is_an_error() {
    let host = Host::measured();
    host.broker(
        "[queue.class.batch]\noom_score_adjust = 50\n\n[queue.class.ci]\noom_score_adjust = 100\n",
    );
    let shown = host.show(&["--json"]);
    assert_eq!(shown.code, 1, "{}", shown.stderr);
    let report = shown.json();
    let below = one(&report, "oom.below_floor");
    assert_eq!(below["severity"], "error");
    let message = below["message"].as_str().unwrap();
    assert!(
        message.contains("class batch") && message.contains("=50") && message.contains("100"),
        "{message}"
    );
    assert_eq!(
        with_id(&report, "oom.below_floor").len(),
        1,
        "100 equals the floor and is allowed"
    );
}

#[test]
fn a_ledger_entry_without_an_engine_is_a_pre_0_4_decider() {
    let host = Host::measured();
    copy_tree(
        &Path::new(FIXTURES).join("admission"),
        &host.root().join("admission"),
    );
    let locks = host.hold_ledger_locks();
    let shown = host.show(&["--json"]);
    assert_eq!(shown.code, 0, "a warning, not an error:\n{}", shown.stderr);
    let report = shown.json();
    let pre = one(&report, "decider.pre_0_4");
    assert_eq!(pre["severity"], "warn");
    assert_eq!(
        pre["message"],
        "pre-0.4 decider active (ignores [queue.class|policy] and [presence])"
    );
    assert_eq!(
        pre["evidence"],
        serde_json::json!(["ledger ticket 20261211-090000-000000001/0 pid 4242: no engine"])
    );
    assert_eq!(
        report["deciders"],
        serde_json::json!([
            {
                "engine": null,
                "tickets": 1,
                "leases": 0,
                "entries": ["ticket 20261211-090000-000000001/0 pid 4242"]
            },
            {
                "engine": "0.4.0-alpha.1 0123456789ab",
                "tickets": 0,
                "leases": 1,
                "entries": ["lease 20261211-091000-000000002/1 pid 4243"]
            }
        ])
    );
    assert_eq!(
        one(&report, "decider.census")["message"],
        "live ledger entries by engine: no engine (1 ticket, 0 leases); \
         0.4.0-alpha.1 0123456789ab (0 tickets, 1 lease)"
    );

    drop(locks);
    let report = host.show(&["--json"]).json();
    assert!(
        with_id(&report, "decider.pre_0_4").is_empty(),
        "an entry whose process is gone is not live"
    );
}

#[test]
fn engine_binaries_are_checked_against_the_install_manifest() {
    let host = Host::measured();
    let tui = host.root().join("bin").join("blut-tui");
    write_executable(&tui, "#!/bin/sh\necho blut-tui build A\n");
    let web = host.root().join("cargo").join("bin").join("blut-web");
    write_executable(&web, "#!/bin/sh\necho blut-web build B\n");
    let sha = |path: &Path| faster_hex::hex_string(&Sha256::digest(std::fs::read(path).unwrap()));

    // blut-web is recorded, blut-tui is not.
    std::fs::create_dir_all(host.manifest_path().parent().unwrap()).unwrap();
    let manifest = serde_json::json!({
        "schema": "blut.install-manifest/v1",
        "binaries": [{
            "name": "blut-web",
            "path": web,
            "sha256": sha(&web),
            "commit": "0123456789abcdef",
            "installed_by": "H3-desktop"
        }]
    });
    std::fs::write(host.manifest_path(), manifest.to_string()).unwrap();
    let report = host.show(&["--json"]).json();
    let unknown = one(&report, "binary.unknown_build");
    assert_eq!(unknown["severity"], "warn");
    assert_eq!(
        unknown["message"],
        "$ROOT/bin/blut-tui: unknown build (may be pre-0.4)"
    );
    assert_eq!(
        one(&report, "binary.known")["message"],
        "$ROOT/cargo/bin/blut-web: a build the install manifest records"
    );
    let binaries = report["binaries"].as_array().unwrap();
    assert_eq!(binaries.len(), 2, "{binaries:?}");
    assert_eq!(binaries[0]["name"], "blut-tui");
    assert_eq!(binaries[0]["sha256"], sha(&tui));
    assert_eq!(binaries[0]["manifest"], "absent");
    assert_eq!(binaries[1]["manifest"], "match");

    // Record blut-tui too: nothing is unknown.
    let manifest = serde_json::json!({
        "binaries": [
            {"path": web, "sha256": sha(&web)},
            {"path": tui, "sha256": sha(&tui).to_uppercase()}
        ]
    });
    std::fs::write(host.manifest_path(), manifest.to_string()).unwrap();
    let report = host.show(&["--json"]).json();
    assert!(
        with_id(&report, "binary.unknown_build").is_empty(),
        "{report:#}"
    );
    assert_eq!(with_id(&report, "binary.known").len(), 2);

    // A rebuilt blut-tui at the recorded path is another build.
    write_executable(&tui, "#!/bin/sh\necho blut-tui build C\n");
    let report = host.show(&["--json"]).json();
    let differs = one(&report, "binary.unknown_build");
    assert!(
        differs["message"]
            .as_str()
            .unwrap()
            .contains("records another sha256 at this path"),
        "{differs}"
    );
}

#[test]
fn a_missing_sysfs_file_is_unknown_never_ok() {
    let host = Host::measured();
    let sysfs = host.root().join("sysfs");
    std::fs::remove_file(sysfs.join("block/nvme1n1/queue/scheduler")).unwrap();
    let shown = host.show(&["--json"]);
    assert_eq!(shown.code, 0, "{}", shown.stderr);
    let report = shown.json();
    let devices = report["io"]["devices"].as_array().unwrap();
    assert_eq!(devices[1]["name"], "nvme1n1");
    assert_eq!(devices[1]["scheduler"], "unknown");
    assert_eq!(devices[1]["io_weight"], "unknown");
    let unknown = one(&report, "io.weight_unknown");
    assert_eq!(unknown["severity"], "warn");
    assert!(
        unknown["message"]
            .as_str()
            .unwrap()
            .contains("nvme1n1 is unknown"),
        "{unknown}"
    );
    assert_eq!(
        one(&report, "io.weight_inert")["message"],
        "IOWeight has no effect on nvme0n1: scheduler none and iocost off",
        "only what was read is called inert"
    );

    std::fs::remove_file(sysfs.join("fs/cgroup/io.cost.qos")).unwrap();
    let report = host.show(&["--json"]).json();
    assert_eq!(report["io"]["cost_qos"], "unknown");
    for device in report["io"]["devices"].as_array().unwrap() {
        assert_eq!(device["iocost"], "unknown", "{device}");
        assert_eq!(device["io_weight"], "unknown", "{device}");
    }
    assert!(with_id(&report, "io.weight_inert").is_empty());
    assert!(with_id(&report, "io.weight_effective").is_empty());
    assert!(
        one(&report, "io.weight_unknown")["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e == "/sys/fs/cgroup/io.cost.qos: unknown (unreadable)"),
        "{report:#}"
    );

    std::fs::remove_dir_all(sysfs.join("block")).unwrap();
    let report = host.show(&["--json"]).json();
    assert!(
        one(&report, "io.weight_unknown")["message"]
            .as_str()
            .unwrap()
            .contains("could not be listed")
    );
}

#[test]
fn the_probe_writes_nothing() {
    fn tree(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path.clone());
                }
                out.push(path);
            }
        }
        out.sort();
        out
    }
    let host = Host::measured();
    copy_tree(
        &Path::new(FIXTURES).join("admission"),
        &host.root().join("admission"),
    );
    let before = tree(host.root());
    let shown = host.show(&["--json"]);
    assert_eq!(shown.code, 0, "{}", shown.stderr);
    let after: Vec<PathBuf> = tree(host.root())
        .into_iter()
        .filter(|p| !p.ends_with("systemctl.log"))
        .collect();
    assert_eq!(before, after, "no file or directory created");
}
