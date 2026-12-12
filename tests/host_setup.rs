// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host setup` and its drift report in `blut host show`
//! (S1c-host-setup, docs/HOST_SCHEDULING.md) through the public CLI, in a
//! child process (this test binary re-executed) whose output is read.
//!
//! Each case builds the measured host of tests/fixtures/host (S1b's
//! fixtures: a `systemctl` shim that answers `show` and logs every call, a
//! sysfs tree, a `systemd-run` that prints `systemd 262`) with every state
//! and config directory in a temp dir, and the `[protect]` of
//! tests/fixtures/host_setup/broker.toml. The child's stdin is not a
//! terminal, so no case can give consent. Linux only: the shims are shell
//! scripts.
#![cfg(target_os = "linux")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use blut::framework::cookbook::Registry;
use serde_json::Value;
use sha2::{Digest, Sha256};

const CHILD_ARGS_ENV: &str = "BLUT_HOST_SETUP_TEST_CLI_ARGS";
const BEGIN: &str = "HOST-SETUP-CLI-BEGIN";
const END: &str = "HOST-SETUP-CLI-END";
const HOST: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/host");
const PROTECT: &str = include_str!("fixtures/host_setup/broker.toml");

/// Answers `systemctl [--user] show ...` from `$ROOT/units/<user|system>/`
/// as tests/host_show.rs does; any other verb is logged and fails.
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

fn sha256(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

struct Host {
    dir: tempfile::TempDir,
}

struct Ran {
    code: i32,
    body: String,
    stderr: String,
}

impl Ran {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|e| panic!("not JSON: {e}\n{}\n{}", self.body, self.stderr))
    }
}

impl Host {
    fn measured() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        copy_tree(&Path::new(HOST).join("systemctl"), &root.join("units"));
        copy_tree(&Path::new(HOST).join("sysfs"), &root.join("sysfs"));
        let broker = std::fs::read_to_string(Path::new(HOST).join("broker.toml")).unwrap();
        std::fs::write(root.join("broker.toml"), format!("{broker}\n{PROTECT}")).unwrap();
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

    fn unit_dir(&self) -> PathBuf {
        self.root().join("xdg-config").join("systemd").join("user")
    }

    fn manifest(&self) -> PathBuf {
        self.root()
            .join("xdg-state")
            .join("blut")
            .join("host-setup.json")
    }

    /// `blut <args>` in a child process whose stdin is not a terminal.
    fn run(&self, args: &[&str]) -> Ran {
        let root = self.root();
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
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
            .env("BLUT_BOOT_ID", "host-setup-boot")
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
        Ran {
            code: out.status.code().unwrap_or(-1),
            body: body.replace(&root.display().to_string(), "$ROOT"),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        }
    }

    /// Every `systemctl` call so far.
    fn systemctl_calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.root().join("systemctl.log"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    /// Write `session.slice`'s drop-in and a manifest recording it, as an
    /// earlier `--apply` would have.
    fn applied(&self) -> PathBuf {
        let path = self
            .unit_dir()
            .join("session.slice.d")
            .join("50-blut-host.conf");
        let text = "# Written by `blut host setup`\n[Slice]\nMemoryLow=8G\n";
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        std::fs::create_dir_all(self.manifest().parent().unwrap()).unwrap();
        let manifest = serde_json::json!({
            "schema": "blut.host-setup/v1",
            "blut_version": env!("CARGO_PKG_VERSION"),
            "systemd_version": 262,
            "written_unix_ms": 1_765_400_000_000u64,
            "plan_sha256": "0".repeat(64),
            "files": [{
                "unit": "session.slice",
                "path": path,
                "sha256": sha256(text.as_bytes()),
                "previous_sha256": null,
                "backup": null,
                "created_dir": true
            }]
        });
        std::fs::write(
            self.manifest(),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        path
    }
}

/// Files under `dir`, recursively; empty when it does not exist.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(files_under(&p));
        } else {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// Only read verbs reached `systemctl`.
fn assert_no_reload(calls: &[String]) {
    for call in calls {
        let verb = call
            .split_whitespace()
            .find(|w| !w.starts_with('-'))
            .unwrap_or("");
        assert!(matches!(verb, "show" | "cat"), "only reads, got {call:?}");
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
fn the_dry_run_prints_the_plan_and_writes_nothing() {
    let host = Host::measured();
    let ran = host.run(&["host", "setup"]);
    assert_eq!(ran.code, 0, "{}", ran.stderr);
    for want in [
        "$ROOT/xdg-config/systemd/user/session.slice.d/50-blut-host.conf (create)",
        "+MemoryLow=8G",
        "+IODeviceLatencyTargetSec=/dev/nvme0n1 25ms",
        "memory_low.inert:",
        "Root layer (printed only",
        "/etc/systemd/system/user@1000.service.d/50-blut-host.conf",
        "MemoryLow=12G",
        "sudo systemctl daemon-reload",
        "plan sha256:",
        "Dry run: nothing was written.",
    ] {
        assert!(ran.body.contains(want), "{want:?} in\n{}", ran.body);
    }
    assert!(files_under(&host.root().join("xdg-config")).is_empty());
    assert!(!host.manifest().exists());
    assert_no_reload(&host.systemctl_calls());

    let json = host.run(&["host", "setup", "--json"]).json();
    assert_eq!(json["schema"], "blut.host-setup-plan/v1");
    assert_eq!(json["root_layer"]["memory_low"], "12G");
    assert_eq!(json["files"].as_array().unwrap().len(), 3);
    assert_eq!(json["sha256"].as_str().unwrap().len(), 64);
}

#[test]
fn apply_without_a_tty_is_refused_and_writes_nothing() {
    let host = Host::measured();
    let ran = host.run(&["host", "setup", "--apply"]);
    assert_eq!(
        ran.code, 2,
        "a usage refusal:\n{}\n{}",
        ran.body, ran.stderr
    );
    assert!(ran.stderr.contains("refused"), "{}", ran.stderr);
    assert!(ran.stderr.contains("nothing was written"), "{}", ran.stderr);
    assert!(files_under(&host.root().join("xdg-config")).is_empty());
    assert!(!host.manifest().exists());
    assert_no_reload(&host.systemctl_calls());

    // --undo is refused the same way, and leaves the files as they were.
    let path = host.applied();
    let before = files_under(host.root());
    let ran = host.run(&["host", "setup", "--undo"]);
    assert_eq!(ran.code, 2, "{}", ran.stderr);
    assert!(ran.stderr.contains("refused"), "{}", ran.stderr);
    assert!(path.exists() && host.manifest().exists());
    assert_eq!(
        files_under(host.root())
            .into_iter()
            .filter(|p| !p.ends_with("systemctl.log"))
            .collect::<Vec<_>>(),
        before
            .into_iter()
            .filter(|p| !p.ends_with("systemctl.log"))
            .collect::<Vec<_>>()
    );
    assert_no_reload(&host.systemctl_calls());
}

#[test]
fn a_planted_drift_makes_host_show_fail() {
    let host = Host::measured();
    let path = host.applied();

    let clean = host.run(&["host", "show", "--json"]);
    assert_eq!(clean.code, 0, "no drift yet:\n{}", clean.stderr);
    let report = clean.json();
    assert_eq!(
        with_id(&report, "setup.applied").len(),
        1,
        "{:#}",
        report["findings"]
    );
    assert!(with_id(&report, "setup.drift").is_empty());

    // An owner edits the drop-in.
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("CPUWeight=900\n");
    std::fs::write(&path, &text).unwrap();
    let drifted = host.run(&["host", "show", "--json"]);
    assert_eq!(drifted.code, 1, "drift is an error:\n{}", drifted.stderr);
    let report = drifted.json();
    let found = with_id(&report, "setup.drift");
    assert_eq!(found.len(), 1, "{:#}", report["findings"]);
    assert_eq!(found[0]["severity"], "error");
    assert!(
        found[0]["message"]
            .as_str()
            .unwrap()
            .contains("session.slice.d/50-blut-host.conf")
    );
    let text_out = host.run(&["host", "show"]);
    assert_eq!(text_out.code, 1);
    assert!(text_out.body.contains("setup.drift"), "{}", text_out.body);

    // Deleting it is drift too.
    std::fs::remove_file(&path).unwrap();
    let missing = host.run(&["host", "show", "--json"]);
    assert_eq!(missing.code, 1);
    assert_eq!(with_id(&missing.json(), "setup.missing").len(), 1);
    assert_no_reload(&host.systemctl_calls());
}

#[test]
fn apply_rs_reads_no_blut_environment_variable() {
    let source = include_str!("../src/host_setup/apply.rs");
    assert!(
        !source.contains("BLUT_"),
        "src/host_setup/apply.rs must read every path and program from HostPaths"
    );
    assert!(
        !source.contains("env::var"),
        "apply.rs reads no environment"
    );
}
