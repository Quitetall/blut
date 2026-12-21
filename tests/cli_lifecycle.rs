// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The lifecycle commands end to end through the CLI: `blut doctor`,
//! `blut config`, `blut completions` and `blut man`.
//!
//! Each case runs the CLI in a child of this test binary, with every BLUT
//! state directory in a temp dir (the harness of tests/cli_json.rs). Unix
//! only: the state directories are pinned through XDG variables.
#![cfg(unix)]

use std::ffi::OsString;
use std::sync::Mutex;

use serde_json::Value;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const CHILD_ARGS_ENV: &str = "BLUT_CLI_LIFECYCLE_TEST_ARGS";
const BEGIN: &str = "CLI-JSON-BEGIN";
const END: &str = "CLI-JSON-END";

struct Sandbox {
    _dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("home")).unwrap();
        let vars: Vec<(&'static str, OsString)> = vec![
            ("HOME", root.join("home").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_CACHE_DIR", root.join("cache").into()),
            ("LAMU_TRAIN_POLICY", root.join("policy.toml").into()),
            ("BLUT_REGISTRY_DB", root.join("registry.db").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("BLUT_EXP_STATE_DIR", root.join("exp").into()),
            ("BLUT_EXP_DIR", root.join("experiments").into()),
            ("BLUT_CODE_DIR", root.join("code").into()),
            ("BLUT_COOKBOOKS_FILE", root.join("cookbooks.json").into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_SYSTEMD_RUN", root.join("no-systemd-run").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            _dir: dir,
            saved,
            _lock: lock,
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    println!("\n{BEGIN}");
    let result = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(
            blut::framework::cookbook::Catalog::new(),
            args,
        ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(blut::cli::exit_code_of(&error));
    }
}

/// `blut <args>` in a child: its exit code, stdout between the markers, and
/// stderr.
fn cli(args: &[&str]) -> (i32, String, String) {
    let mut argv = vec!["blut"];
    argv.extend_from_slice(args);
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(&argv).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_default();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    (out.status.code().unwrap_or(-1), body, stderr)
}

/// `blut <args>`, which must exit `code`; its stdout as one JSON document.
fn cli_json(args: &[&str], code: i32) -> Value {
    let (got, out, err) = cli(args);
    assert_eq!(got, code, "blut {args:?}: {err}\n{out}");
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("blut {args:?}: {e}\n{out}"))
}

fn check<'a>(report: &'a Value, id: &str) -> &'a Value {
    report["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|c| c["id"] == id)
        .unwrap_or_else(|| panic!("no check {id} in {report}"))
}

fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var_os("HOME").unwrap())
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn doctor_on_a_fresh_install_passes_and_writes_nothing() {
    let _sb = Sandbox::new();
    let root = root();
    let before = tree(&root);
    let report = cli_json(&["doctor", "--json"], 0);
    assert_eq!(report["schema"], "blut.doctor/v1", "{report}");
    assert_eq!(report["ok"], true, "{report}");
    for id in [
        "config",
        "systemd.bus",
        "systemd.slices",
        "presence.timer",
        "node.identity",
        "node.calibration",
        "binary.stale",
        "binary.path",
        "stores.stranded",
        "stores.legacy",
        "disk",
    ] {
        let c = check(&report, id);
        assert!(c["status"].is_string() && c["summary"].is_string(), "{c}");
    }
    // Nothing recorded yet: the identity is missing, and doctor names the
    // command that records it instead of recording it.
    assert_eq!(check(&report, "node.identity")["status"], "warn");
    assert_eq!(check(&report, "node.identity")["fix"], "blut node show");
    // It only reads: no file or directory appeared.
    assert_eq!(
        tree(&root),
        before,
        "blut doctor wrote to the state directories"
    );

    let (code, text, err) = cli(&["doctor"]);
    assert_eq!(code, 0, "{err}");
    assert!(text.contains("fix: blut node show"), "{text}");
}

#[test]
fn doctor_fails_on_a_config_that_does_not_parse() {
    let _sb = Sandbox::new();
    let config = root().join("absent-broker.toml");
    std::fs::write(&config, "[no_such_table]\n").unwrap();
    let report = cli_json(&["doctor", "--json"], 1);
    assert_eq!(report["ok"], false, "{report}");
    let c = check(&report, "config");
    assert_eq!(c["status"], "fail", "{c}");
    assert!(
        c["fix"].as_str().unwrap().contains("blut config show"),
        "{c}"
    );
    // A failed check prints the report once, and no error object after it.
    let (code, out, _) = cli(&["doctor", "--json"]);
    assert_eq!(code, 1);
    assert_eq!(out.matches("\"schema\"").count(), 1, "{out}");

    let shown = cli_json(&["config", "show", "--json"], 1);
    assert_eq!(shown["schema"], "blut.config/v1", "{shown}");
    assert_eq!(shown["valid"], false, "{shown}");
    assert_eq!(shown["from"], "BLUT_BROKER_CONFIG", "{shown}");
    assert!(
        shown["error"].as_str().unwrap().contains("no_such_table"),
        "{shown}"
    );
}

#[test]
fn config_path_and_show_name_the_file_and_its_source() {
    let _sb = Sandbox::new();
    let config = root().join("absent-broker.toml");
    let (code, out, err) = cli(&["config", "path"]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(out.trim_end(), config.display().to_string());

    let at = cli_json(&["config", "path", "--json"], 0);
    assert_eq!(at["schema"], "blut.config-path/v1", "{at}");
    assert_eq!(at["exists"], false, "{at}");

    std::fs::write(&config, "[queue.slices]\nbatch = \"background.slice\"\n").unwrap();
    let shown = cli_json(&["config", "show", "--json"], 0);
    assert_eq!(shown["valid"], true, "{shown}");
    assert_eq!(
        shown["config"]["queue"]["slices"]["batch"], "background.slice",
        "{shown}"
    );
    let (code, text, err) = cli(&["config", "show"]);
    assert_eq!(code, 0, "{err}");
    assert!(text.contains("batch = \"background.slice\""), "{text}");
}

#[test]
fn completions_and_man_pages_are_generated() {
    let _sb = Sandbox::new();
    let (code, script, err) = cli(&["completions", "bash"]);
    assert_eq!(code, 0, "{err}");
    assert!(script.contains("doctor"), "{script}");
    let (code, _, err) = cli(&["completions", "tcsh"]);
    assert_eq!(code, 2, "an unknown shell is a usage error: {err}");

    let dir = root().join("man1");
    let (code, out, err) = cli(&["man", dir.to_str().unwrap()]);
    assert_eq!(code, 0, "{err}");
    assert!(dir.join("blut.1").is_file());
    assert!(dir.join("blut-doctor.1").is_file());
    assert!(out.lines().count() > 10, "{out}");
}

/// Every path under `root`, sorted, except the man pages and config file the
/// tests write themselves.
fn tree(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            out.push(path.clone());
            if path.is_dir() {
                walk(&path, out);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out.sort();
    out
}
