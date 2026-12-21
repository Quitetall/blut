// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-json: what `--json` prints, end to end through the CLI.
//!
//! Each case runs the CLI in a child of this test binary (the stdout of an
//! in-process run cannot be captured), with every BLUT state directory in a
//! temp dir and containment off (`BLUT_NO_CONTAIN=1`), so no test needs a
//! user systemd manager. Unix only: the commands are `sh` scripts and the
//! state directories are pinned through XDG variables.
#![cfg(unix)]

use std::ffi::OsString;
use std::sync::Mutex;

use serde_json::Value;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const CHILD_ARGS_ENV: &str = "BLUT_CLI_JSON_TEST_ARGS";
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

/// `blut <args>`, which must succeed; its stdout as one JSON document.
fn cli_json(args: &[&str]) -> Value {
    let (code, out, err) = cli(args);
    assert_eq!(code, 0, "blut {args:?}: {err}");
    serde_json::from_str(&out).unwrap_or_else(|e| panic!("blut {args:?}: {e}\n{out}"))
}

/// The run result: the last line of stdout.
fn run_result(out: &str) -> Value {
    let last = out.lines().last().unwrap_or_default();
    serde_json::from_str(last).unwrap_or_else(|e| panic!("last line is not JSON: {e}\n{out}"))
}

const TRAINING_FIELDS: [&str; 3] = ["last_step", "last_loss", "final_loss"];

#[test]
fn a_shell_run_reports_its_job_and_jobs_lists_it_without_training_fields() {
    let _sb = Sandbox::new();
    let (code, out, err) = cli(&["run", "--json", "--", "sh", "-c", "echo hello"]);
    assert_eq!(code, 0, "{err}");
    let result = run_result(&out);
    assert_eq!(result["schema"], "blut.run-result/v1", "{result}");
    assert_eq!(result["state"], "done", "{result}");
    assert!(result.get("error").is_none(), "{result}");
    let job = result["job_id"].as_str().expect("job_id").to_string();

    let one = cli_json(&["jobs", "--id", &job, "--json"]);
    assert_eq!(one["schema"], "blut.job/v1", "{one}");
    assert_eq!(
        (&one["id"], &one["state"]),
        (&job.clone().into(), &"done".into())
    );
    for field in TRAINING_FIELDS {
        assert!(one.get(field).is_none(), "{field} in {one}");
    }
    // A prefix names the job too.
    let by_prefix = cli_json(&["jobs", "--id", &job[..15], "--json"]);
    assert_eq!(by_prefix["id"], job.as_str());

    let all = cli_json(&["jobs", "--json"]);
    assert_eq!(all["schema"], "blut.jobs/v1", "{all}");
    let rows = all["jobs"].as_array().expect("jobs array");
    assert_eq!(rows.len(), 1, "{all}");
    assert_eq!(rows[0]["id"], job.as_str());
    for field in TRAINING_FIELDS {
        assert!(rows[0].get(field).is_none(), "{field} in {all}");
    }

    // Without --json, `jobs --id` prints the one row.
    let (code, table, err) = cli(&["jobs", "--id", &job]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        table.lines().filter(|l| l.contains(&job)).count(),
        1,
        "{table}"
    );
}

#[test]
fn a_failed_run_reports_its_job_state_and_error_and_keeps_its_exit_code() {
    let _sb = Sandbox::new();
    let (code, out, _) = cli(&["run", "--json", "--", "sh", "-c", "exit 7"]);
    assert_eq!(code, 7);
    let result = run_result(&out);
    assert_eq!(result["schema"], "blut.run-result/v1", "{result}");
    assert_eq!(result["state"], "failed", "{result}");
    assert!(result["job_id"].is_string(), "{result}");
    assert!(result["error"].is_string(), "{result}");
}

#[test]
fn a_run_refused_before_a_job_exists_is_not_started() {
    let _sb = Sandbox::new();
    // `plan run` of a file that does not exist.
    let (code, out, _) = cli(&["plan", "run", "/nonexistent/plan.json", "--json"]);
    assert_ne!(code, 0);
    let result = run_result(&out);
    assert_eq!(result["state"], "not_started", "{result}");
    assert!(result.get("job_id").is_none(), "{result}");
}

#[test]
fn an_unknown_job_id_is_an_error() {
    let _sb = Sandbox::new();
    let (code, _, err) = cli(&["jobs", "--id", "nope", "--json"]);
    assert_ne!(code, 0);
    assert!(err.contains("no job matches 'nope'"), "{err}");
}

#[test]
fn read_commands_print_the_envelope() {
    let _sb = Sandbox::new();
    let cases: &[(&[&str], &str, &str)] = &[
        (
            &["recipe", "partition", "list", "--json"],
            "blut.partitions/v1",
            "sets",
        ),
        (
            &["dataset", "ingest", "list", "--json"],
            "blut.datasets/v1",
            "datasets",
        ),
        (&["cache", "show", "--json"], "blut.cache/v1", "path"),
        (
            &["schedule", "policy", "show", "--json"],
            "blut.policy/v1",
            "policy",
        ),
        (
            &["plan", "history", "registry://plan@prod", "--json"],
            "blut.plan-history/v1",
            "moves",
        ),
    ];
    for (args, schema, field) in cases {
        let value = cli_json(args);
        assert_eq!(value["schema"], *schema, "blut {args:?}: {value}");
        assert!(
            value.get(*field).is_some(),
            "blut {args:?}: no {field} in {value}"
        );
    }
    let cache = cli_json(&["cache", "show", "--json"]);
    assert_eq!(cache["exists"], false, "{cache}");
    assert!(cache.get("size_bytes").is_none(), "{cache}");
}
