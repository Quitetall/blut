// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut run --needs X --pool P` takes a slot of pool P (#194), through the
//! public CLI only (`blut::cli::run_from` and `blut::cli::exit_code_of`):
//!
//! - `--dry-run` shows the pool in the node's needs, and leaves a node with
//!   no `--needs` as it was (the launch default carries the pool);
//! - two concurrent runs against a one-slot pool serialise: the second is
//!   held by `pool.p` until the first ends;
//! - in a DAG file `--pool` is the job's pool: a node with needs of its own
//!   gets the slot added, a node that names the pool keeps its count.
//!
//! Every state directory is pinned to a temp dir and containment is off
//! (`BLUT_NO_CONTAIN=1`). Runs that print are re-executed in a child process
//! (this test binary). Unix only: the commands are `sh` scripts.
#![cfg(unix)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use blut::framework::cookbook::Registry;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const CHILD_ARGS_ENV: &str = "BLUT_RUN_NEEDS_POOL_TEST_CLI_ARGS";
const BEGIN: &str = "RUN-NEEDS-POOL-CLI-BEGIN";
const END: &str = "RUN-NEEDS-POOL-CLI-END";

/// The host: four cores, no GPU, and a one-slot pool `p`.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0

[pools.p]
slots = 1
"#;

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        std::fs::write(root.join("readings.json"), "{}").unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for (key, sub) in [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_ADMISSION_READINGS", "readings.json"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ] {
            sandbox.set(key, Some(root.join(sub).into()));
        }
        sandbox.set("BLUT_BOOT_ID", Some("run-needs-pool-boot".into()));
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Write `name` with `body` into the work directory and return its path.
    fn write(&self, name: &str, body: &str) -> String {
        let path = self.path().join("work").join(name);
        std::fs::write(&path, body).unwrap();
        path.to_str().unwrap().to_string()
    }

    /// Every job directory, in submission order.
    fn jobs(&self) -> Vec<PathBuf> {
        let Ok(entries) = std::fs::read_dir(self.path().join("jobs")) else {
            return Vec::new();
        };
        let mut jobs: Vec<PathBuf> = entries
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        jobs.sort();
        jobs
    }

    /// The status lines of every job, for a failure message.
    fn all_status(&self) -> String {
        self.jobs()
            .iter()
            .map(|job| {
                let log = std::fs::read_to_string(job.join("status.jsonl")).unwrap_or_default();
                format!("{}:\n{log}\n", job.display())
            })
            .collect()
    }

    /// Wait until `ready` holds for the jobs.
    fn wait_for(&self, what: &str, ready: impl Fn(&[PathBuf]) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if ready(&self.jobs()) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {what}:\n{}",
                self.all_status()
            );
            std::thread::sleep(Duration::from_millis(50));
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

/// Run `blut <args>` in this process, on a runtime of its own.
fn blut(args: &[&str]) -> anyhow::Result<()> {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Registry::new(), argv))
}

fn exit_code(result: &anyhow::Result<()>) -> i32 {
    result.as_ref().err().map_or(0, blut::cli::exit_code_of)
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    println!("\n{BEGIN}");
    let result = blut(&args);
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// `blut <args>` in a child process, which must print one JSON document.
fn blut_json(args: &[&str]) -> serde_json::Value {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "blut {args:?} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body)
        .unwrap_or_else(|| panic!("no CLI output between the markers:\n{stdout}"));
    serde_json::from_str(body).unwrap_or_else(|e| panic!("blut {args:?}: {e}:\n{body}"))
}

/// The dry-run PlanSpec's node `id`'s needs (`null` when it declares none).
fn needs_of<'a>(spec: &'a serde_json::Value, id: &str) -> &'a serde_json::Value {
    let node = spec["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|node| node["args"]["node_id"] == id)
        .unwrap_or_else(|| panic!("no node {id} in {spec}"));
    &node["needs"]
}

/// Every complete line of `job`'s status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// The first status line of `job` that `pred` accepts.
fn first_line(job: &Path, pred: impl Fn(&serde_json::Value) -> bool) -> Option<serde_json::Value> {
    status_lines(job).into_iter().find(|line| pred(line))
}

/// Whether `line` holds a node on `rule`.
fn held_by(line: &serde_json::Value, rule: &str) -> bool {
    line["kind"] == "stage_held"
        && line["hold"]
            .as_array()
            .is_some_and(|holds| holds.iter().any(|hold| hold["rule"] == rule))
}

#[test]
fn dry_run_puts_the_pool_into_the_needs_of_the_command() {
    let _sandbox = Sandbox::new();
    let spec = blut_json(&[
        "run",
        "--dry-run",
        "--needs",
        "cpu=1",
        "--pool",
        "p",
        "--",
        "/bin/sh",
        "-c",
        "exit 0",
    ]);
    let needs = needs_of(&spec, "run");
    assert_eq!(needs["pools"], serde_json::json!({ "p": 1 }), "{spec}");
    assert_eq!(needs["cpu_millis"], 1000, "{spec}");

    // `--needs X --pool P` is `--needs X,pool=P`.
    let joined = blut_json(&[
        "run",
        "--dry-run",
        "--needs",
        "cpu=1,pool=p",
        "--",
        "/bin/sh",
        "-c",
        "exit 0",
    ]);
    assert_eq!(needs_of(&joined, "run"), needs);
}

#[test]
fn without_needs_or_without_pool_the_dry_run_is_unchanged() {
    let _sandbox = Sandbox::new();
    // No --needs: the node declares nothing and takes the launch default,
    // which carries the pool.
    let spec = blut_json(&[
        "run",
        "--dry-run",
        "--pool",
        "p",
        "--",
        "/bin/sh",
        "-c",
        "exit 0",
    ]);
    assert!(needs_of(&spec, "run").is_null(), "{spec}");

    // No --pool: the needs are --needs alone.
    let spec = blut_json(&[
        "run",
        "--dry-run",
        "--needs",
        "cpu=1",
        "--",
        "/bin/sh",
        "-c",
        "exit 0",
    ]);
    assert_eq!(
        needs_of(&spec, "run")["pools"],
        serde_json::json!({}),
        "{spec}"
    );
}

#[test]
fn a_dag_file_node_with_its_own_needs_gets_the_pool_slot() {
    let sandbox = Sandbox::new();
    let file = sandbox.write(
        "dag.toml",
        r#"
version = 1

[[node]]
id = "own"
sh = "exit 0"
needs = "cpu=1,ram=64M"

[[node]]
id = "named"
sh = "exit 0"
needs = "cpu=1,pool=p:2"

[[node]]
id = "bare"
sh = "exit 0"
"#,
    );
    let spec = blut_json(&["run", "--dry-run", "--pool", "p", &file]);
    assert_eq!(
        needs_of(&spec, "own")["pools"],
        serde_json::json!({ "p": 1 }),
        "{spec}"
    );
    assert_eq!(needs_of(&spec, "own")["ram_bytes"], 64 << 20, "{spec}");
    assert_eq!(
        needs_of(&spec, "named")["pools"],
        serde_json::json!({ "p": 2 }),
        "a node that names the pool keeps its count: {spec}"
    );
    assert!(
        needs_of(&spec, "bare").is_null(),
        "a node with no needs takes the launch default: {spec}"
    );

    // With --needs too, the bare node gets --needs plus the pool.
    let spec = blut_json(&["run", "--dry-run", "--needs", "cpu=2", "--pool", "p", &file]);
    let bare = needs_of(&spec, "bare");
    assert_eq!(
        (&bare["cpu_millis"], &bare["pools"]),
        (&serde_json::json!(2000), &serde_json::json!({ "p": 1 })),
        "{spec}"
    );
}

#[test]
fn two_runs_with_needs_and_a_one_slot_pool_serialise() {
    let sandbox = Sandbox::new();
    let args = [
        "run", "--class", "ci", "--wait", "120s", "--needs", "cpu=1", "--pool", "p", "--",
        "/bin/sh", "-c", "sleep 3",
    ];
    let first = std::thread::spawn(move || blut(&args));
    sandbox.wait_for("the first run to start", |jobs| {
        jobs.first()
            .is_some_and(|job| first_line(job, |line| line["kind"] == "stage_admitted").is_some())
    });
    let second = std::thread::spawn(move || blut(&args));
    sandbox.wait_for("the second run to be held by pool.p", |jobs| {
        jobs.get(1)
            .is_some_and(|job| first_line(job, |line| held_by(line, "pool.p")).is_some())
    });

    let first = first.join().unwrap();
    assert_eq!(exit_code(&first), 0, "{first:?}");
    let second = second.join().unwrap();
    assert_eq!(exit_code(&second), 0, "{second:?}");

    let jobs = sandbox.jobs();
    assert_eq!(jobs.len(), 2, "{jobs:?}");
    let first_lines = status_lines(&jobs[0]);
    assert!(
        !first_lines.iter().any(|line| held_by(line, "pool.p")),
        "the first run took the free slot at once:\n{}",
        sandbox.all_status()
    );
    // The second waited for the first's three-second command to end.
    let admitted = first_line(&jobs[1], |line| line["kind"] == "stage_admitted")
        .unwrap_or_else(|| panic!("{}", sandbox.all_status()));
    let waited = admitted["waited_ms"].as_u64().unwrap_or(0);
    assert!(
        waited >= 1000,
        "the second run waited {waited} ms:\n{}",
        sandbox.all_status()
    );
}
