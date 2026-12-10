// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Command nodes end to end through `blut run` (#137).
//!
//! Every test runs the CLI in-process (`blut::cli::run_from`) with BLUT's
//! state directories pinned to a temp dir and containment off
//! (`BLUT_NO_CONTAIN=1`), so no test needs a user systemd manager. Unix only:
//! the commands are `sh` scripts and the state directories are pinned
//! through XDG variables, which Windows does not read.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::framework::cookbook::Registry;
use blut::framework::graph::NodeStatus;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const THREE_NODE: &str = include_str!("fixtures/commands/three_node.toml");
const THREE_NODE_PLAN: &str = include_str!("fixtures/commands/three_node.plan.json");

/// SHA-256 of the single byte `a`.
const SHA256_A: &str = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb";

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let vars: Vec<(&str, std::ffi::OsString)> = vec![
            ("HOME", root.join("home").into()),
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
        ];
        std::fs::create_dir_all(root.join("home")).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        for (key, value) in vars {
            sandbox.set(key, value);
        }
        sandbox
    }

    /// Set `key` for the test's life.
    fn set(&mut self, key: &str, value: impl Into<std::ffi::OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::set_var(key, value.into()) };
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// A fresh work directory holding `file.toml` with `body`.
    fn dag(&self, name: &str, body: &str) -> PathBuf {
        let work = self.path().join(format!("work-{name}"));
        std::fs::create_dir_all(&work).unwrap();
        let file = work.join(format!("{name}.toml"));
        std::fs::write(&file, body).unwrap();
        file
    }

    /// The one job directory the test created.
    fn job(&self) -> PathBuf {
        let jobs: Vec<PathBuf> = std::fs::read_dir(self.path().join("jobs"))
            .expect("jobs dir")
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        jobs.into_iter().next().unwrap()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

async fn blut(args: &[&str]) -> anyhow::Result<()> {
    let argv: Vec<String> = std::iter::once("blut")
        .chain(args.iter().copied())
        .map(String::from)
        .collect();
    blut::cli::run_from(Registry::new(), argv).await
}

async fn run_file(file: &Path, extra: &[&str]) -> anyhow::Result<()> {
    let mut args = vec!["run", file.to_str().unwrap()];
    args.extend_from_slice(extra);
    blut(&args).await
}

fn exit_code(result: &anyhow::Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(err) => blut::cli::exit_code_of(err),
    }
}

/// Every line of the job's status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn nodes_with(lines: &[serde_json::Value], kind: &str) -> Vec<u64> {
    let mut out: Vec<u64> = lines
        .iter()
        .filter(|line| line["kind"] == kind)
        .filter_map(|line| line["node_idx"].as_u64())
        .collect();
    out.sort_unstable();
    out
}

/// Every file under `dir`, recursively.
fn files_under(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out
}

#[tokio::test]
async fn a_three_node_dag_runs_in_order_and_records_its_outputs() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag("three_node", THREE_NODE);
    let work = file.parent().unwrap().to_path_buf();
    run_file(&file, &[]).await.expect("the DAG runs");

    let order = std::fs::read_to_string(work.join("order.txt")).unwrap();
    let order: Vec<&str> = order.lines().collect();
    assert_eq!(order.len(), 3, "{order:?}");
    assert_eq!(order[0], "a", "a runs first: {order:?}");
    let mut rest = order[1..].to_vec();
    rest.sort_unstable();
    assert_eq!(rest, ["b", "c"]);

    let job = sandbox.job();
    let recorded: serde_json::Value = serde_json::from_slice(
        &std::fs::read(job.join("logs/0-command/attempt-1/outputs.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        recorded,
        serde_json::json!([{ "path": "a.txt", "size": 1, "sha256": SHA256_A }])
    );
    for idx in 0..3 {
        let code =
            std::fs::read_to_string(job.join(format!("logs/{idx}-command/attempt-1/exit_code")))
                .unwrap();
        assert_eq!(code.trim(), "0");
    }
    assert!(
        job.join("planspec.json").is_file(),
        "the PlanSpec is recorded"
    );
    assert!(job.join("launch.json").is_file(), "the launch is recorded");
    assert_eq!(nodes_with(&status_lines(&job), "stage_end"), [0, 1, 2]);
}

#[tokio::test]
async fn a_failing_node_exits_1_keeps_its_stderr_and_stops_only_its_dependants() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag(
        "keep_going",
        r#"
version = 1

[[node]]
id = "root"
sh = "true"

[[node]]
id = "broken"
sh = "echo 'broken on purpose' >&2; exit 4"
after = ["root"]

[[node]]
id = "after-broken"
sh = "true"
after = ["broken"]

[[node]]
id = "fine"
sh = "true"
after = ["root"]
"#,
    );
    let result = run_file(&file, &[]).await;
    assert_eq!(exit_code(&result), 1, "{result:?}");

    let job = sandbox.job();
    // Plan order: root 0, broken 1, fine 2, after-broken 3.
    let stderr = std::fs::read_to_string(job.join("logs/1-command/attempt-1/stderr.log")).unwrap();
    assert_eq!(stderr.trim(), "broken on purpose");
    let code = std::fs::read_to_string(job.join("logs/1-command/attempt-1/exit_code")).unwrap();
    assert_eq!(code.trim(), "4");

    let lines = status_lines(&job);
    assert_eq!(nodes_with(&lines, "stage_end"), [0, 2], "root and fine ran");
    assert_eq!(nodes_with(&lines, "stage_failed"), [1]);
    assert_eq!(nodes_with(&lines, "stage_upstream_failed"), [3]);

    let job_id = job.file_name().unwrap().to_str().unwrap();
    let snapshot = blut::framework::graph_snapshot(job_id).expect("graph snapshot");
    let statuses: Vec<NodeStatus> = snapshot.nodes.iter().map(|node| node.status).collect();
    assert_eq!(
        statuses,
        [
            NodeStatus::Done,
            NodeStatus::Failed,
            NodeStatus::Done,
            NodeStatus::UpstreamFailed
        ]
    );
}

#[tokio::test]
async fn fail_fast_stops_the_independent_branch() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag(
        "fail_fast",
        r#"
version = 1

[[node]]
id = "broken"
sh = "exit 4"

[[node]]
id = "slow"
sh = "sleep 30"
"#,
    );
    let started = std::time::Instant::now();
    let result = run_file(&file, &["--fail-fast"]).await;
    assert_eq!(exit_code(&result), 1, "{result:?}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(20),
        "the slow sibling was cancelled"
    );
}

#[tokio::test]
async fn a_single_command_exits_with_its_own_code() {
    let _sandbox = Sandbox::new();
    let result = blut(&["run", "--", "sh", "-c", "exit 7"]).await;
    assert_eq!(exit_code(&result), 7, "{result:?}");
    let message = format!("{:#}", result.unwrap_err());
    assert!(message.contains("command exited with 7"), "{message}");
}

#[tokio::test]
async fn a_single_command_that_succeeds_exits_0() {
    let sandbox = Sandbox::new();
    blut(&["run", "--", "sh", "-c", "echo hello"])
        .await
        .expect("the command runs");
    let job = sandbox.job();
    let stdout = std::fs::read_to_string(job.join("logs/0-command/attempt-1/stdout.log")).unwrap();
    assert_eq!(stdout, "hello\n");
}

#[tokio::test]
async fn a_passed_variable_reaches_the_command_but_never_the_job_dir() {
    const SECRET_NAME: &str = "BLUT_P137_TEST_SECRET";
    const SECRET: &str = "sentinel-6a1f-never-written-anywhere";
    let mut sandbox = Sandbox::new();
    sandbox.set(SECRET_NAME, SECRET);
    let file = sandbox.dag(
        "secret",
        &format!(
            r#"
version = 1

[defaults]
env_pass = ["{SECRET_NAME}"]

[[node]]
id = "uses-it"
sh = 'printf %s "${SECRET_NAME}" | wc -c | tr -d " " > len.txt; echo used'

[[node]]
id = "fails"
sh = 'echo "failing" >&2; exit 3'
"#
        ),
    );
    let work = file.parent().unwrap().to_path_buf();
    let result = run_file(&file, &[]).await;
    assert_eq!(exit_code(&result), 1, "{result:?}");
    let message = format!("{:#} {:?}", result.as_ref().unwrap_err(), result);
    assert!(!message.contains(SECRET), "the error text holds the secret");

    let len = std::fs::read_to_string(work.join("len.txt")).unwrap();
    assert_eq!(
        len.trim(),
        SECRET.len().to_string(),
        "the command saw the value"
    );

    let job = sandbox.job();
    let files = files_under(&job);
    assert!(
        files.iter().any(|f| f.ends_with("stdout.log")),
        "the scan covers the logs"
    );
    let leaked: Vec<PathBuf> = files
        .into_iter()
        .filter(|path| String::from_utf8_lossy(&std::fs::read(path).unwrap()).contains(SECRET))
        .collect();
    assert!(leaked.is_empty(), "the secret leaked into {leaked:?}");
}

#[tokio::test]
async fn a_missing_declared_output_fails_the_node() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag(
        "missing_output",
        r#"
version = 1

[[node]]
id = "forgets"
sh = "true"
outputs = ["never-written.txt"]
"#,
    );
    let result = run_file(&file, &[]).await;
    assert_eq!(exit_code(&result), 1, "{result:?}");
    // A DAG file keeps going, so the plan error lists the failed node; the
    // reason is in its stage_failed event.
    let lines = status_lines(&sandbox.job());
    let errors: Vec<&str> = lines
        .iter()
        .filter(|line| line["kind"] == "stage_failed")
        .filter_map(|line| line["error"].as_str())
        .collect();
    assert_eq!(errors.len(), 1, "{lines:?}");
    assert!(
        errors[0].contains("declared output missing: never-written.txt"),
        "{}",
        errors[0]
    );
}

#[tokio::test]
async fn the_dry_run_plan_matches_the_golden() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag("three_node", THREE_NODE);
    let work = file.parent().unwrap().to_str().unwrap().to_string();
    let spec = blut::commands::dag_file::lower_file(&file).expect("the fixture lowers");
    let actual = serde_json::to_string_pretty(&spec)
        .unwrap()
        .replace(&work, "<DIR>");
    assert_eq!(actual.trim(), THREE_NODE_PLAN.trim(), "actual:\n{actual}");

    blut(&["run", "--dry-run", file.to_str().unwrap()])
        .await
        .expect("--dry-run prints the plan");
    assert!(
        !sandbox.path().join("jobs").exists()
            || std::fs::read_dir(sandbox.path().join("jobs"))
                .unwrap()
                .next()
                .is_none(),
        "--dry-run starts no job"
    );
    assert!(
        !Path::new(&work).join("order.txt").exists(),
        "--dry-run runs nothing"
    );
}

#[tokio::test]
async fn two_isolated_nodes_both_run() {
    let sandbox = Sandbox::new();
    let file = sandbox.dag(
        "isolated",
        r#"
version = 1

[[node]]
id = "one"
sh = "touch one"

[[node]]
id = "two"
sh = "touch two"
"#,
    );
    let work = file.parent().unwrap().to_path_buf();
    run_file(&file, &[]).await.expect("both run");
    assert!(work.join("one").exists());
    assert!(work.join("two").exists());
}

#[tokio::test]
async fn bad_files_and_bad_usage_exit_2() {
    let sandbox = Sandbox::new();
    let cases = [
        (
            "unknown_key",
            "version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\ncolour = \"red\"\n",
            "colour",
        ),
        (
            "pure",
            "version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\neffect = \"pure\"\n",
            "pure",
        ),
        (
            "cycle",
            "version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nafter = [\"b\"]\n[[node]]\nid = \"b\"\nrun = [\"true\"]\nafter = [\"a\"]\n",
            "dependency cycle",
        ),
    ];
    for (name, body, expected) in cases {
        let file = sandbox.dag(name, body);
        let result = run_file(&file, &[]).await;
        assert_eq!(exit_code(&result), 2, "{name}: {result:?}");
        let message = format!("{:#}", result.unwrap_err());
        assert!(message.contains(expected), "{name}: {message}");
    }
    assert_eq!(exit_code(&blut(&["run"]).await), 2, "nothing to run");
    let file = sandbox.dag(
        "both",
        "version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n",
    );
    assert_eq!(
        exit_code(&blut(&["run", file.to_str().unwrap(), "--", "true"]).await),
        2,
        "a file and a command"
    );
    assert!(
        !sandbox.path().join("jobs").exists()
            || std::fs::read_dir(sandbox.path().join("jobs"))
                .unwrap()
                .next()
                .is_none(),
        "no refused run starts a job"
    );
}
