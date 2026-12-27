// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The general runner end to end (#146), through the public CLI only
//! (`blut::cli::run_from` and `blut::cli::exit_code_of`), on a host with a
//! `broker.toml`:
//!
//! - a command DAG with a failing branch exits 1 with the other branch done;
//! - an ambient GPU rule holds a node, and `--wait 1s` exits 75 naming it;
//! - `blut queue status --json` shows that hold, and the node runs once the
//!   reading drops;
//! - `blut pause` and `blut resume` of a running job, through a `systemctl`
//!   shim (Linux);
//! - a second `blut run` is a cache hit that restores the outputs;
//! - `blut queue history` lists the finished runs;
//! - with `[presence]`, each admission names the profile in force, and the
//!   run history files the run under it (PT-EST).
//!
//! Every state directory is pinned to a temp dir, containment is off
//! (`BLUT_NO_CONTAIN=1`) and host readings come from a file. A run that has
//! to be watched is launched on a thread of its own; commands whose output is
//! read run in a child process (this test binary re-executed). Unix only: the
//! commands are `sh` scripts.
#![cfg(unix)]

mod support;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use blut::framework::cookbook::Catalog;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const CHILD_ARGS_ENV: &str = "BLUT_GENERAL_RUNNER_TEST_CLI_ARGS";
const BEGIN: &str = "GENERAL-RUNNER-CLI-BEGIN";
const END: &str = "GENERAL-RUNNER-CLI-END";

/// The host: four cores, no GPU to probe, and a rule on the largest GPU
/// compute process.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0

[[rules]]
name = "gpu_trainer_resident"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
"#;
const TRAINER_ON_GPU: &str = r#"{ "gpu_largest_proc_mib": 9800 }"#;
const GPU_IDLE: &str = r#"{ "gpu_largest_proc_mib": 0 }"#;
const GPU_HOLD: &str = "held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)";

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A host with `BROKER` whose GPU is idle.
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        std::fs::write(root.join("readings.json"), GPU_IDLE).unwrap();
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
        sandbox.set("BLUT_BOOT_ID", Some("general-runner-boot".into()));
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

    /// The directory the DAG files and their commands live in.
    fn work(&self) -> PathBuf {
        self.path().join("work")
    }

    /// Write `name` with `body` into the work directory and return its path.
    fn write(&self, name: &str, body: &str) -> String {
        let path = self.work().join(name);
        std::fs::write(&path, body).unwrap();
        path.to_str().unwrap().to_string()
    }

    /// Replace the host readings; waiting nodes read them again every 5 s.
    /// Renamed into place, so a poll never reads half a file.
    fn set_readings(&self, json: &str) {
        let next = self.path().join("readings.next");
        std::fs::write(&next, json).unwrap();
        std::fs::rename(&next, self.path().join("readings.json")).unwrap();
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

    /// The one job directory the test created.
    fn job(&self) -> PathBuf {
        let jobs = self.jobs();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        jobs.into_iter().next().unwrap()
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

    /// Wait until some job's status log has a line `pred` accepts.
    fn wait_for_line(&self, what: &str, pred: impl Fn(&serde_json::Value) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if self
                .jobs()
                .iter()
                .any(|job| status_lines(job).iter().any(&pred))
            {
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
        .block_on(blut::cli::run_from(Catalog::new(), argv))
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

/// Every complete line of `job`'s status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// The nodes `job`'s status log names in lines of `kind`, sorted.
fn nodes_with(job: &Path, kind: &str) -> Vec<u64> {
    let mut nodes: Vec<u64> = status_lines(job)
        .iter()
        .filter(|line| line["kind"] == kind)
        .filter_map(|line| line["node_idx"].as_u64())
        .collect();
    nodes.sort_unstable();
    nodes
}

/// Whether `line` says node `node` is held by `rule`.
fn held_by(line: &serde_json::Value, node: u64, rule: &str) -> bool {
    line["kind"] == "stage_held" && line["node_idx"] == node && line["hold"][0]["rule"] == rule
}

#[test]
fn a_failed_branch_exits_1_and_the_other_branch_is_done() {
    let sandbox = Sandbox::new();
    let file = sandbox.write(
        "branches.toml",
        r#"
version = 1
[defaults]
needs = "cpu=1,ram=64M"

[[node]]
id = "prepare"
sh = "echo ready > ready.txt"

[[node]]
id = "lint"
sh = "exit 3"
after = ["prepare"]

[[node]]
id = "report"
sh = "echo never > report.txt"
after = ["lint"]

[[node]]
id = "build"
sh = "sleep 0.5; cat ready.txt > app.txt"
after = ["prepare"]
"#,
    );
    let result = blut(&["run", &file]);
    assert_eq!(exit_code(&result), 1, "{result:?}");

    let job = sandbox.job();
    let snapshot = blut_json(&[
        "queue",
        "status",
        "--json",
        "--job",
        job.file_name().unwrap().to_str().unwrap(),
    ]);
    let nodes = snapshot["jobs"][0]["nodes"].as_array().unwrap();
    let states: Vec<&str> = nodes
        .iter()
        .map(|node| node["state"].as_str().unwrap())
        .collect();
    assert_eq!(
        states,
        ["done", "failed", "done", "upstream_failed"],
        "prepare, lint, build and report, in execution order"
    );
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("app.txt")).unwrap(),
        "ready\n"
    );
    assert!(!sandbox.work().join("report.txt").exists());
    assert_eq!(
        nodes_with(&job, "stage_admitted"),
        [0, 1, 2],
        "the host ledger admitted every node that ran"
    );
}

#[test]
fn a_gpu_rule_holds_a_node_and_wait_runs_out_with_exit_75() {
    let sandbox = Sandbox::new();
    sandbox.set_readings(TRAINER_ON_GPU);
    let result = blut(&["run", "--wait", "1s", "--", "/bin/sh", "-c", "exit 0"]);
    assert_eq!(exit_code(&result), 75, "{result:?}");
    let message = format!("{:#}", result.unwrap_err());
    assert!(message.contains(GPU_HOLD), "{message}");
    let job = sandbox.job();
    assert_eq!(nodes_with(&job, "stage_admitted"), [0; 0]);
    assert_eq!(
        std::fs::read_dir(sandbox.path().join("admission/tickets"))
            .map_or(0, |entries| entries.count()),
        0,
        "the node withdrew its ticket"
    );
}

#[test]
fn queue_status_shows_the_hold_and_the_node_runs_once_the_rule_admits() {
    let sandbox = Sandbox::new();
    sandbox.set_readings(TRAINER_ON_GPU);
    let run = std::thread::spawn(|| {
        blut(&[
            "run", "--class", "ci", "--wait", "120s", "--", "/bin/sh", "-c", "exit 0",
        ])
    });
    sandbox.wait_for_line("the hold", |line| held_by(line, 0, "gpu_trainer_resident"));

    let snapshot = blut_json(&["queue", "status", "--json"]);
    assert_eq!(snapshot["jobs"].as_array().unwrap().len(), 1, "{snapshot}");
    let job = &snapshot["jobs"][0];
    assert_eq!(
        (&job["state"], &job["class"]),
        (&"queued".into(), &"ci".into())
    );
    let node = &job["nodes"][0];
    assert_eq!(node["state"], "held", "{node}");
    // The rule comes first; the ledger adds its own `queue.order` hold, which
    // keeps the waiting node's place.
    let hold = &node["held_by"][0];
    assert_eq!(
        (&hold["rule"], &hold["kind"], &hold["cmp"], &hold["unit"]),
        (
            &"gpu_trainer_resident".into(),
            &"ambient".into(),
            &"<=".into(),
            &"MiB".into()
        )
    );
    assert_eq!(
        (hold["current"].as_f64(), hold["limit"].as_f64()),
        (Some(9800.0), Some(6144.0))
    );

    sandbox.set_readings(GPU_IDLE);
    let result = run.join().unwrap();
    assert_eq!(exit_code(&result), 0, "{result:?}");
    assert_eq!(nodes_with(&sandbox.job(), "stage_admitted"), [0]);
}

/// Node 0 runs until the test writes `go`; it stands for a contained node
/// through a unit record the shim answers for. Node 1 waits for node 0.
#[cfg(target_os = "linux")]
#[test]
fn a_paused_job_freezes_its_unit_and_holds_its_next_node_until_unpaused() {
    use std::os::unix::fs::PermissionsExt as _;

    const UNIT: &str = "blut-general-runner-1-1";
    let mut sandbox = Sandbox::new();
    let shim = sandbox.path().join("systemctl-shim.sh");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pause/systemctl-shim.sh"),
        &shim,
    )
    .unwrap();
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    let shim_dir = sandbox.path().join("shim");
    std::fs::create_dir_all(&shim_dir).unwrap();
    sandbox.set("BLUT_SYSTEMCTL", Some(shim.into()));
    sandbox.set("BLUT_SHIM_DIR", Some(shim_dir.clone().into()));
    let file = sandbox.write(
        "two.toml",
        r#"
version = 1
[defaults]
needs = "cpu=1,ram=64M"

[[node]]
id = "first"
sh = "until [ -e go ]; do sleep 0.1; done"

[[node]]
id = "second"
sh = "echo ran > second.txt"
after = ["first"]
"#,
    );
    let run = std::thread::spawn(move || blut(&["run", &file]));
    sandbox.wait_for_line("node 0 to be admitted", |line| {
        line["kind"] == "stage_admitted" && line["node_idx"] == 0
    });
    let job_dir = sandbox.job();
    let job = job_dir.file_name().unwrap().to_str().unwrap().to_string();
    std::fs::write(shim_dir.join("job"), &job).unwrap();
    blut::jobs::record_systemd_unit(&job_dir, UNIT).unwrap();
    blut::jobs::record_systemd_unit_for_node(&job_dir, 0, UNIT).unwrap();

    blut(&["pause", &job, "--reason", "maintenance"]).expect("pause");
    let frozen = shim_dir.join(format!("frozen/{UNIT}.service"));
    assert!(frozen.exists(), "the node's unit is frozen");
    sandbox.wait_for_line("node 0 to report the pause", |line| {
        line["kind"] == "stage_paused" && line["node_idx"] == 0
    });
    // The shim froze no process, so node 0 can end while it is paused; node 1
    // then waits for the unpause.
    sandbox.write("go", "");
    sandbox.wait_for_line("node 1 to be held by the pause", |line| {
        held_by(line, 1, "paused")
    });
    let snapshot = blut_json(&["queue", "status", "--json", "--job", &job]);
    let shown = &snapshot["jobs"][0];
    assert_eq!(shown["state"], "paused", "{shown}");
    assert_eq!(shown["nodes"][1]["state"], "paused", "{shown}");
    assert!(!sandbox.work().join("second.txt").exists());

    blut(&["resume", &job]).expect("unpause");
    assert!(!frozen.exists(), "the node's unit is thawed");
    let result = run.join().unwrap();
    assert_eq!(exit_code(&result), 0, "{result:?}");
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("second.txt")).unwrap(),
        "ran\n"
    );
    assert_eq!(nodes_with(&job_dir, "stage_end"), [0, 1]);
}

#[test]
fn a_second_run_hits_the_cache_and_restores_the_output() {
    let mut sandbox = Sandbox::new();
    // An Open launch (the remote tier is only an Open one's): it reads
    // the work directory and the checkout it is launched from (its
    // project label), both declared open.
    support::custody::declare_open_roots(
        sandbox.path(),
        &[&sandbox.work(), support::custody::checkout()],
    );
    let remote = sandbox.path().join("remote-cache");
    std::fs::create_dir_all(&remote).unwrap();
    sandbox.set("BLUT_REMOTE_CACHE", Some(remote.into()));
    sandbox.write("input.txt", "alpha\n");
    let file = sandbox.write(
        "cached.toml",
        r#"
version = 1

[[node]]
id = "copy"
sh = "echo run >> runs.log; cat input.txt > output.txt"
inputs = ["input.txt"]
outputs = ["output.txt"]
"#,
    );
    let output = sandbox.work().join("output.txt");
    blut(&["run", &file]).expect("the first run");
    std::fs::remove_file(&output).unwrap();
    blut(&["run", &file]).expect("the second run");

    let jobs = sandbox.jobs();
    assert_eq!(jobs.len(), 2, "{jobs:?}");
    assert_eq!(nodes_with(&jobs[0], "stage_end"), [0]);
    assert_eq!(nodes_with(&jobs[1], "stage_end"), [0; 0]);
    let skipped: Vec<serde_json::Value> = status_lines(&jobs[1])
        .into_iter()
        .filter(|line| line["kind"] == "stage_skipped")
        .collect();
    assert_eq!(skipped.len(), 1, "{}", sandbox.all_status());
    assert_eq!(skipped[0]["tier"], "remote");
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "alpha\n");
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("runs.log")).unwrap(),
        "run\n",
        "the command ran once"
    );
}

#[test]
fn queue_history_lists_the_finished_runs() {
    let _sandbox = Sandbox::new();
    for _ in 0..3 {
        blut(&["run", "--", "/bin/sh", "-c", "exit 0"]).expect("a run");
    }
    let failed = blut(&["run", "--", "/bin/sh", "-c", "exit 7"]);
    assert_eq!(exit_code(&failed), 7, "the command's own exit code");

    let history = blut_json(&["queue", "history", "--json"]);
    let mut keys: Vec<(String, u64, u64, String, u64)> = history["keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|key| {
            (
                key["workload"].as_str().unwrap().to_string(),
                key["done"].as_u64().unwrap(),
                key["failed"].as_u64().unwrap(),
                key["estimate"]["kind"].as_str().unwrap().to_string(),
                key["estimate"]["samples"].as_u64().unwrap(),
            )
        })
        .collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            ("/bin/sh -c exit 0".into(), 3, 0, "known".into(), 3),
            ("/bin/sh -c exit 7".into(), 0, 1, "no_history".into(), 0),
        ]
    );
}

/// PT-EST end to end: with `[presence]`, the host ledger names the profile
/// in force on each `stage_admitted` line, and the run history files each
/// run under it: `present` while presence is unknown, `away` under an away
/// override.
#[test]
fn each_run_is_filed_under_the_profile_it_was_admitted_under() {
    let sandbox = Sandbox::new();
    std::fs::write(
        sandbox.path().join("broker.toml"),
        format!("{BROKER}\n[presence]\ntick_secs = 10\n"),
    )
    .unwrap();
    blut(&["run", "--", "/bin/sh", "-c", "exit 0"]).expect("a run under present");

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    std::fs::write(
        sandbox
            .path()
            .join("admission")
            .join("presence_override.json"),
        serde_json::json!({
            "schema": "blut.presence-override/v1",
            "state": "away",
            "set_unix_ms": now,
            "until_unix_ms": now + 600_000,
            "by": "test",
        })
        .to_string(),
    )
    .unwrap();
    blut(&["run", "--", "/bin/sh", "-c", "exit 0"]).expect("a run under away");

    let admitted: Vec<String> = sandbox
        .jobs()
        .iter()
        .flat_map(|job| status_lines(job))
        .filter(|line| line["kind"] == "stage_admitted")
        .map(|line| line["profile"].as_str().unwrap_or("-").to_string())
        .collect();
    assert_eq!(admitted, ["present", "away"], "{}", sandbox.all_status());

    blut::broker::history::ingest(&sandbox.path().join("jobs")).unwrap();
    let mut samples = blut::broker::history::read_samples().unwrap();
    samples.sort_by_key(|s| s.finished_unix_ms);
    let profiles: Vec<&str> = samples.iter().map(|s| s.profile.as_str()).collect();
    assert_eq!(profiles, ["present", "away"]);
}
