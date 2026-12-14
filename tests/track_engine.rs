// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The built-in tracker's store (EX-track-store), through the public CLI and
//! the public lineage API:
//!
//! - a command node's `BLUT_*` lines reach `track/metrics.jsonl` and
//!   `track/params.jsonl` through S4-env's output pump, and the lineage index;
//!   the node gets `BLUT_RUN_UID` and `BLUT_TRACK`; no variable's value is
//!   recorded; the finite summary values reach `RunEnded.metrics`;
//! - a bare `blut run` that prints no `BLUT_` line leaves no `track/`
//!   directory and no params rows, and one that does gets no engine params;
//! - a progress bar redrawn on stderr gives `StageStep`s with `step` and
//!   `total`, at most one a second, and no track file;
//! - with `LAMU_STATUS_MAX_MB=1` the early points, rotated out of
//!   `status.jsonl`, are still in the track file;
//! - step 3000 and epoch 3 are stored apart.
//!
//! Each `blut` runs in a child process (this test binary re-executed) whose
//! environment is exactly the one the test builds: every state directory in a
//! temp dir, containment off. Linux only: the commands are `sh` scripts.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use blut::framework::cookbook::Registry;
use blut::lineage_db::LineageDb;
use serde_json::Value;

const CHILD_ARGS_ENV: &str = "BLUT_TRACK_ENGINE_TEST_CLI_ARGS";
const BEGIN: &[u8] = b"<<track-engine-cli-begin>>\n";
const END: &[u8] = b"<<track-engine-cli-end>>";

/// How long one `blut` child may run.
const CHILD_TIMEOUT: Duration = Duration::from_secs(180);

/// A value that must never be recorded.
const SENTINEL: &str = "s3cr3t-track-sentinel";

/// The host's queue: room for any one command.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0
"#;

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`
/// between two markers on stdout, then exit with its exit code. A no-op in a
/// normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let argv: Vec<String> = std::iter::once("blut".to_string()).chain(args).collect();
    let mut out = std::io::stdout();
    out.write_all(BEGIN).unwrap();
    out.flush().unwrap();
    let result = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(Registry::new(), argv));
    let code = result.as_ref().err().map_or(0, blut::cli::exit_code_of);
    if let Err(error) = &result {
        eprintln!("child error: {error:#}");
    }
    let mut out = std::io::stdout();
    out.write_all(END).unwrap();
    out.flush().unwrap();
    std::process::exit(code);
}

/// What one `blut` child did.
struct Ran {
    code: i32,
    stdout: Vec<u8>,
    stderr: String,
}

impl std::fmt::Debug for Ran {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "exit {}; stdout:\n{}\nstderr:\n{}",
            self.code,
            String::from_utf8_lossy(&self.stdout[..self.stdout.len().min(2000)]),
            self.stderr
        )
    }
}

/// A temp dir holding every state directory, and the exact environment each
/// child gets.
struct Host {
    dir: tempfile::TempDir,
    env: Vec<(String, OsString)>,
}

impl Host {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work", "tmp", "data"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let mut host = Self {
            dir,
            env: Vec::new(),
        };
        for (key, sub) in [
            ("HOME", "home"),
            ("TMPDIR", "tmp"),
            ("BLUT_HOME", "blut-home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ] {
            host.set(key, root.join(sub));
        }
        host.set("PATH", std::env::var_os("PATH").unwrap_or_default());
        host.set("BLUT_BOOT_ID", "track-engine-boot");
        host.set("BLUT_NO_CONTAIN", "1");
        host.set("CUDA_VISIBLE_DEVICES", "");
        host
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn set(&mut self, key: &str, value: impl Into<OsString>) {
        self.env.retain(|(k, _)| k != key);
        self.env.push((key.to_string(), value.into()));
    }

    /// Write `body` into the work directory and return its path.
    fn write(&self, name: &str, body: &str) -> String {
        let path = self.path().join("work").join(name);
        std::fs::write(&path, body).unwrap();
        path.to_str().unwrap().to_string()
    }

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

    /// Run `blut <args>` in a child process, in the work directory.
    fn blut(&self, args: &[&str]) -> Ran {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env_clear()
            .envs(self.env.iter().map(|(k, v)| (k, v)))
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .current_dir(self.path().join("work"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let out = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stdout.read_to_end(&mut buf).unwrap();
            buf
        });
        let err = std::thread::spawn(move || {
            let mut buf = Vec::new();
            stderr.read_to_end(&mut buf).unwrap();
            buf
        });
        let deadline = Instant::now() + CHILD_TIMEOUT;
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("blut {args:?} ran longer than {CHILD_TIMEOUT:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let out = out.join().unwrap();
        let stderr = String::from_utf8_lossy(&err.join().unwrap()).into_owned();
        let start = find(&out, BEGIN)
            .map(|at| at + BEGIN.len())
            .unwrap_or_else(|| panic!("blut {args:?}: no begin marker; stderr:\n{stderr}"));
        let end = rfind(&out, END)
            .filter(|&end| end >= start)
            .unwrap_or_else(|| panic!("blut {args:?}: no end marker; stderr:\n{stderr}"));
        Ran {
            code: status.code().expect("the child exited"),
            stdout: out[start..end].to_vec(),
            stderr,
        }
    }

    /// [`Host::blut`], which must succeed, and the one job directory it
    /// created.
    fn blut_job(&self, args: &[&str]) -> PathBuf {
        let before = self.jobs();
        let ran = self.blut(args);
        assert_eq!(ran.code, 0, "{ran:?}");
        let mut new: Vec<PathBuf> = self
            .jobs()
            .into_iter()
            .filter(|job| !before.contains(job))
            .collect();
        assert_eq!(new.len(), 1, "one new job: {new:?}\n{ran:?}");
        new.pop().unwrap()
    }

    /// The lineage index, when one was written.
    fn lineage(&self) -> Option<LineageDb> {
        LineageDb::open_read_only_at(self.path().join("data").join("lineage.db")).unwrap()
    }

    /// The run ledger's records.
    fn ledger(&self) -> Vec<Value> {
        std::fs::read_to_string(self.path().join("data").join("run-ledger.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn rfind(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn job_id(job: &Path) -> String {
    job.file_name().unwrap().to_string_lossy().into_owned()
}

/// The records of one of `job`'s track files.
fn track(job: &Path, file: &str) -> Vec<Value> {
    std::fs::read_to_string(job.join("track").join(file))
        .unwrap_or_else(|e| panic!("{file}: {e}"))
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// Every file under `dir`, read as text.
fn all_text(dir: &Path) -> String {
    let mut text = String::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return text;
    };
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            text.push_str(&all_text(&path));
        } else if let Ok(body) = std::fs::read(&path) {
            text.push_str(&String::from_utf8_lossy(&body));
        }
    }
    text
}

/// The `StageStep` updates in `job`'s status files.
fn steps(job: &Path) -> Vec<Value> {
    let mut out = Vec::new();
    for name in ["status.jsonl.1", "status.jsonl"] {
        let Ok(body) = std::fs::read_to_string(job.join(name)) else {
            continue;
        };
        for line in body.lines() {
            let Ok(event) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if event["kind"] == "stage_step" {
                out.push(event["update"].clone());
            }
        }
    }
    out
}

/// A command node run by `plan run`, with a literal variable and a passed one
/// holding the sentinel: its lines reach the track files and the lineage
/// index, the node gets the run's variables, no value is recorded, and the
/// summary's finite values reach `RunEnded.metrics`.
#[test]
fn a_command_node_records_metrics_and_params() {
    let mut host = Host::new();
    host.set("PASSED_VALUE", SENTINEL);
    let seen = host.path().join("work").join("seen.env");
    let script = host.write(
        "train.sh",
        &format!(
            r#"printf 'uid=%s\ntrack=%s\nnode=%s\nstage=%s\n' "$BLUT_RUN_UID" "$BLUT_TRACK" "$BLUT_NODE_IDX" "$BLUT_STAGE_NAME" > '{seen}'
echo 'BLUT_CONTRACT 1'
echo 'BLUT_PARAMS {{"lr":0.1,"model":{{"depth":2}}}}'
echo 'BLUT_METRIC {{"step":1,"loss":2.5}}'
echo 'plain output'
echo 'BLUT_METRIC {{"step":2,"loss":1.25}}'
echo 'BLUT_SUMMARY {{"best_acc":0.4,"final_loss":NaN}}'
"#,
            seen = seen.display()
        ),
    );
    // The plan `blut run` would run, with a literal variable added.
    let dry = host.blut(&[
        "run",
        "--dry-run",
        "--env-pass",
        "PASSED_VALUE",
        "--",
        "sh",
        &script,
    ]);
    assert_eq!(dry.code, 0, "{dry:?}");
    let mut spec: Value = serde_json::from_slice(&dry.stdout).unwrap();
    spec["nodes"][0]["args"]["env"] = serde_json::json!({ "LITERAL_SECRET": SENTINEL });
    let spec_path = host.write("plan.json", &spec.to_string());

    let job = host.blut_job(&["plan", "run", &spec_path]);
    let id = job_id(&job);

    let seen = std::fs::read_to_string(seen).unwrap();
    assert_eq!(
        seen,
        format!("uid={id}\ntrack=1\nnode=0\nstage=command\n"),
        "the node's variables"
    );

    let metrics = track(&job, "metrics.jsonl");
    let points: Vec<&Value> = metrics.iter().filter(|r| r["kind"] == "metric").collect();
    assert_eq!(points.len(), 2, "{metrics:?}");
    assert_eq!(points[0]["seq"], 0);
    assert_eq!(points[1]["seq"], 1);
    assert_eq!(points[1]["values"]["loss"], 1.25);
    assert_eq!(points[0]["stage"], "command");
    assert!(metrics.iter().any(|r| r["kind"] == "summary"));

    let params = track(&job, "params.jsonl");
    let engine: Vec<&Value> = params.iter().filter(|r| r["origin"] == "engine").collect();
    assert_eq!(engine.len(), 1, "one engine record per node: {params:?}");
    assert_eq!(engine[0]["node_idx"], 0);
    assert_eq!(engine[0]["params"]["blut.class"], "batch");
    assert!(engine[0]["params"]["command.argv"].is_array());
    let trainer: Vec<&Value> = params.iter().filter(|r| r["origin"] == "trainer").collect();
    assert_eq!(trainer.len(), 1);
    assert_eq!(trainer[0]["params"]["model.depth"], 2);

    // No variable's value anywhere the tracker writes.
    assert!(!all_text(&job.join("track")).contains(SENTINEL));
    assert!(!all_text(&job.join("track")).contains("LITERAL_SECRET"));

    let db = host.lineage().expect("the job was indexed");
    let rows = db.params(&id).unwrap();
    assert!(
        rows.iter()
            .any(|r| r.key == "lr" && r.origin == "trainer" && r.value == "0.1")
    );
    assert!(
        rows.iter()
            .any(|r| r.key == "blut.class" && r.origin == "engine")
    );
    assert!(rows.iter().all(|r| !r.value.contains(SENTINEL)));
    assert_eq!(
        db.metric_series(&id, "loss").unwrap(),
        [(1, 2.5), (2, 1.25)]
    );
    assert_eq!(
        db.metric_series_stage(&id, "command", "loss").unwrap(),
        [(0, 1, 2.5), (0, 2, 1.25)]
    );
    assert!(
        db.metric_series_stage(&id, "other", "loss")
            .unwrap()
            .is_empty()
    );

    let ended: Vec<Value> = host
        .ledger()
        .into_iter()
        .filter(|r| r["kind"] == "run_ended" && r["run_uid"] == id.as_str())
        .collect();
    assert_eq!(ended.len(), 1, "{:?}", host.ledger());
    assert_eq!(
        ended[0]["metrics"],
        serde_json::json!({ "best_acc": 0.4 }),
        "the finite summary values"
    );
}

/// A bare `blut run` is not a run: no `track/` without `BLUT_` lines, no
/// params rows, and no engine params even when it prints some.
#[test]
fn a_bare_run_records_no_params() {
    let host = Host::new();
    let quiet = host.blut_job(&["run", "--", "true"]);
    assert!(!quiet.join("track").exists());
    let chatty = host.write(
        "chatty.sh",
        "echo hello\necho '{\"not\":\"a control line\"}'\necho 'BLUT_CONTRACT 1'\n",
    );
    let plain = host.blut_job(&["run", "--", "sh", &chatty]);
    assert!(!plain.join("track").exists());
    if let Some(db) = host.lineage() {
        assert!(db.params(&job_id(&quiet)).unwrap().is_empty());
        assert!(db.params(&job_id(&plain)).unwrap().is_empty());
    }

    let metric = host.write(
        "metric.sh",
        "echo 'BLUT_METRIC {\"step\":1,\"loss\":1}'\necho 'BLUT_PARAMS {\"lr\":0.5}'\n",
    );
    let job = host.blut_job(&["run", "--", "sh", &metric]);
    let origins: Vec<Value> = track(&job, "params.jsonl")
        .into_iter()
        .map(|r| r["origin"].clone())
        .collect();
    assert_eq!(origins, ["trainer"], "no engine params for a bare run");
}

/// A bar redrawn on stderr with `\r` is progress: `StageStep {step, total}`
/// at most once a second, no metric named `total`, and no track file.
#[test]
fn a_progress_bar_on_stderr_is_progress_only() {
    let host = Host::new();
    let bar = host.write(
        "bar.sh",
        "i=1\nwhile [ $i -le 25 ]; do\n  printf '\\r%3d%%|##   | %d/25 [00:01<00:02, 9.0it/s]' $((i*4)) $i >&2\n  sleep 0.1\n  i=$((i+1))\ndone\nprintf '\\n' >&2\n",
    );
    let started = Instant::now();
    let job = host.blut_job(&["run", "--", "sh", &bar]);
    let elapsed = started.elapsed();
    assert!(!job.join("track").exists());
    let bars: Vec<Value> = steps(&job)
        .into_iter()
        .filter(|u| u.get("total").is_some())
        .collect();
    assert!(!bars.is_empty(), "the bar went out as steps");
    for update in &bars {
        assert_eq!(update["total"], 25, "{update}");
        assert!(
            update["step"]
                .as_u64()
                .is_some_and(|s| (1..=25).contains(&s))
        );
    }
    // At most one a second, over the whole run.
    let bound = elapsed.as_secs() + 1;
    assert!(
        bars.len() as u64 <= bound,
        "{} bar steps in {elapsed:?}",
        bars.len()
    );
    eprintln!("{} bar steps in {elapsed:?}", bars.len());
    if let Some(db) = host.lineage() {
        let id = job_id(&job);
        assert_eq!(db.final_metric(&id, "total").unwrap(), None);
        assert!(db.metric_series(&id, "total").unwrap().is_empty());
    }
}

/// `status.jsonl` keeps one rotated generation; with a 1 MiB cap a long
/// stream loses its early steps there, and the track file keeps them.
#[test]
fn early_points_survive_status_rotation() {
    let mut host = Host::new();
    host.set("LAMU_STATUS_MAX_MB", "1");
    // The status writer checks its size after half a second without a step,
    // so the chunks are apart by more than that.
    const CHUNKS: usize = 6;
    const LINES: usize = 8000;
    let mut script = String::new();
    for chunk in 0..CHUNKS {
        let mut body = String::new();
        for i in 0..LINES {
            let step = chunk * LINES + i;
            body.push_str(&format!(
                "BLUT_METRIC {{\"step\":{step},\"loss\":0.5,\"a_rather_long_metric_name_to_fill_status\":1.0,\"another_rather_long_metric_name_to_fill_it\":2.0}}\n"
            ));
        }
        let path = host.write(&format!("chunk-{chunk}.txt"), &body);
        script.push_str(&format!("cat '{path}'\nsleep 0.8\n"));
    }
    let script = host.write("stream.sh", &script);
    let job = host.blut_job(&["run", "--", "sh", &script]);
    assert!(job.join("status.jsonl.1").exists(), "status.jsonl rotated");
    let points: Vec<Value> = track(&job, "metrics.jsonl")
        .into_iter()
        .filter(|r| r["kind"] == "metric")
        .collect();
    assert_eq!(points.len(), CHUNKS * LINES);
    assert_eq!(points[0]["step"], 0);
    assert!(
        points
            .windows(2)
            .all(|w| w[1]["seq"].as_u64() > w[0]["seq"].as_u64())
    );
    let early_in_status = steps(&job)
        .iter()
        .any(|u| u["step"].as_u64().is_some_and(|s| s < LINES as u64));
    assert!(
        !early_in_status,
        "the first chunk's steps were rotated out of status.jsonl"
    );
}

/// A step axis and an epoch axis in one node: epoch 3 is not stored at step
/// 3, and the epoch is kept under its own key.
#[test]
fn step_3000_and_epoch_3_are_stored_apart() {
    let dir = tempfile::tempdir().unwrap();
    let job = dir.path().join("job-a");
    std::fs::create_dir_all(job.join("track")).unwrap();
    let lines = [
        r#"{"kind":"metric","v":1,"seq":0,"at_ms":5000,"node_idx":0,"stage":"train","step":3,"source":"metric","values":{"loss":0.9}}"#,
        r#"{"kind":"metric","v":1,"seq":1,"at_ms":6000,"node_idx":0,"stage":"train","step":3000,"source":"metric","values":{"loss":0.1}}"#,
        r#"{"kind":"metric","v":1,"seq":2,"at_ms":7000,"node_idx":0,"stage":"train","epoch":3,"source":"metric","values":{"loss":0.2,"val_r":0.6}}"#,
    ];
    std::fs::write(job.join("track/metrics.jsonl"), lines.join("\n") + "\n").unwrap();
    let rows = blut::framework::lineage::fold_metrics_at(&job).unwrap();
    let at = |step: i64, metric: &str| {
        rows.iter()
            .filter(|r| r.step == step && r.metric == metric)
            .map(|r| r.value)
            .collect::<Vec<_>>()
    };
    assert_eq!(at(3, "loss"), [0.9], "step 3 keeps its own value");
    assert_eq!(at(3000, "loss"), [0.1, 0.2]);
    assert_eq!(at(3000, "val_r"), [0.6]);
    assert_eq!(at(3000, blut::framework::lineage::EPOCH_METRIC), [3.0]);
    assert!(at(3, "val_r").is_empty());
    assert_eq!(at(-1, "loss"), [0.2], "the headline is the last value");
    assert!(at(-1, "epoch").is_empty());
    assert!(
        rows.iter()
            .filter(|r| r.step >= 0)
            .all(|r| r.wall_unix.is_some_and(|w| (5..=7).contains(&w)))
    );
}
