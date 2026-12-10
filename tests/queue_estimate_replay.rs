// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue finish estimates (#141, P141-estimate) replayed over a recorded
//! queue: tests/fixtures/queue_replay/synthetic, hand-built in the shape of a
//! real record (its README.md tells the story). Eight batch `cargo build`
//! jobs share a two-slot `build` pool, the even ones run a `cargo test` node
//! after their build, and a ci job is held by the ambient rule `load-high`.
//!
//! The record is cut at T = first submit + 5 min: `AdmissionState::replay`
//! rebuilds the queue as it stood then, the history keeps only the samples
//! that had finished by then, and each estimate is compared with the
//! recorded finish. A CLI smoke test runs `blut queue estimate` through
//! `blut::cli::run_from` in a child process (this test binary re-executed),
//! so its stdout can be read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use blut::broker::estimate::{AdmissionState, ESTIMATE_SCHEMA, estimate_queue};
use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::queue::Estimate;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURE: &str = "tests/fixtures/queue_replay/synthetic";
/// The first job's submission (2026-12-01T12:00:00Z).
const FIRST_SUBMIT: u64 = 1_796_126_400_000;
/// Where the record is cut.
const T: u64 = FIRST_SUBMIT + 300_000;
const CI_JOB: &str = "20261201-120105-000000009";
const CHILD_ARGS_ENV: &str = "BLUT_ESTIMATE_TEST_CLI_ARGS";
const BEGIN: &str = "ESTIMATE-CLI-BEGIN";
const END: &str = "ESTIMATE-CLI-END";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

/// Holds the test lock and points every state directory at a temp dir
/// (`broker` is the broker config to use), restoring the environment on
/// drop.
struct Sandbox {
    _dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new(broker: Option<PathBuf>) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("jobs")).unwrap();
        let broker = broker.unwrap_or_else(|| root.join("no-broker.toml"));
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", broker.into()),
            ("BLUT_BOOT_ID", "boot-1".into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises every test in this binary.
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
        for (key, value) in &self.saved {
            // SAFETY: still under TEST_LOCK.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// The fixture's duration history as it stood at `at`: the samples of runs
/// that had finished by then.
fn samples_until(at: u64) -> Vec<DurationSample> {
    let body = std::fs::read_to_string(fixture().join("durations.jsonl")).unwrap();
    let all: Vec<DurationSample> = body
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("a duration sample"))
        .collect();
    assert_eq!(all.len(), 31, "18 older runs and 13 from the record");
    all.into_iter()
        .filter(|s| s.finished_unix_ms <= at)
        .collect()
}

/// When each node of the record finished (its `stage_end`).
fn recorded_finishes() -> BTreeMap<(String, u32), u64> {
    let mut out = BTreeMap::new();
    for entry in std::fs::read_dir(fixture().join("jobs")).unwrap() {
        let dir = entry.unwrap().path();
        let job = dir.file_name().unwrap().to_string_lossy().to_string();
        let body = std::fs::read_to_string(dir.join("status.jsonl")).unwrap();
        for line in body.lines().filter(|l| !l.trim().is_empty()) {
            let event: serde_json::Value = serde_json::from_str(line).unwrap();
            if event["kind"] == "stage_end" {
                let node = u32::try_from(event["node_idx"].as_u64().unwrap()).unwrap();
                out.insert((job.clone(), node), event["at_ms"].as_u64().unwrap());
            }
        }
    }
    assert_eq!(out.len(), 13, "8 builds, 4 tests and the ci suite");
    out
}

fn replay_at(at: u64) -> blut::broker::estimate::QueueEstimate {
    let cfg = blut::config::broker::load().expect("the fixture broker.toml reads");
    let state = AdmissionState::replay(
        &cfg,
        &fixture().join("admission"),
        &fixture().join("jobs"),
        at,
    )
    .expect("the record replays");
    estimate_queue(state, &samples_until(at), at)
}

#[test]
fn estimates_at_five_minutes_match_the_recorded_finishes() {
    let _sb = Sandbox::new(Some(fixture().join("broker.toml")));
    let est = replay_at(T);
    let recorded = recorded_finishes();
    let history = samples_until(T);
    assert_eq!(est.now_unix_ms, T);
    assert_eq!(est.jobs.len(), 9, "every job was submitted by T");

    let (mut known, mut no_history, mut blocked) = (0, 0, 0);
    for job in &est.jobs {
        for node in &job.nodes {
            let at = recorded[&(job.job_id.clone(), node.idx)];
            let what = format!("{}/{} {}", job.job_id, node.idx, node.workload);
            match &node.estimate {
                Estimate::Known { samples, .. } => {
                    assert!(*samples >= 3, "{what}");
                    let finish = node.finish_unix_ms.unwrap_or_else(|| panic!("{what}"));
                    let tolerance = (at - T) / 5;
                    assert!(
                        finish.abs_diff(at) <= tolerance,
                        "{what}: estimated {} s after T, recorded {} s (tolerance {} s)",
                        (finish - T) / 1000,
                        (at - T) / 1000,
                        tolerance / 1000
                    );
                    assert!(node.finish_p80_unix_ms >= node.finish_unix_ms, "{what}");
                    assert!(!node.lower_bound, "{what}");
                    known += 1;
                }
                Estimate::NoHistory {
                    samples,
                    min_samples,
                } => {
                    let on_record = history
                        .iter()
                        .filter(|s| s.workload == node.workload && s.outcome == SampleOutcome::Done)
                        .count();
                    assert_eq!((*samples as usize, *min_samples), (on_record, 3), "{what}");
                    assert_eq!(node.samples, *samples, "{what}");
                    assert!(node.lower_bound, "{what}");
                    let finish = node.finish_unix_ms.unwrap_or_else(|| panic!("{what}"));
                    assert!(finish <= at, "{what}: a lower bound past the finish");
                    no_history += 1;
                }
                Estimate::Blocked { rule } => {
                    assert_eq!((job.job_id.as_str(), rule.as_str()), (CI_JOB, "load-high"));
                    assert!(
                        node.estimate
                            .to_string()
                            .starts_with("blocked by load-high"),
                        "{}",
                        node.estimate
                    );
                    assert_eq!(
                        (
                            node.start_unix_ms,
                            node.finish_unix_ms,
                            node.finish_p80_unix_ms
                        ),
                        (None, None, None),
                        "{what}: no time while held"
                    );
                    assert_eq!(node.samples, 5, "the count survives the block");
                    blocked += 1;
                }
                other => panic!("{what}: {other:?}"),
            }
        }
    }
    assert_eq!(
        (known, no_history, blocked),
        (8, 4, 1),
        "every build known, every test without history, the ci suite blocked"
    );

    for job in &est.jobs {
        let last = recorded
            .iter()
            .filter(|((id, _), _)| *id == job.job_id)
            .map(|(_, at)| *at)
            .max()
            .unwrap();
        let has_test = job.nodes.iter().any(|n| n.workload == "cargo test");
        if job.job_id == CI_JOB {
            assert_eq!(job.finish_unix_ms, None);
            assert!(!job.is_lower_bound);
            assert_eq!(job.blocked_by.as_deref(), Some("load-high"));
        } else if has_test {
            let finish = job.finish_unix_ms.expect("a lower bound");
            assert!(job.is_lower_bound, "{}", job.job_id);
            assert!(
                finish <= last,
                "{}: a lower bound past the finish",
                job.job_id
            );
        } else {
            let finish = job.finish_unix_ms.expect("a finish");
            assert!(!job.is_lower_bound, "{}", job.job_id);
            assert!(finish.abs_diff(last) <= (last - T) / 5, "{}", job.job_id);
            assert!(job.finish_p80_unix_ms >= job.finish_unix_ms);
        }
    }
}

#[test]
fn the_replay_holds_only_jobs_live_at_the_cut() {
    let _sb = Sandbox::new(Some(fixture().join("broker.toml")));
    assert!(
        replay_at(FIRST_SUBMIT - 1).jobs.is_empty(),
        "nothing submitted yet"
    );
    assert!(
        replay_at(FIRST_SUBMIT + 3_600_000).jobs.is_empty(),
        "everything finished"
    );
    // At 20 min the first four builds are done, two run and two wait.
    let mid = replay_at(FIRST_SUBMIT + 1_200_000);
    let ids: Vec<&str> = mid.jobs.iter().map(|j| j.job_id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "20261201-120040-000000005",
            "20261201-120050-000000006",
            "20261201-120100-000000007",
            "20261201-120105-000000009",
            "20261201-120110-000000008",
        ]
    );
}

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(
        blut::framework::cookbook::Registry::new(),
        args,
    ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

fn run_cli(args: &[&str]) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
        .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    assert!(
        out.status.success(),
        "blut {args:?} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string())
        .unwrap_or_else(|| panic!("no CLI output between the markers:\n{stdout}"))
}

#[test]
fn the_cli_prints_an_empty_queue_as_text_and_json() {
    let _sb = Sandbox::new(None);
    assert_eq!(
        run_cli(&["blut", "queue", "estimate"]),
        "no live jobs in the queue\n"
    );
    let json: serde_json::Value =
        serde_json::from_str(&run_cli(&["blut", "queue", "estimate", "--json"])).unwrap();
    assert_eq!(json["schema"], ESTIMATE_SCHEMA);
    assert_eq!(json["jobs"], serde_json::json!([]));
    assert!(json["now_unix_ms"].as_u64().is_some_and(|ms| ms > T));
}

#[test]
fn an_unknown_job_is_an_error() {
    let _sb = Sandbox::new(None);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let err = rt
        .block_on(blut::cli::run_from(
            blut::framework::cookbook::Registry::new(),
            ["blut", "queue", "estimate", "--job", "nope"].map(String::from),
        ))
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("no live job matches 'nope'"),
        "{err:#}"
    );
    assert_eq!(blut::cli::exit_code_of(&err), 1);
}
