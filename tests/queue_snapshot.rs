// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The queue snapshot (#145, P145-reader) over fixture job directories and a
//! fixture admission dir (tests/fixtures/queue):
//!
//! - job A (queued): a done node, a node held by an ambient rule (its
//!   `stage_begin` precedes its `stage_held`, the executor's real order) with
//!   a waiting ledger ticket, and a pending node;
//! - job B (running): a running node with a ledger lease on the `licence`
//!   pool and usage samples, a node waiting its turn, a failed node and its
//!   `upstream_failed` dependant;
//! - job C (paused): a running node that was paused and a node held by its
//!   pause hold, with pause records and a waiting ticket;
//! - job D (done), shown only with `all`; its one run is the duration history
//!   of `make test`.
//!
//! The ledger entries are live because this test holds their `.lock` files,
//! as the process that filed them would. The snapshot and the `blut queue
//! status` table are checked against goldens
//! (tests/fixtures/queue/snapshot.json and status.txt), at a fixed time.
//! The CLI runs `blut::cli::run_from` in a child process (this test binary
//! re-executed) so its stdout can be read.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use blut::queue::{SnapshotOptions, render};
use blut_types::admission::ResourceNeeds;
use blut_types::queue::{Estimate, JobQueueState, NodeQueueState, QueueSnapshot};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURES: &str = "tests/fixtures/queue";
const SNAPSHOT_GOLDEN: &str = include_str!("fixtures/queue/snapshot.json");
const TABLE_GOLDEN: &str = include_str!("fixtures/queue/status.txt");
const CHILD_ARGS_ENV: &str = "BLUT_QUEUE_TEST_CLI_ARGS";
const BEGIN: &str = "QUEUE-CLI-BEGIN";
const END: &str = "QUEUE-CLI-END";

/// `at_ms` base of the fixtures (2026-12-01T10:00:00Z).
const T: u64 = 1_796_119_200_000;
/// The time the snapshots are taken at.
const NOW: u64 = T + 900_000;
const JOB_A: &str = "20261201-100000-000000001";
const JOB_B: &str = "20261201-100500-000000002";
const JOB_C: &str = "20261201-101000-000000003";
const JOB_D: &str = "20261130-090000-000000004";

/// Holds the test lock and the ledger entries' locks, and points every state
/// directory at a copy of the fixtures in a temp dir, restoring the
/// environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _entry_locks: Vec<File>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURES);
        copy_tree(&fixtures.join("jobs"), &root.join("jobs"));
        copy_tree(&fixtures.join("admission"), &root.join("admission"));
        std::fs::copy(fixtures.join("broker.toml"), root.join("broker.toml")).unwrap();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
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
            ("BLUT_OUTSIDE_DIR", root.join("outside").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises every test in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        let entry_locks = hold_entry_locks(&root.join("admission"));
        Self {
            dir,
            saved,
            _entry_locks: entry_locks,
            _lock: lock,
        }
    }

    fn jobs(&self) -> PathBuf {
        self.dir.path().join("jobs")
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

/// Lock every ledger entry's `<stem>.lock`, as the live process that filed
/// it would: the ledger counts an entry alive while its lock is held.
fn hold_entry_locks(admission: &Path) -> Vec<File> {
    let mut held = Vec::new();
    for sub in ["tickets", "leases"] {
        for entry in std::fs::read_dir(admission.join(sub)).unwrap() {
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
    assert_eq!(held.len(), 3, "two tickets and a lease");
    held
}

/// Every path under `dir` with its kind, length, modification time and
/// content.
fn tree(dir: &Path) -> BTreeMap<PathBuf, (bool, u64, Option<SystemTime>, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            let meta = std::fs::metadata(&path).unwrap();
            let body = if meta.is_dir() {
                stack.push(path.clone());
                Vec::new()
            } else {
                std::fs::read(&path).unwrap()
            };
            out.insert(
                path.strip_prefix(dir).unwrap().to_path_buf(),
                (meta.is_dir(), meta.len(), meta.modified().ok(), body),
            );
        }
    }
    out
}

/// The snapshot of every fixture job at [`NOW`], with the host name fixed.
fn fixture_snapshot() -> QueueSnapshot {
    let mut snap =
        blut::queue::snapshot_with(SnapshotOptions::new().with_all(true).at_unix_ms(NOW))
            .expect("the fixture queue reads");
    snap.host = "fixture-host".into();
    snap
}

fn node(snap: &QueueSnapshot, job: &str, idx: u32) -> blut_types::queue::QueueNode {
    snap.jobs
        .iter()
        .find(|j| j.job_id == job)
        .and_then(|j| j.nodes.iter().find(|n| n.idx == idx))
        .unwrap_or_else(|| panic!("node {job}/{idx} is in the snapshot"))
        .clone()
}

fn golden_eq(name: &str, golden: &str, actual: &str) {
    let golden = golden.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "{name} differs from its golden in {FIXTURES}; update it only if the change is \
         intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

#[test]
fn the_snapshot_matches_its_golden() {
    let _sb = Sandbox::new();
    let snap = fixture_snapshot();
    let json = format!("{}\n", serde_json::to_string_pretty(&snap).unwrap());
    golden_eq("snapshot.json", SNAPSHOT_GOLDEN, &json);
    let back: QueueSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(back, snap, "the snapshot round-trips");
}

#[test]
fn the_status_table_matches_its_golden() {
    let _sb = Sandbox::new();
    golden_eq(
        "status.txt",
        TABLE_GOLDEN,
        &render::table(&fixture_snapshot()),
    );
}

#[test]
fn states_holds_needs_and_estimates_come_from_the_records() {
    let _sb = Sandbox::new();
    let snap = fixture_snapshot();
    let jobs: Vec<(&str, JobQueueState)> = snap
        .jobs
        .iter()
        .map(|j| (j.job_id.as_str(), j.state))
        .collect();
    assert_eq!(
        jobs,
        [
            (JOB_A, JobQueueState::Queued),
            (JOB_B, JobQueueState::Running),
            (JOB_C, JobQueueState::Paused),
            (JOB_D, JobQueueState::Done),
        ],
        "live jobs in submission order, then the finished ones"
    );
    let states: Vec<(&str, u32, NodeQueueState)> = snap
        .jobs
        .iter()
        .flat_map(|j| j.nodes.iter().map(|n| (j.job_id.as_str(), n.idx, n.state)))
        .collect();
    assert_eq!(
        states,
        [
            (JOB_A, 0, NodeQueueState::Done),
            (JOB_A, 1, NodeQueueState::Held),
            (JOB_A, 2, NodeQueueState::Pending),
            (JOB_B, 0, NodeQueueState::Running),
            (JOB_B, 1, NodeQueueState::Queued),
            (JOB_B, 2, NodeQueueState::Failed),
            (JOB_B, 3, NodeQueueState::UpstreamFailed),
            (JOB_C, 0, NodeQueueState::Paused),
            (JOB_C, 1, NodeQueueState::Paused),
            (JOB_D, 0, NodeQueueState::Done),
        ]
    );

    // Held after it began: the rule, its reading and its limit; its ledger
    // ticket is first in the queue; its needs are the plan's.
    let held = node(&snap, JOB_A, 1);
    let reasons: Vec<String> = held.held_by.iter().map(ToString::to_string).collect();
    assert_eq!(
        reasons,
        ["held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)"]
    );
    assert_eq!(held.queue_position, Some(1));
    assert_eq!(
        held.elapsed_ms,
        Some(NOW - (T + 5_000)),
        "waiting since it began"
    );
    assert_eq!(
        held.needs,
        Some(
            "cpu=4,ram=16G,gpu=1,vram=8G"
                .parse::<ResourceNeeds>()
                .unwrap()
        )
    );
    assert_eq!(held.label.as_deref(), Some("train fold 1"));

    // The pause hold reads as paused, behind the ambient hold in the queue.
    let paused = node(&snap, JOB_C, 1);
    assert_eq!(
        paused
            .held_by
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>(),
        ["held by paused - maintenance"]
    );
    assert_eq!(paused.queue_position, Some(2));

    // The running node: its grant, its last usage sample and no queue place.
    let running = node(&snap, JOB_B, 0);
    assert_eq!(running.elapsed_ms, Some(NOW - (T + 301_500)));
    assert_eq!(running.granted.as_ref().map(|g| g.cpu_millis), Some(2000));
    let seen = running.observed.expect("usage sampled");
    assert_eq!(
        (seen.rss_bytes, seen.sampled_unix_ms),
        (Some(3 << 30), T + 850_000)
    );
    assert_eq!(running.queue_position, None);

    // Too few runs for any estimate; `make test` has the one run of job D.
    for job in &snap.jobs {
        for n in &job.nodes {
            assert!(
                matches!(n.estimate, Estimate::NoHistory { .. }),
                "{}/{}: {:?}",
                job.job_id,
                n.idx,
                n.estimate
            );
        }
    }
    assert_eq!(running.estimate, Estimate::no_history(1, 3));
    assert_eq!(held.estimate, Estimate::no_history(0, 3));

    // The pool usage is the ledger's: the running node's lease holds a slot.
    let pools: Vec<(&str, u32, u32)> = snap
        .pools
        .iter()
        .map(|p| (p.name.as_str(), p.capacity, p.used))
        .collect();
    assert_eq!(pools, [("licence", 2, 1)]);
}

#[test]
fn options_select_live_jobs_or_one_job() {
    let sb = Sandbox::new();
    let at = |opts: SnapshotOptions| {
        blut::queue::snapshot_with(opts.at_unix_ms(NOW))
            .map(|s| s.jobs.into_iter().map(|j| j.job_id).collect::<Vec<_>>())
    };
    assert_eq!(
        at(SnapshotOptions::new()).unwrap(),
        [JOB_A, JOB_B, JOB_C],
        "finished jobs only with all"
    );
    assert_eq!(
        blut::queue::snapshot()
            .unwrap()
            .jobs
            .iter()
            .map(|j| j.job_id.as_str())
            .collect::<Vec<_>>(),
        [JOB_A, JOB_B, JOB_C]
    );
    assert_eq!(
        at(SnapshotOptions::new().with_job("20261201-1010")).unwrap(),
        [JOB_C]
    );
    assert_eq!(
        at(SnapshotOptions::new().with_job(JOB_D)).unwrap(),
        [JOB_D],
        "a finished job by id"
    );
    // R2.3: a prefix shorter than the minute (13 characters) names no job,
    // though it begins three, since the judge reads no shorter one.
    let short = at(SnapshotOptions::new().with_job("20261201")).unwrap_err();
    assert!(short.to_string().contains("no job matches"), "{short}");
    let missing = at(SnapshotOptions::new().with_job("nope")).unwrap_err();
    assert!(missing.to_string().contains("no job matches"), "{missing}");
    assert!(
        !sb.jobs().join("nope").exists(),
        "reading creates no job dir"
    );
}

#[test]
fn reading_leaves_the_jobs_tree_unchanged() {
    let sb = Sandbox::new();
    let before = tree(&sb.jobs());
    fixture_snapshot();
    blut::queue::snapshot().unwrap();
    let _ = blut::queue::snapshot_with(SnapshotOptions::new().with_job("missing-job"));
    run_cli(&["blut", "queue", "status", "--all"]);
    run_cli(&["blut", "queue", "view"]);
    assert_eq!(tree(&sb.jobs()), before);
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
        blut::framework::cookbook::Catalog::new(),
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
    let body = stdout
        .split_once(&format!("\n{BEGIN}\n"))
        .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
        .map(|(body, _)| body.to_string());
    body.unwrap_or_else(|| panic!("no CLI output between the markers:\n{stdout}"))
}

#[test]
fn the_cli_prints_the_snapshot_the_table_and_the_view() {
    let _sb = Sandbox::new();
    let json = run_cli(&["blut", "queue", "status", "--json", "--all"]);
    let snap: QueueSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(snap.schema, blut_types::queue::QUEUE_SCHEMA);
    let ids: Vec<&str> = snap.jobs.iter().map(|j| j.job_id.as_str()).collect();
    assert_eq!(ids, [JOB_A, JOB_B, JOB_C, JOB_D]);
    let expected = fixture_snapshot();
    for (got, want) in snap.jobs.iter().zip(&expected.jobs) {
        let states = |j: &blut_types::queue::QueueJob| {
            j.nodes
                .iter()
                .map(|n| (n.idx, n.state, n.held_by.clone(), n.queue_position))
                .collect::<Vec<_>>()
        };
        assert_eq!(states(got), states(want), "{}", got.job_id);
    }

    let one = run_cli(&["blut", "queue", "status", "--job", JOB_C]);
    let mut lines = one.lines();
    assert!(
        lines.next().unwrap().starts_with("JOB "),
        "a table header:\n{one}"
    );
    assert!(lines.next().unwrap().starts_with(JOB_C), "{one}");
    assert!(one.contains("held by paused - maintenance"), "{one}");

    let view = run_cli(&["blut", "queue", "view"]);
    assert!(view.starts_with("blut queue on "), "{view}");
    assert!(view.contains("held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)"));
    assert!(view.ends_with(&format!("{}\n", render::FOOTER)), "{view}");
}

#[test]
fn an_unknown_job_is_an_error() {
    let _sb = Sandbox::new();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let err = rt
        .block_on(blut::cli::run_from(
            blut::framework::cookbook::Catalog::new(),
            ["blut", "queue", "status", "--job", "nope"].map(String::from),
        ))
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("no job matches 'nope'"),
        "{err:#}"
    );
    assert_eq!(blut::cli::exit_code_of(&err), 1);
}

#[test]
fn outside_jobs_show_in_the_text_views_and_never_in_the_snapshot() {
    let sb = Sandbox::new();
    let pid = std::process::id().to_string();
    let secret = "/home/someone/private-project/secret-plan";
    run_cli(&[
        "blut",
        "queue",
        "outside",
        "wait",
        "--id",
        "w1",
        "--pool",
        "oneoff",
        "--pid",
        &pid,
        "--cwd",
        secret,
        "--",
        "cargo",
        "test",
        "-p",
        "secret-crate",
    ]);
    run_cli(&[
        "blut",
        "queue",
        "outside",
        "wait",
        "--id",
        "r1",
        "--pool",
        "wd",
        "--pid",
        &pid,
        "--cwd",
        "/mnt/4tb/tmp/blut-worktrees/feat",
        "--",
        "cargo",
        "build",
    ]);
    run_cli(&[
        "blut", "queue", "outside", "run", "--id", "r1", "--pool", "wd", "--pid", &pid, "--slot",
        "wd-slot2",
    ]);
    assert!(sb.dir.path().join("outside").join("w1.wait.json").exists());

    let table = run_cli(&["blut", "queue", "status", "--all"]);
    let (queue, outside) = table
        .split_once(render::OUTSIDE_HEADING)
        .unwrap_or_else(|| panic!("no outside section:\n{table}"));
    assert!(queue.contains(JOB_A), "{table}");
    assert!(outside.contains("POOL"), "{table}");
    let waiting = outside.lines().find(|l| l.starts_with("oneoff")).unwrap();
    assert!(waiting.contains("waiting"), "{waiting}");
    assert!(waiting.contains("private-project/secret-plan"), "{waiting}");
    assert!(waiting.contains("cargo test -p secret-crate"), "{waiting}");
    let running = outside.lines().find(|l| l.starts_with("wd")).unwrap();
    assert!(running.contains("running"), "{running}");
    assert!(running.contains("blut/feat"), "{running}");

    let view = run_cli(&["blut", "queue", "view"]);
    let at = view.find(render::OUTSIDE_HEADING).expect("view shows them");
    assert!(at < view.find(render::FOOTER).unwrap(), "{view}");

    // Not in the snapshot: its JSON, one job's table, and the library's
    // snapshot (what the web sidecar's queue export reads) name none.
    let json = run_cli(&["blut", "queue", "status", "--json", "--all"]);
    let one = run_cli(&["blut", "queue", "status", "--job", JOB_C]);
    let snap = serde_json::to_string(
        &blut::queue::snapshot_with(SnapshotOptions::new().with_all(true)).unwrap(),
    )
    .unwrap();
    for text in [&json, &one, &snap] {
        for word in ["secret", "w1", "wd-slot2", "cargo build"] {
            assert!(!text.contains(word), "{word} in {text}");
        }
    }

    let list = run_cli(&["blut", "queue", "outside", "list", "--json"]);
    let list: serde_json::Value = serde_json::from_str(&list).unwrap();
    assert_eq!(list["schema"], "blut.outside-jobs/v1");
    let states: Vec<&str> = list["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| j["state"].as_str().unwrap())
        .collect();
    assert_eq!(states, ["waiting", "running"]);

    run_cli(&[
        "blut", "queue", "outside", "end", "--id", "r1", "--pid", &pid, "--exit", "-1",
    ]);
    let table = run_cli(&["blut", "queue", "status"]);
    assert!(table.contains("ended (-1)"), "{table}");
}
