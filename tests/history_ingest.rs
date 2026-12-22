// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Duration history (#141, P141-history): `broker::history::ingest` over
//! fixture job directories (tests/fixtures/history/jobs: plan.json,
//! status.jsonl lines with `at_ms`, provenance.json, launch.json), the
//! samples it records, idempotent re-ingest, `estimate_node`, repository
//! keying, and `blut queue history --json` against its golden
//! (tests/fixtures/history/queue_history.json). Per node (P8,
//! docs/PARTICIPATION.md): samples keyed by node identity, the fallback to
//! calibrated speeds, history from before node identities, `blut queue
//! estimate --node` and `blut node show | calibrate`. Per profile: the
//! profile each run was admitted under, estimates under a profile, the
//! migration of history from before profiles to `unknown`, `--profile`, and
//! placement under each node's profile in force (`--place`, `p2p` builds).
//!
//! The CLI golden runs `blut::cli::run_from` in a child process (this test
//! binary re-executed) so its stdout can be read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

use blut::broker::estimate::{HistorySource, NodeDiskHistory};
use blut::broker::history::{self, EstimateKey, NodeContext};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::history::EstimateBasis;
use blut_types::history::{
    DEFAULT_MIN_SAMPLES, DurationSample, NodeSpeed, SampleOutcome, UNKNOWN_PROFILE,
};
use blut_types::queue::Estimate;

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURES: &str = "tests/fixtures/history";
const GOLDEN: &str = include_str!("fixtures/history/queue_history.json");
const CHILD_ARGS_ENV: &str = "BLUT_HISTORY_TEST_CLI_ARGS";
const BEGIN: &str = "HISTORY-CLI-BEGIN";
const END: &str = "HISTORY-CLI-END";

/// `at_ms` base of the fixtures.
const T: u64 = 1_796_112_000_000;
const REPO: &str = "https://example.org/acme/app.git";
const JOB_A: &str = "20261201-080000-000000001";
const JOB_B: &str = "20261201-090000-000000002";
const JOB_C: &str = "20261201-100000-000000003";
const JOB_D: &str = "20261201-110000-000000004";
/// The node identity the sandbox gives this machine (`$BLUT_NODE_ID`).
const NODE: &str = "host-test0000000000";

/// Holds the test lock and points every state directory into a temp dir,
/// restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NODE_ID", NODE.into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in &vars {
            // SAFETY: TEST_LOCK serialises every test in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        std::fs::create_dir_all(root.join("jobs")).unwrap();
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn jobs(&self) -> PathBuf {
        self.dir.path().join("jobs")
    }

    /// Copy every fixture job into the jobs directory.
    fn with_fixture_jobs(self) -> Self {
        copy_tree(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(FIXTURES)
                .join("jobs"),
            &self.jobs(),
        );
        self
    }

    /// Write `broker.toml` (the path `$BLUT_BROKER_CONFIG` names).
    fn with_broker(self, text: &str) -> Self {
        std::fs::write(self.dir.path().join("absent-broker.toml"), text).unwrap();
        self
    }

    /// Hold presence at `state` (`away` or `present`) for ten minutes.
    fn override_presence(&self, state: &str) {
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let dir = self.dir.path().join("admission");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("presence_override.json"),
            serde_json::json!({
                "schema": "blut.presence-override/v1",
                "state": state,
                "set_unix_ms": now,
                "until_unix_ms": now + 600_000,
                "by": "test",
            })
            .to_string(),
        )
        .unwrap();
    }

    fn history_file(&self) -> PathBuf {
        self.dir
            .path()
            .join("admission")
            .join("history")
            .join("durations.jsonl")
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
            std::fs::copy(entry.path(), &target).unwrap();
        }
    }
}

/// Every path under `root` with its contents (files) and modification time.
fn tree(root: &Path) -> BTreeMap<PathBuf, (Option<Vec<u8>>, SystemTime)> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, (Option<Vec<u8>>, SystemTime)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let meta = std::fs::metadata(&path).unwrap();
            let rel = path.strip_prefix(root).unwrap().to_path_buf();
            if meta.is_dir() {
                out.insert(rel, (None, meta.modified().unwrap()));
                walk(root, &path, out);
            } else {
                out.insert(
                    rel,
                    (
                        Some(std::fs::read(&path).unwrap()),
                        meta.modified().unwrap(),
                    ),
                );
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

/// A one-node done job of `workload` in `repo` that ran `ms` and ended at
/// `T + end`.
fn write_job(jobs: &Path, id: &str, repo: Option<&str>, workload: &str, ms: u64, end: u64) {
    let dir = jobs.join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let plan = serde_json::json!({
        "name": "run",
        "nodes": [{"idx": 0, "stage_name": "command", "args_summary": "", "label": workload}],
        "edges": [],
    });
    std::fs::write(dir.join("plan.json"), plan.to_string()).unwrap();
    let line = |kind: &str, at: u64| {
        serde_json::json!({"kind": kind, "node_idx": 0, "stage_name": "command", "at_ms": T + at})
            .to_string()
    };
    std::fs::write(
        dir.join("status.jsonl"),
        format!(
            "{}\n{}\n",
            line("stage_begin", end - ms),
            line("stage_end", end)
        ),
    )
    .unwrap();
    let mut provenance = serde_json::json!({"blut_build": "0123456789ab", "started_unix": 0});
    if let Some(repo) = repo {
        provenance["repo"] = repo.into();
    }
    std::fs::write(dir.join("provenance.json"), provenance.to_string()).unwrap();
    std::fs::write(dir.join("state"), "done").unwrap();
}

/// [`write_job`], admitted by the host queue under `profile` (the line the
/// ledger writes names the profile in force).
fn write_job_under(jobs: &Path, id: &str, workload: &str, ms: u64, end: u64, profile: &str) {
    write_job(jobs, id, None, workload, ms, end);
    let status = jobs.join(id).join("status.jsonl");
    let body = std::fs::read_to_string(&status).unwrap();
    let (begin, rest) = body.split_once('\n').unwrap();
    let admitted = serde_json::json!({
        "kind": "stage_admitted", "node_idx": 0, "stage_name": "command",
        "waited_ms": 0, "profile": profile, "at_ms": T + end - ms,
    });
    std::fs::write(&status, format!("{begin}\n{admitted}\n{rest}")).unwrap();
}

/// `broker.toml` with presence profiles: `present` caps batch work at half
/// the CPUs, `away` caps nothing.
const PRESENCE: &str = "[presence]\ntick_secs = 10\n\
                        [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"50%\"\n";

fn sorted(mut samples: Vec<DurationSample>) -> Vec<DurationSample> {
    samples.sort_by(|a, b| (&a.job_id, a.node_idx).cmp(&(&b.job_id, b.node_idx)));
    samples
}

fn fixture_samples() -> Vec<DurationSample> {
    vec![
        DurationSample::new(JOB_A, 0, "fetch", SampleOutcome::Done, 3_000, T + 4_500)
            .with_repo(REPO)
            .with_host("builder-1")
            .with_node(NODE)
            .with_class(QueueClass::Ci)
            .with_needs(ResourceNeeds::new().with_cpu_millis(1000))
            .with_queued_ms(500),
        // Placed on worker-7, so not this node; 400 ms of its 5 s were paused.
        DurationSample::new(JOB_A, 1, "command", SampleOutcome::Done, 4_600, T + 9_600)
            .with_label("make test")
            .with_repo(REPO)
            .with_host("worker-7")
            .with_class(QueueClass::Ci),
        // provenance.json from before `repo` was recorded; no launch.json.
        DurationSample::new(
            JOB_B,
            0,
            "command",
            SampleOutcome::Failed,
            3_000,
            T + 23_000,
        )
        .with_label("make lint")
        .with_node(NODE),
        DurationSample::new(
            JOB_C,
            0,
            "command",
            SampleOutcome::Cancelled,
            2_000,
            T + 32_000,
        )
        .with_label("sleep 60")
        .with_repo(REPO)
        .with_host("builder-1")
        .with_node(NODE)
        .with_class(QueueClass::Batch),
    ]
}

#[test]
fn ingest_records_one_sample_per_node_that_ran_to_an_end() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    let before = tree(&sandbox.jobs());

    let added = history::ingest(&sandbox.jobs()).unwrap();

    // The cache hit, the upstream-failed node, the running job, the job
    // without at_ms and the job without plan.json give nothing.
    assert_eq!(added, 4);
    assert_eq!(sorted(history::read_samples().unwrap()), fixture_samples());
    assert_eq!(
        tree(&sandbox.jobs()),
        before,
        "ingest must not write, create or touch anything in the jobs directory"
    );

    // The running job is ingested once it finishes.
    std::fs::write(sandbox.jobs().join(JOB_D).join("state"), "done").unwrap();
    assert_eq!(history::ingest(&sandbox.jobs()).unwrap(), 1);
    let d: Vec<_> = history::read_samples()
        .unwrap()
        .into_iter()
        .filter(|s| s.job_id == JOB_D)
        .collect();
    assert_eq!(
        d,
        [
            DurationSample::new(JOB_D, 0, "command", SampleOutcome::Done, 4_000, T + 44_000)
                .with_label("make test")
                .with_repo(REPO)
                .with_host("builder-1")
                .with_node(NODE)
                .with_class(QueueClass::Ci)
        ]
    );
}

#[test]
fn provenance_without_repo_still_parses() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    let provenance =
        std::fs::read_to_string(sandbox.jobs().join(JOB_B).join("provenance.json")).unwrap();
    assert!(!provenance.contains("repo"), "the fixture predates `repo`");
    history::ingest(&sandbox.jobs()).unwrap();
    let b: Vec<_> = history::read_samples()
        .unwrap()
        .into_iter()
        .filter(|s| s.job_id == JOB_B)
        .collect();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].repo, None);
    assert_eq!(b[0].workload, "make lint");
}

#[test]
fn reingest_is_idempotent() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    assert_eq!(history::ingest(&sandbox.jobs()).unwrap(), 4);
    let recorded = std::fs::read(sandbox.history_file()).unwrap();

    assert_eq!(history::ingest(&sandbox.jobs()).unwrap(), 0);
    assert_eq!(std::fs::read(sandbox.history_file()).unwrap(), recorded);

    // Without the watermark every job is looked at again; nothing is
    // recorded twice.
    std::fs::remove_file(
        sandbox
            .history_file()
            .with_file_name(history::WATERMARK_FILE),
    )
    .unwrap();
    assert_eq!(history::ingest(&sandbox.jobs()).unwrap(), 0);
    assert_eq!(std::fs::read(sandbox.history_file()).unwrap(), recorded);

    // A job whose state is rewritten (a `plan resume` that ends the same
    // way) adds nothing new either.
    std::fs::write(sandbox.jobs().join(JOB_A).join("state"), "done").unwrap();
    assert_eq!(history::ingest(&sandbox.jobs()).unwrap(), 0);

    // A rebuild gives the same samples.
    assert_eq!(history::rebuild(&sandbox.jobs()).unwrap(), 4);
    assert_eq!(sorted(history::read_samples().unwrap()), fixture_samples());
}

#[test]
fn estimates_need_three_done_samples() {
    let sandbox = Sandbox::new();
    let jobs = sandbox.jobs();
    let key = EstimateKey::new(Some(REPO.into()), "sleep 2");
    write_job(
        &jobs,
        "20261202-000000-000000001",
        Some(REPO),
        "sleep 2",
        2_000,
        10_000,
    );
    write_job(
        &jobs,
        "20261202-000000-000000002",
        Some(REPO),
        "sleep 2",
        2_100,
        20_000,
    );
    assert_eq!(history::ingest(&jobs).unwrap(), 2);
    assert_eq!(
        history::estimate_node(&key),
        Estimate::no_history(2, DEFAULT_MIN_SAMPLES)
    );
    assert_eq!(DEFAULT_MIN_SAMPLES, 3);

    write_job(
        &jobs,
        "20261202-000000-000000003",
        Some(REPO),
        "sleep 2",
        1_900,
        30_000,
    );
    write_job(
        &jobs,
        "20261202-000000-000000004",
        Some(REPO),
        "sleep 2",
        2_300,
        40_000,
    );
    write_job(
        &jobs,
        "20261202-000000-000000005",
        Some(REPO),
        "sleep 2",
        2_050,
        50_000,
    );
    assert_eq!(history::ingest(&jobs).unwrap(), 3);
    // Sorted 1900, 2000, 2050, 2100, 2300: nearest-rank median is the 3rd,
    // p80 the 4th.
    assert_eq!(
        history::estimate_node(&key),
        Estimate::known(5, 2_050, 2_100, None)
    );
}

#[test]
fn repositories_keep_separate_histories() {
    let sandbox = Sandbox::new();
    let jobs = sandbox.jobs();
    for i in 0..3u64 {
        write_job(
            &jobs,
            &format!("20261203-000000-00000000{i}"),
            Some("https://example.org/one.git"),
            "make",
            1_000 + i,
            10_000 * (i + 1),
        );
        write_job(
            &jobs,
            &format!("20261203-000000-00000001{i}"),
            Some("/srv/checkouts/two"),
            "make",
            5_000 + i,
            10_000 * (i + 1),
        );
    }
    assert_eq!(history::ingest(&jobs).unwrap(), 6);
    let estimate = |repo: Option<&str>| {
        history::estimate_node(&EstimateKey::new(repo.map(str::to_string), "make"))
    };
    assert_eq!(
        estimate(Some("https://example.org/one.git")),
        Estimate::known(3, 1_001, 1_002, None)
    );
    assert_eq!(
        estimate(Some("/srv/checkouts/two")),
        Estimate::known(3, 5_001, 5_002, None)
    );
    // Neither repository's runs stand in for a third one, or for none.
    assert_eq!(
        estimate(Some("https://example.org/three.git")),
        Estimate::no_history(0, DEFAULT_MIN_SAMPLES)
    );
    assert_eq!(estimate(None), Estimate::no_history(0, DEFAULT_MIN_SAMPLES));

    // Runs recorded without a repository stand in for a repository that
    // has none of its own.
    for i in 0..3u64 {
        write_job(
            &jobs,
            &format!("20261203-000000-00000002{i}"),
            None,
            "make",
            9_000,
            90_000 + i,
        );
    }
    assert_eq!(history::ingest(&jobs).unwrap(), 3);
    assert_eq!(
        estimate(Some("https://example.org/three.git")),
        Estimate::known(3, 9_000, 9_000, None)
    );
    assert_eq!(
        estimate(Some("/srv/checkouts/two")),
        Estimate::known(3, 5_001, 5_002, None)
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
fn queue_history_json_matches_golden() {
    let sandbox = Sandbox::new().with_fixture_jobs();
    let jobs = sandbox.jobs();
    for (i, ms) in [4_000u64, 5_000, 4_200].into_iter().enumerate() {
        write_job(
            &jobs,
            &format!("20261204-000000-00000000{i}"),
            Some(REPO),
            "make test",
            ms,
            60_000 + 10_000 * i as u64,
        );
    }

    let actual = run_cli(&["blut", "queue", "history", "--json"]);
    let golden = GOLDEN.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "`blut queue history --json` differs from {FIXTURES}/queue_history.json; update it \
         only if the change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );

    // The filters select keys; --rebuild gives the same history.
    let filtered = run_cli(&[
        "blut",
        "queue",
        "history",
        "--json",
        "--rebuild",
        "--repo",
        REPO,
        "--workload",
        "make test",
    ]);
    let view: serde_json::Value = serde_json::from_str(&filtered).unwrap();
    let keys = view["keys"].as_array().unwrap();
    assert_eq!(keys.len(), 1, "{filtered}");
    assert_eq!(keys[0]["workload"], "make test");
    assert_eq!(keys[0]["done"], 4);

    let table = run_cli(&["blut", "queue", "history"]);
    assert!(table.starts_with("WORKLOAD"), "{table}");
    assert!(
        table.contains("median 4.2s, p80 5.0s (4 samples)"),
        "{table}"
    );
}

// ── per node (P8) ───────────────────────────────────────────────────────

/// Without `$BLUT_NODE_ID`, the first ingest chooses this machine's
/// identity, records it in `node.json` and keys its samples by it; the
/// next ingest keeps it.
#[test]
fn ingest_keys_samples_by_a_node_identity_chosen_once() {
    let sandbox = Sandbox::new();
    // SAFETY: TEST_LOCK is held by the sandbox.
    unsafe { std::env::remove_var("BLUT_NODE_ID") };
    let jobs = sandbox.jobs();
    write_job(&jobs, "20261205-000000-000000001", None, "w", 1_000, 5_000);
    assert_eq!(history::ingest(&jobs).unwrap(), 1);
    let identity = blut::broker::node_identity::local().unwrap();
    assert!(identity.id.starts_with("host-") || identity.id.starts_with("peer-"));
    let file = sandbox.dir.path().join("admission").join("node.json");
    assert!(file.is_file(), "node.json is written on first use");
    write_job(&jobs, "20261205-000000-000000002", None, "w", 1_000, 7_000);
    assert_eq!(history::ingest(&jobs).unwrap(), 1);
    let nodes: Vec<Option<String>> = history::read_samples()
        .unwrap()
        .into_iter()
        .map(|s| s.node)
        .collect();
    assert_eq!(nodes, [Some(identity.id.clone()), Some(identity.id)]);
}

/// A node with history estimates from its own runs; a node without any
/// borrows the others', scaled by calibrated speed; history written before
/// node identities is still read as this machine's.
#[test]
fn per_node_estimates_fall_back_to_calibration_and_read_old_history() {
    let sandbox = Sandbox::new();
    let jobs = sandbox.jobs();
    for i in 0..3u64 {
        write_job(
            &jobs,
            &format!("20261206-000000-00000000{i}"),
            Some(REPO),
            "make",
            10_000,
            20_000 * (i + 1),
        );
    }
    assert_eq!(history::ingest(&jobs).unwrap(), 3);
    let key = EstimateKey::new(Some(REPO.into()), "make");
    let on = |node: &str| history::estimate_node_detail(&key.clone().with_node(node));

    let here = on(NODE);
    assert_eq!(here.estimate, Estimate::known(3, 10_000, 10_000, None));
    assert_eq!(here.basis, Some(EstimateBasis::Node));

    // No history and no calibration: the other nodes' runs as recorded.
    let laptop = on("peer-laptop");
    assert_eq!(laptop.estimate, Estimate::known(3, 10_000, 10_000, None));
    assert_eq!(laptop.basis, Some(EstimateBasis::AllNodes));

    // Calibrated at a quarter of this machine's speed: four times as long.
    history::record_speed(NodeSpeed::new(NODE, 2.0, 500, 5, 1, 1)).unwrap();
    history::record_speed(NodeSpeed::new("peer-laptop", 0.5, 2_000, 5, 1, 1)).unwrap();
    let laptop = on("peer-laptop");
    assert_eq!(laptop.estimate, Estimate::known(3, 40_000, 40_000, None));
    assert_eq!(laptop.basis, Some(EstimateBasis::Calibrated));
    // Without a node, nothing changes.
    assert_eq!(
        history::estimate_node(&key),
        Estimate::known(3, 10_000, 10_000, None)
    );

    // Lines from before node identities (no `node`; no host, or this
    // machine's) are this machine's history.
    let host = blut::host_identity::hostname();
    let old: String = (0..3u64)
        .map(|i| {
            let host = if i == 0 {
                String::new()
            } else {
                format!(r#""host":"{host}","#)
            };
            format!(
                r#"{{"workload":"old","stage":"command",{host}"elapsed_ms":3000,"outcome":"done","finished_unix_ms":{},"job_id":"old-{i}","node_idx":0}}"#,
                T + i
            ) + "\n"
        })
        .collect();
    let mut body = std::fs::read_to_string(sandbox.history_file()).unwrap();
    body.push_str(&old);
    std::fs::write(sandbox.history_file(), body).unwrap();
    let old_key = EstimateKey::new(None, "old").with_node(NODE);
    let detail = history::estimate_node_detail(&old_key);
    assert_eq!(detail.estimate, Estimate::known(3, 3_000, 3_000, None));
    assert_eq!(detail.basis, Some(EstimateBasis::Node));
}

#[test]
fn queue_estimate_node_and_node_show_name_this_node() {
    let _sandbox = Sandbox::new();
    history::record_speed(NodeSpeed::new(NODE, 1.25, 800, 5, 1, 1)).unwrap();

    let out = run_cli(&["blut", "queue", "estimate", "--node", "local", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(view["schema"], "blut.queue-estimate/v1");
    assert_eq!(view["node"]["id"], NODE);
    assert_eq!(view["node"]["local"], true);
    assert_eq!(view["node"]["speed"], 1.25);
    assert_eq!(view["jobs"], serde_json::json!([]));

    let plain = run_cli(&["blut", "queue", "estimate", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&plain).unwrap();
    assert!(view.get("node").is_none(), "{plain}");

    let out = run_cli(&["blut", "node", "show", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(view["schema"], "blut.node/v1");
    assert_eq!(view["node"], NODE);
    assert_eq!(view["speed"]["speed"], 1.25);
}

#[test]
fn node_calibrate_records_this_nodes_speed() {
    let _sandbox = Sandbox::new();
    // One run: the default five are slow in an unoptimised test build.
    let out = run_cli(&["blut", "node", "calibrate", "--runs", "1", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(view["node"], NODE);
    let speed = view["speed"]["speed"].as_f64().unwrap();
    assert!(speed.is_finite() && speed > 0.0, "{out}");
    let recorded = history::read_speeds().unwrap();
    assert_eq!(recorded[NODE].speed, speed);
}

// ── per profile (P5, P8) ────────────────────────────────────────────────

/// Each run records the profile it was admitted under, and a node's
/// estimate under a profile uses that profile's runs: the same workload on
/// the same machine takes 20 s under `present` and 5 s under `away`.
#[test]
fn estimates_under_a_profile_use_that_profiles_runs() {
    let sandbox = Sandbox::new();
    let jobs = sandbox.jobs();
    for i in 0..3u64 {
        write_job_under(
            &jobs,
            &format!("20261207-000000-00000000{i}"),
            "cargo test",
            20_000,
            100_000 * (i + 1),
            "present",
        );
        write_job_under(
            &jobs,
            &format!("20261207-000000-00000001{i}"),
            "cargo test",
            5_000,
            100_000 * (i + 1) + 50_000,
            "away",
        );
    }
    assert_eq!(history::ingest(&jobs).unwrap(), 6);
    let mut profiles: Vec<String> = history::read_samples()
        .unwrap()
        .into_iter()
        .map(|s| s.profile)
        .collect();
    profiles.sort();
    assert_eq!(
        profiles,
        ["away", "away", "away", "present", "present", "present"]
    );

    let key = EstimateKey::new(None, "cargo test").with_node(NODE);
    let under = |profile: &str| history::estimate_node_detail(&key.clone().with_profile(profile));
    let present = under("present");
    assert_eq!(present.estimate, Estimate::known(3, 20_000, 20_000, None));
    assert_eq!(present.basis, Some(EstimateBasis::Node));
    let away = under("away");
    assert_eq!(away.estimate, Estimate::known(3, 5_000, 5_000, None));
    // Every profile together: what the estimate was before.
    assert_eq!(
        history::estimate_node_detail(&key).estimate,
        Estimate::known(6, 5_000, 20_000, None)
    );

    // `blut queue estimate --node` estimates through NodeDiskHistory.
    let plain = EstimateKey::new(None, "cargo test");
    let on = |profile: &str| {
        NodeDiskHistory::new(NODE, NodeContext::read())
            .with_profile(profile)
            .estimate(&plain)
    };
    assert_eq!(on("present"), Estimate::known(3, 20_000, 20_000, None));
    assert_eq!(on("away"), Estimate::known(3, 5_000, 5_000, None));
}

/// The first ingest after the upgrade gives every line from before
/// profiles the `unknown` profile, once; a profile with no runs of its own
/// then estimates from them.
#[test]
fn ingest_migrates_history_from_before_profiles_to_unknown() {
    let sandbox = Sandbox::new();
    let jobs = sandbox.jobs();
    let file = sandbox.history_file();
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let old: String = (0..3u64)
        .map(|i| {
            format!(
                r#"{{"workload":"make","stage":"command","node":"{NODE}","elapsed_ms":8000,"outcome":"done","finished_unix_ms":{},"job_id":"old-{i}","node_idx":0}}"#,
                T + i
            ) + "\n"
        })
        .collect();
    let named = DurationSample::new("new-0", 0, "command", SampleOutcome::Done, 1_000, T + 9)
        .with_label("make")
        .with_node(NODE)
        .with_profile("away");
    let named = serde_json::to_string(&named).unwrap();
    std::fs::write(&file, format!("{old}{named}\n")).unwrap();

    // Nothing finished: the ingest still migrates.
    assert_eq!(history::ingest(&jobs).unwrap(), 0);
    let body = std::fs::read_to_string(&file).unwrap();
    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), 4, "{body}");
    for line in &lines[..3] {
        assert!(line.contains(r#""profile":"unknown""#), "{line}");
    }
    assert_eq!(lines[3], named, "a line that names its profile is kept");
    let watermark = std::fs::read_to_string(file.with_file_name(history::WATERMARK_FILE)).unwrap();
    assert!(
        watermark.contains(r#""profiles_migrated": true"#)
            && watermark.contains(r#""schema": "blut.history-watermark/v1""#),
        "{watermark}"
    );
    let samples = history::read_samples().unwrap();
    assert_eq!(
        samples
            .iter()
            .filter(|s| s.profile == UNKNOWN_PROFILE)
            .count(),
        3
    );

    // Present has no runs: the `unknown` ones stand in, not the `away` one.
    let key = EstimateKey::new(None, "make").with_node(NODE);
    let present = history::estimate_node_detail(&key.clone().with_profile("present"));
    assert_eq!(present.basis, Some(EstimateBasis::UnknownProfile));
    assert_eq!(present.estimate, Estimate::known(3, 8_000, 8_000, None));

    // Migrated once: a second ingest leaves the file alone.
    assert_eq!(history::ingest(&jobs).unwrap(), 0);
    assert_eq!(std::fs::read_to_string(&file).unwrap(), body);
}

/// `blut queue estimate --node local` estimates under the profile in force
/// here (an override holds it at `away`), and `--profile` names another.
#[test]
fn queue_estimate_node_names_the_profile_it_estimates_under() {
    let sandbox = Sandbox::new().with_broker(PRESENCE);
    let out = run_cli(&["blut", "queue", "estimate", "--node", "local", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(
        view["node"]["profile"], "present",
        "unknown presence: {out}"
    );

    sandbox.override_presence("away");
    let out = run_cli(&["blut", "queue", "estimate", "--node", "local", "--json"]);
    let view: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(view["node"]["profile"], "away", "{out}");

    let out = run_cli(&[
        "blut",
        "queue",
        "estimate",
        "--node",
        "local",
        "--profile",
        "game",
    ]);
    assert!(
        out.starts_with(&format!("node {NODE} (this machine, profile game")),
        "{out}"
    );
}

/// Placement estimates this machine under its profile in force: it runs
/// `compile` in 10 s while away and 900 s under its `present` caps, a peer
/// takes 300 s, so it is chosen while away and passed by while present.
#[cfg(feature = "p2p")]
#[test]
fn placement_follows_this_machines_profile_in_force() {
    let sandbox = Sandbox::new().with_broker(PRESENCE);
    let jobs = sandbox.jobs();
    for i in 0..3u64 {
        write_job_under(
            &jobs,
            &format!("20261208-000000-00000000{i}"),
            "compile",
            10_000,
            1_000_000 * (i + 1),
            "away",
        );
        write_job_under(
            &jobs,
            &format!("20261208-000000-00000001{i}"),
            "compile",
            900_000,
            1_000_000 * (i + 1) + 950_000,
            "present",
        );
    }
    assert_eq!(history::ingest(&jobs).unwrap(), 6);
    // The peer's runs, as a mesh placement records them.
    let mut body = std::fs::read_to_string(sandbox.history_file()).unwrap();
    for i in 0..3u64 {
        let sample = DurationSample::new(
            format!("peer-{i}"),
            0,
            "command",
            SampleOutcome::Done,
            300_000,
            T + i,
        )
        .with_label("compile")
        .with_node("peer-laptop");
        body.push_str(&(serde_json::to_string(&sample).unwrap() + "\n"));
    }
    std::fs::write(sandbox.history_file(), body).unwrap();
    let nodes = sandbox.dir.path().join("nodes.json");
    std::fs::write(
        &nodes,
        serde_json::json!({
            "schema": "blut.cluster-status/v1",
            "nodes": [{"peer_id": "aa", "seed": true, "local": false, "advert": {
                "node": "peer-laptop", "peer_id": "aabbccddeeff00", "host": "laptop",
                "worker": true,
                "capacity": {"cpus": 16, "ram_bytes": 68719476736u64, "gpus": 0, "max_tasks": 8},
                "load": {"load1": 0.0, "tasks_running": 0}}}],
        })
        .to_string(),
    )
    .unwrap();
    let place = || {
        let out = run_cli(&[
            "blut",
            "queue",
            "estimate",
            "--place",
            "compile",
            "--nodes",
            nodes.to_str().unwrap(),
            "--json",
        ]);
        serde_json::from_str::<serde_json::Value>(&out).unwrap()
    };
    let row = |view: &serde_json::Value, node: &str| {
        view["ranked"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["node"] == node)
            .cloned()
            .unwrap_or_else(|| panic!("no {node} row: {view}"))
    };

    // No presence.json: unknown, which runs the `present` profile.
    let present = place();
    assert_eq!(present["chosen"], "peer-laptop", "{present}");
    let here = row(&present, NODE);
    assert_eq!(here["profile"], "present");
    assert_eq!(here["run_ms"], 900_000);

    sandbox.override_presence("away");
    let away = place();
    assert_eq!(away["chosen"], NODE, "{away}");
    let here = row(&away, NODE);
    assert_eq!(here["profile"], "away");
    assert_eq!(here["run_ms"], 10_000);
}
