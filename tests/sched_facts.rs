// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Scheduling facts on the host queue (S3-sched, docs/HOST_SCHEDULING.md):
//! every ticket and lease of a node carries the duration estimate and the
//! remaining critical path its plan's facts give it, frozen when the node is
//! filed.
//!
//! A chain-plus-fan command DAG runs through `blut::cli::run_from`
//! (in-process) against a hand-written duration history: fetch, then build,
//! then unit and lint side by side, then report after unit. An ambient rule
//! holds fetch's ticket until the test lifts it; each node then waits for a
//! release file, so its lease can be read while it runs. The expected figures
//! are worked out by hand and checked against `broker::history::estimate_from`,
//! the function the facts are built from. The unit tests in
//! `src/broker/sched.rs` check `plan_facts` on the same DAG and history.
//!
//! Unix only: the commands are `sh` scripts. Every state directory is pinned
//! into a temp dir, containment is off and host readings come from a file.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use blut::broker::history::{EstimateKey, estimate_from};
use blut::framework::cookbook::Registry;
use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::queue::Estimate;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Four cores, no GPU, a ten-minute unknown estimate, and a rule that holds
/// every node while `load1` is above 1.
const BROKER: &str = r#"
[queue]
legacy_gpu_lock = false
unknown_estimate = "10m"

[queue.capacity]
cpu = 4
ram = "8G"
gpu = 0

[[rules]]
name = "gate"
metric = "load1"
cmp = "<="
limit = 1
"#;

/// `[queue] unknown_estimate` of [`BROKER`], in ms.
const UNKNOWN_MS: u64 = 600_000;

/// The nodes of the DAG: `(id, after)`.
const NODES: [(&str, &[&str]); 5] = [
    ("fetch", &[]),
    ("build", &["fetch"]),
    ("unit", &["build"]),
    ("lint", &["build"]),
    ("report", &["unit"]),
];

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
        for sub in ["home", "work", "jobs", "admission/history"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        sandbox.set_readings(r#"{"load1": 9}"#);
        for (key, sub) in [
            ("HOME", "home"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_ADMISSION_READINGS", "readings.json"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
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
        sandbox.set("BLUT_BOOT_ID", Some("sched-facts-boot".into()));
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

    fn work(&self) -> PathBuf {
        self.path().join("work")
    }

    /// Replace the host readings, renamed into place so a poll never reads
    /// half a file.
    fn set_readings(&self, json: &str) {
        let next = self.path().join("readings.next");
        std::fs::write(&next, json).unwrap();
        std::fs::rename(&next, self.path().join("readings.json")).unwrap();
    }

    /// Write `samples` as the duration history.
    fn write_history(&self, samples: &[DurationSample]) {
        let lines: String = samples
            .iter()
            .map(|s| serde_json::to_string(s).unwrap() + "\n")
            .collect();
        std::fs::write(self.path().join("admission/history/durations.jsonl"), lines).unwrap();
    }

    /// Every ledger entry under `admission/<sub>` (`tickets` or `leases`), by
    /// label.
    fn entries(&self, sub: &str) -> BTreeMap<String, serde_json::Value> {
        let Ok(read) = std::fs::read_dir(self.path().join("admission").join(sub)) else {
            return BTreeMap::new();
        };
        read.filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "json")
                    && !p.file_name().unwrap().to_string_lossy().starts_with('.')
            })
            .filter_map(|p| {
                serde_json::from_slice::<serde_json::Value>(&std::fs::read(p).ok()?).ok()
            })
            .filter_map(|entry| Some((entry["label"].as_str()?.to_string(), entry)))
            .collect()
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

fn wait_for(what: &str, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Done samples of `workload`, one per duration.
fn done(workload: &str, durations_ms: &[u64]) -> Vec<DurationSample> {
    durations_ms
        .iter()
        .zip(0u64..)
        .map(|(&ms, i)| {
            DurationSample::new(
                format!("old-{workload}-{i}"),
                0,
                "command",
                SampleOutcome::Done,
                ms,
                1_000 + i,
            )
            .with_label(workload)
        })
        .collect()
}

/// fetch has exactly three done samples, build five, unit three, lint two
/// (and one failed) and report none.
fn history() -> Vec<DurationSample> {
    let mut samples = Vec::new();
    samples.extend(done("fetch", &[3_000, 1_000, 2_000]));
    samples.extend(done("build", &[8_000, 4_000, 6_000, 7_000, 5_000]));
    samples.extend(done("unit", &[30_000, 20_000, 25_000]));
    samples.extend(done("lint", &[100, 200]));
    samples.push(
        DurationSample::new("old-lint-f", 0, "command", SampleOutcome::Failed, 50, 9_000)
            .with_label("lint"),
    );
    samples
}

/// Each node's estimate and critical path, by hand. Nearest rank: of n
/// sorted samples, the median is the ceil(n/2)-th and the p80 the
/// ceil(4n/5)-th. A node with fewer than three done samples is planned at
/// the unknown estimate.
fn hand_computed() -> BTreeMap<&'static str, (Estimate, u64)> {
    let report = UNKNOWN_MS;
    let unit = 25_000 + report;
    let lint = UNKNOWN_MS;
    let build = 6_000 + unit.max(lint);
    let fetch = 2_000 + build;
    BTreeMap::from([
        ("fetch", (Estimate::known(3, 2_000, 3_000, None), fetch)),
        ("build", (Estimate::known(5, 6_000, 7_000, None), build)),
        ("unit", (Estimate::known(3, 25_000, 30_000, None), unit)),
        ("lint", (Estimate::no_history(2, 3), lint)),
        ("report", (Estimate::no_history(0, 3), report)),
    ])
}

/// The DAG file: every node touches `started-<id>`, then waits for
/// `release-<id>`.
fn dag() -> String {
    let mut text = String::from("version = 1\n\n[defaults]\nneeds = \"cpu=1,ram=64M\"\n");
    for (id, after) in NODES {
        let after: Vec<String> = after.iter().map(|a| format!("\"{a}\"")).collect();
        text.push_str(&format!(
            "\n[[node]]\nid = \"{id}\"\nlabel = \"{id}\"\nafter = [{}]\n\
             sh = \"touch started-{id}; while [ ! -e release-{id} ]; do sleep 0.05; done\"\n",
            after.join(", ")
        ));
    }
    text
}

/// `entry`'s estimate and critical path.
fn facts_of(entry: &serde_json::Value) -> (Estimate, u64) {
    let estimate: Estimate = serde_json::from_value(entry["estimate"].clone())
        .unwrap_or_else(|e| panic!("{e}: {entry}"));
    let cp = entry["cp_ms"]
        .as_u64()
        .unwrap_or_else(|| panic!("no cp_ms: {entry}"));
    (estimate, cp)
}

#[test]
fn tickets_and_leases_carry_the_plan_facts_of_their_node() {
    let sandbox = Sandbox::new();
    let samples = history();
    sandbox.write_history(&samples);
    let want = hand_computed();
    // The hand-computed estimates are the history's own.
    for (label, (estimate, _)) in &want {
        assert_eq!(
            &estimate_from(&samples, &EstimateKey::new(None, *label)),
            estimate,
            "{label}"
        );
    }

    let file = sandbox.work().join("dag.toml");
    std::fs::write(&file, dag()).unwrap();
    let run = {
        let file = file.to_str().unwrap().to_string();
        std::thread::spawn(move || blut(&["run", &file, "--wait", "300s"]))
    };

    // fetch is filed and held by the rule: its ticket has the facts.
    wait_for("fetch's ticket", || {
        sandbox.entries("tickets").contains_key("fetch")
    });
    let tickets = sandbox.entries("tickets");
    assert_eq!(tickets.len(), 1, "{tickets:?}");
    assert_eq!(facts_of(&tickets["fetch"]), want["fetch"]);
    // `blut queue status --json` shows the ticket's critical path.
    let snapshot = serde_json::to_value(blut::queue::snapshot().unwrap()).unwrap();
    let node = &snapshot["jobs"][0]["nodes"][0];
    assert_eq!(node["label"], "fetch", "{snapshot}");
    assert_eq!(node["cp_ms"], want["fetch"].1, "{snapshot}");

    // Lift the rule; each node's lease has its facts while it runs.
    sandbox.set_readings(r#"{"load1": 0}"#);
    for wave in [&["fetch"][..], &["build"], &["unit", "lint"], &["report"]] {
        for id in wave {
            let started = sandbox.work().join(format!("started-{id}"));
            wait_for(&format!("{id} to start"), || started.exists());
        }
        let leases = sandbox.entries("leases");
        for id in wave {
            let lease = leases
                .get(*id)
                .unwrap_or_else(|| panic!("no lease for {id}: {leases:?}"));
            assert_eq!(facts_of(lease), want[id], "{id}: {lease}");
        }
        for id in wave {
            std::fs::write(sandbox.work().join(format!("release-{id}")), "").unwrap();
        }
    }
    run.join().unwrap().expect("the DAG runs");
}
