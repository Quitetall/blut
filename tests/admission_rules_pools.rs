// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Which nodes a `[[rules]]` entry holds (S2a, docs/HOST_SCHEDULING.md):
//!
//! - `pools = [..]` holds only nodes that need a slot of one of those pools,
//!   through the admission layer and `blut queue rules --pool`;
//! - `needs = "gpu"` holds only nodes that ask for a GPU: a job whose first
//!   node is CPU-only runs it at once, and only its GPU node waits;
//! - no hold says `behind 0 higher-priority node(s)`;
//! - `$BLUT_RULES_POLL_MS` sets the rules layer's poll interval.
//!
//! A rule without `pools` or `needs` behaves as in 0.3
//! (tests/admission_rules.rs, unchanged). Readings come from files, never
//! the host. Linux only: the commands are `sh` scripts.
#![cfg(target_os = "linux")]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use blut::broker::host_admission::{AdmissionQuery, HostVerdict};
use blut::broker::rules;
use blut::framework::cookbook::Registry;
use blut_types::admission::QueueClass;

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Two pools, one GPU, and a GPU rule scoped to the GitHub-runner pool.
const BROKER: &str = r#"
[queue.capacity]
cpu = 4
ram = "8G"
gpu = 1

[pools.gha-lamquant]
slots = 1

[pools.heavy-wd]
slots = 2

[[rules]]
name = "runner_gpu"
metric = "gpu_largest_proc_mib"
cmp = "<="
limit = 6144
reason = "a training process holds the GPU"
pools = ["gha-lamquant"]

[[rules]]
name = "gpu_trainer_resident"
metric = "gpu_used_mib"
cmp = "<="
limit = 6144
needs = "gpu"
"#;

const TRAINER_ON_GPU: &str = r#"{ "gpu_largest_proc_mib": 9800, "gpu_used_mib": 9800 }"#;

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new(broker: &str) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for sub in ["home", "work"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("broker.toml"), broker).unwrap();
        std::fs::write(root.join("readings.json"), TRAINER_ON_GPU).unwrap();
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
        sandbox.set("BLUT_BOOT_ID", Some("rules-pools-boot".into()));
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox.set(rules::POLL_MS_ENV, None);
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

    fn write(&self, name: &str, body: &str) -> String {
        let path = self.work().join(name);
        std::fs::write(&path, body).unwrap();
        path.to_str().unwrap().to_string()
    }

    /// The one job directory the test created.
    fn job(&self) -> PathBuf {
        let mut jobs: Vec<PathBuf> = std::fs::read_dir(self.path().join("jobs"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        jobs.pop().unwrap()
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

fn layer() -> std::sync::Arc<dyn blut::broker::host_admission::HostAdmission> {
    rules::admission(&blut::config::broker::load().unwrap()).expect("rules configured")
}

fn held_rules(verdict: HostVerdict) -> Vec<String> {
    match verdict {
        HostVerdict::Hold(holds) => holds.into_iter().map(|h| h.rule).collect(),
        HostVerdict::Admit(_) => Vec::new(),
        other => panic!("{other:?}"),
    }
}

fn query(class: QueueClass, needs: &str) -> AdmissionQuery {
    AdmissionQuery::new("job", 0, "stage")
        .with_class(class)
        .with_needs(needs.parse().unwrap())
}

#[test]
fn a_pools_rule_holds_only_nodes_that_need_its_pools() {
    let _sandbox = Sandbox::new(BROKER);
    let layer = layer();
    let runner = query(QueueClass::Ci, "cpu=1,pool=gha-lamquant");
    assert_eq!(held_rules(layer.try_admit(&runner, &[])), ["runner_gpu"]);
    // A ci build that needs another pool is not held by it.
    let build = query(QueueClass::Ci, "cpu=1,pool=heavy-wd");
    assert!(held_rules(layer.try_admit(&build, &[])).is_empty());
    let plain = query(QueueClass::Ci, "cpu=1");
    assert!(held_rules(layer.try_admit(&plain, &[])).is_empty());
}

#[test]
fn a_rule_without_pools_or_needs_holds_every_node_as_before() {
    let _sandbox = Sandbox::new(
        "[[rules]]\nname = \"all\"\nmetric = \"gpu_largest_proc_mib\"\ncmp = \"<=\"\nlimit = 6144\n",
    );
    let layer = layer();
    for needs in [
        "cpu=1",
        "cpu=1,pool=gha-lamquant",
        "gpu=1",
        "cpu=1,pool=heavy-wd",
    ] {
        for class in [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch] {
            assert_eq!(
                held_rules(layer.try_admit(&query(class, needs), &[])),
                ["all"],
                "{class} {needs}"
            );
        }
    }
}

#[test]
fn a_needs_gpu_rule_holds_only_nodes_that_ask_for_a_gpu() {
    let _sandbox = Sandbox::new(BROKER);
    let layer = layer();
    let gpu = query(QueueClass::Batch, "cpu=1,gpu=1");
    assert_eq!(
        held_rules(layer.try_admit(&gpu, &[])),
        ["gpu_trainer_resident"]
    );
    let vram = query(QueueClass::Batch, "vram=8G");
    assert_eq!(
        held_rules(layer.try_admit(&vram, &[])),
        ["gpu_trainer_resident"]
    );
    let cpu = query(QueueClass::Batch, "cpu=2,ram=1G");
    assert!(held_rules(layer.try_admit(&cpu, &[])).is_empty());
}

#[test]
fn queue_rules_pool_and_gpu_flags_choose_the_node() {
    let _sandbox = Sandbox::new(BROKER);
    let held = blut(&[
        "queue",
        "rules",
        "--eval",
        "--class",
        "ci",
        "--pool",
        "gha-lamquant",
    ]);
    assert_eq!(exit_code(&held), 1, "{held:?}");
    assert!(
        format!("{:#}", held.unwrap_err()).contains("held by runner_gpu: 9800MiB"),
        "the hold names the pool's rule"
    );
    let other = blut(&[
        "queue", "rules", "--eval", "--class", "ci", "--pool", "heavy-wd",
    ]);
    assert_eq!(exit_code(&other), 0, "{other:?}");
    let gpu = blut(&["queue", "rules", "--eval", "--class", "batch", "--gpu"]);
    assert_eq!(exit_code(&gpu), 1, "{gpu:?}");
    assert!(format!("{:#}", gpu.unwrap_err()).contains("held by gpu_trainer_resident"));
    let cpu = blut(&["queue", "rules", "--eval", "--class", "batch"]);
    assert_eq!(exit_code(&cpu), 0, "{cpu:?}");
    blut(&["queue", "rules"]).expect("the listing shows the filters");
    blut(&[
        "queue",
        "rules",
        "--explain",
        "--all",
        "--pool",
        "gha-lamquant",
    ])
    .expect("explain succeeds while held");
}

/// Every complete line of `path`, parsed.
fn json_lines(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

#[test]
fn a_cpu_only_first_node_runs_at_once_and_only_the_gpu_node_waits() {
    let sandbox = Sandbox::new(BROKER);
    let file = sandbox.write(
        "train.toml",
        r#"
version = 1
[defaults]
needs = "cpu=1,ram=64M"

[[node]]
id = "prepare"
sh = "echo ready > prepared.txt"

[[node]]
id = "train"
sh = "echo trained > trained.txt"
needs = "cpu=1,ram=64M,gpu=1"
after = ["prepare"]
"#,
    );
    let result = blut(&["run", "--wait", "2s", &file]);
    assert_eq!(exit_code(&result), 75, "{result:?}");
    let message = format!("{:#}", result.unwrap_err());
    assert!(
        message.contains("held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB)"),
        "{message}"
    );
    assert!(!message.contains("behind 0"), "{message}");
    assert!(
        !message.contains("runner_gpu"),
        "the pool rule is not this node's: {message}"
    );
    assert_eq!(
        std::fs::read_to_string(sandbox.work().join("prepared.txt")).unwrap(),
        "ready\n"
    );
    assert!(!sandbox.work().join("trained.txt").exists());

    let job = sandbox.job();
    let status = json_lines(&job.join("status.jsonl"));
    let of = |kind: &str, node: u64| {
        status
            .iter()
            .filter(|line| line["kind"] == kind && line["node_idx"] == node)
            .count()
    };
    assert_eq!(of("stage_admitted", 0), 1, "the CPU node was admitted");
    assert_eq!(of("stage_held", 0), 0, "and never held");
    assert_eq!(of("stage_admitted", 1), 0, "the GPU node never started");
    let held: Vec<&serde_json::Value> = status
        .iter()
        .filter(|line| line["kind"] == "stage_held" && line["node_idx"] == 1)
        .collect();
    assert!(!held.is_empty(), "the GPU node was held");
    for line in &held {
        let rules: Vec<&str> = line["hold"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| h["rule"].as_str().unwrap())
            .collect();
        assert_eq!(rules, ["gpu_trainer_resident"], "{line}");
    }
    // No hold anywhere says "behind 0".
    let events =
        std::fs::read_to_string(sandbox.path().join("admission/events.jsonl")).unwrap_or_default();
    let status_text = std::fs::read_to_string(job.join("status.jsonl")).unwrap();
    for text in [&events, &status_text] {
        assert!(!text.contains("behind 0"), "{text}");
    }
}

#[test]
fn blut_rules_poll_ms_sets_the_poll_interval() {
    let mut sandbox = Sandbox::new(BROKER);
    assert_eq!(layer().poll_interval(), rules::POLL_INTERVAL);
    sandbox.set(rules::POLL_MS_ENV, Some("250".into()));
    assert_eq!(rules::poll_interval(), Duration::from_millis(250));
    assert_eq!(layer().poll_interval(), Duration::from_millis(250));
    for bad in ["0", "soon", ""] {
        sandbox.set(rules::POLL_MS_ENV, Some(bad.into()));
        assert_eq!(rules::poll_interval(), rules::POLL_INTERVAL, "{bad:?}");
    }
}
