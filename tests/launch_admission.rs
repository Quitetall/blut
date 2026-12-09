// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `plan run` through the host ledger (#138, docs/GENERAL_RUNNER.md
//! "Launch"), driven by `blut::cli::run_from` and read back with
//! `blut::cli::exit_code_of`:
//! - with a `broker.toml`, a GPU node the ledger holds past `--wait` exits 75
//!   and names the hold;
//! - with none, a launch takes the box-wide scheduler lock exactly as before;
//! - `--class ci` with `[queue.slices]` runs each node in the CI slice.
//!
//! Unix only: the scheduler lock and state directories are pinned through
//! XDG variables, which Windows does not read.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use blut_types::admission::QueueClass;
use serde::{Deserialize, Serialize};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// What the scope probe saw: the slice and class of its node.
static SEEN_SCOPE: Mutex<Vec<(Option<String>, QueueClass)>> = Mutex::new(Vec::new());

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox whose `broker.toml` is `broker` (`None`: no file).
    fn new(broker: Option<&str>) -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        if let Some(text) = broker {
            std::fs::write(root.join("broker.toml"), text).unwrap();
        }
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("XDG_RUNTIME_DIR", root.join("xdg-runtime").into()),
            ("HOME", root.join("home").into()),
            ("BLUT_BOOT_ID", "boot-1".into()),
            ("BLUT_SYSTEMCTL", root.join("no-systemctl").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Write `spec` and return its path.
    fn spec(&self, name: &str, stage: &str) -> PathBuf {
        let spec = PlanSpec {
            name: name.into(),
            nodes: vec![SpecNode::new(stage, serde_json::json!({}))],
            edges: Vec::new(),
            expansions: Vec::new(),
            condition_gates: Vec::new(),
            version: PLAN_SPEC_VERSION,
        };
        let path = self.path().join(format!("{name}.json"));
        std::fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
        path
    }

    /// Files the ledger wrote under the admission dir (none means the ledger
    /// was never consulted).
    fn ledger_files(&self) -> Vec<String> {
        let dir = self.path().join("admission");
        ["tickets", "leases", "events.jsonl", "ledger.lock"]
            .into_iter()
            .filter(|name| dir.join(name).exists())
            .map(String::from)
            .collect()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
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

// ── Toy stages ──────────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Done(u32);

impl Artifact for Done {
    const KIND: &'static str = "launch-admission.done";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.0.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// Needs the GPU; never reached while the ledger holds it.
struct GpuToy;
#[async_trait]
impl Stage for GpuToy {
    const NAME: &'static str = "la_gpu";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Done, StageError> {
        Ok(Done(1))
    }
}

/// CPU only.
struct CpuToy;
#[async_trait]
impl Stage for CpuToy {
    const NAME: &'static str = "la_cpu";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Done, StageError> {
        Ok(Done(2))
    }
}

/// Records the node scope it runs in; spawns nothing.
struct ScopeProbe;
#[async_trait]
impl Stage for ScopeProbe {
    const NAME: &'static str = "la_scope";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Done, StageError> {
        let scope = blut::jobs::current_node_scope()
            .ok_or_else(|| StageError::BadInput("no node scope".into()))?;
        SEEN_SCOPE
            .lock()
            .unwrap()
            .push((scope.slice.clone(), scope.class));
        Ok(Done(3))
    }
}

struct LaunchCookbook;

impl Cookbook for LaunchCookbook {
    fn name(&self) -> &'static str {
        "launch-admission"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("la_gpu", || Arc::new(GpuToy)),
            ("la_cpu", || Arc::new(CpuToy)),
            ("la_scope", || Arc::new(ScopeProbe)),
        ];
        STAGES
    }
}

fn registry() -> Registry {
    let mut registry = Registry::new();
    registry.register(Box::new(LaunchCookbook));
    registry
}

async fn plan_run(spec: &Path, flags: &[&str]) -> anyhow::Result<()> {
    let mut args: Vec<std::ffi::OsString> = vec!["blut".into(), "plan".into(), "run".into()];
    args.push(spec.as_os_str().to_owned());
    args.extend(flags.iter().map(|f| std::ffi::OsString::from(*f)));
    blut::cli::run_from(registry(), args).await
}

const GPU1: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 1 }\n";

// ── Cases ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn a_gpu_node_held_past_wait_exits_75_and_names_the_hold() {
    let sandbox = Sandbox::new(Some(GPU1));
    // Another node of this host holds the only GPU.
    let cfg = blut::config::broker::load().unwrap();
    let ledger = blut::broker::ledger::admission(&cfg).unwrap();
    let holder = blut::broker::host_admission::AdmissionQuery::new("holder", 0, "train")
        .with_needs("gpu=1".parse().unwrap());
    ledger.enqueue(&holder);
    let lease = match ledger.try_admit(&holder, &[]) {
        blut::broker::host_admission::HostVerdict::Admit(lease) => lease,
        other => panic!("the holder is admitted: {other:?}"),
    };

    let spec = sandbox.spec("gpu-held", "la_gpu");
    let err = plan_run(&spec, &["--wait", "1s"])
        .await
        .expect_err("the GPU node is not admitted within 1s");
    assert_eq!(blut::cli::exit_code_of(&err), 75, "{err:#}");
    let message = format!("{err:#}");
    assert!(message.contains("capacity.gpu"), "{message}");
    assert!(message.contains("not admitted within"), "{message}");
    drop(lease);
}

#[tokio::test]
async fn without_a_broker_file_a_launch_takes_the_scheduler_lock_as_before() {
    let sandbox = Sandbox::new(None);
    let other = blut::scheduler_lock::acquire_exclusive(
        "blut-recipe:other-job",
        blut::scheduler_lock::LockKind::Training,
    )
    .unwrap();
    let spec = sandbox.spec("cpu-locked", "la_cpu");
    let err = plan_run(&spec, &[])
        .await
        .expect_err("the job-level lock is held");
    assert_eq!(blut::cli::exit_code_of(&err), 1, "{err:#}");
    assert!(format!("{err:#}").contains("acquire_exclusive"), "{err:#}");
    assert!(
        sandbox.ledger_files().is_empty(),
        "no ledger without broker.toml: {:?}",
        sandbox.ledger_files()
    );
    drop(other);
    plan_run(&spec, &[])
        .await
        .expect("runs once the lock is free");
    assert!(sandbox.ledger_files().is_empty());
}

#[tokio::test]
async fn with_the_ledger_a_cpu_launch_skips_the_job_level_lock() {
    let sandbox = Sandbox::new(Some(GPU1));
    let other = blut::scheduler_lock::acquire_exclusive(
        "blut-recipe:other-job",
        blut::scheduler_lock::LockKind::Training,
    )
    .unwrap();
    let spec = sandbox.spec("cpu-ledger", "la_cpu");
    plan_run(&spec, &["--wait", "5s"])
        .await
        .expect("a CPU node needs no GPU lock under the ledger");
    let events =
        std::fs::read_to_string(sandbox.path().join("admission").join("events.jsonl")).unwrap();
    assert!(events.contains("\"admit\""), "{events}");
    assert!(events.contains("\"release\""), "{events}");
    drop(other);
}

#[tokio::test]
async fn a_ci_launch_runs_its_nodes_in_the_ci_slice() {
    let sandbox = Sandbox::new(Some(&format!(
        "{GPU1}[queue.slices]\nci = \"ci.slice\"\nbatch = \"batch.slice\"\n"
    )));
    SEEN_SCOPE.lock().unwrap().clear();
    let spec = sandbox.spec("ci-slice", "la_scope");
    plan_run(&spec, &["--class", "ci", "--wait", "5s"])
        .await
        .expect("the probe runs in process, so no slice support is needed");
    assert_eq!(
        *SEEN_SCOPE.lock().unwrap(),
        [(Some("ci.slice".to_string()), QueueClass::Ci)]
    );
}
