// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! In-process admission is all-or-nothing and honours per-node needs (#138,
//! P138-exec), through the public API only: a PlanSpec whose nodes declare
//! `needs`, compiled against a toy cookbook and run by the parallel executor.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Catalog, Cookbook};
use blut::framework::error::StageError;
use blut::framework::executor::{ExecCtx, ParallelExecutor};
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use blut_types::admission::ResourceNeeds;
use serde::{Deserialize, Serialize};

/// A deadlock shows as this timeout.
const DEADLOCK_BOUND: Duration = Duration::from_secs(30);

/// One test at a time: the cases share the span log and the environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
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
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        SPANS.lock().unwrap().clear();
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn job(&self, name: &str) -> PathBuf {
        let job = self.dir.path().join(name);
        std::fs::create_dir_all(&job).unwrap();
        job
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

// ── A toy cookbook ─────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Done(u32);

impl Artifact for Done {
    const KIND: &'static str = "admission-all-or-nothing.done";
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
struct WorkArgs {
    /// Keeps otherwise identical nodes apart.
    #[serde(default)]
    id: u32,
    /// How long the node runs.
    #[serde(default)]
    run_ms: u64,
}

/// When each node ran: `(node_idx, start, stop)`.
static SPANS: Mutex<Vec<(u32, Instant, Instant)>> = Mutex::new(Vec::new());

/// Runs for `run_ms` and records when. Declares no resources of its own: a
/// node's `needs` say what it takes.
struct Work;
#[async_trait]
impl Stage for Work {
    const NAME: &'static str = "aon_work";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = WorkArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &WorkArgs) -> Result<Done, StageError> {
        let start = Instant::now();
        tokio::time::sleep(Duration::from_millis(args.run_ms)).await;
        SPANS
            .lock()
            .unwrap()
            .push((ctx.node_idx, start, Instant::now()));
        Ok(Done(args.id))
    }
}

struct AllOrNothingCookbook;

impl Cookbook for AllOrNothingCookbook {
    fn name(&self) -> &'static str {
        "admission-all-or-nothing"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[("aon_work", || Arc::new(Work))];
        STAGES
    }
}

fn compile(name: &str, needs: Vec<ResourceNeeds>, run_ms: u64) -> CompiledPlan {
    let nodes = needs
        .into_iter()
        .enumerate()
        .map(|(id, needs)| {
            let mut node = SpecNode::new(
                "aon_work",
                serde_json::json!({ "id": id, "run_ms": run_ms }),
            );
            node.needs = Some(needs);
            node
        })
        .collect();
    let spec = PlanSpec {
        name: name.into(),
        nodes,
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    };
    let mut registry = Catalog::new();
    registry.register(Box::new(AllOrNothingCookbook));
    spec.compile(&registry).expect("the plan compiles")
}

fn exec_ctx(job: PathBuf, cpu_permits: usize, nodes: usize) -> ExecCtx {
    let mut ctx = ExecCtx::new(job)
        .with_resource_limit(Resource::Cpu, cpu_permits)
        .with_resource_limit(Resource::Gpu, 1)
        .with_max_in_flight(nodes)
        // In-process CPU admission is what these tests check; it is off by
        // default since 2026-12-19.
        .with_cpu_admission(true);
    ctx.dag_optimizer = None;
    ctx
}

/// A CPU need and a Cpu permit count such that two such nodes never fit
/// together ("3 of 4"); a need above the host's core count is refused, so a
/// smaller host gets a smaller pair with the same property.
fn cpu_need_and_cap() -> (u32, usize) {
    match std::thread::available_parallelism().map_or(1, |n| n.get()) {
        1 => (1, 1),
        2 => (2, 3),
        _ => (3, 4),
    }
}

fn spans() -> Vec<(u32, Instant, Instant)> {
    let mut spans = SPANS.lock().unwrap().clone();
    spans.sort_by_key(|span| span.1);
    spans
}

fn assert_disjoint(spans: &[(u32, Instant, Instant)]) {
    for pair in spans.windows(2) {
        assert!(
            pair[1].1 >= pair[0].2,
            "node {} started before node {} stopped: {spans:?}",
            pair[1].0,
            pair[0].0
        );
    }
}

/// `(node_idx, resource)` of every `stage_blocked` line of `job`.
fn blocked(job: &Path) -> Vec<(u64, String)> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl exists")
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|line| line.get("kind").and_then(|k| k.as_str()) == Some("stage_blocked"))
        .map(|line| {
            (
                line["node_idx"].as_u64().unwrap(),
                line["resource"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

// ── Cases ──────────────────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nodes_whose_cpu_needs_cannot_share_run_one_at_a_time() {
    let sandbox = Sandbox::new();
    let (need, cap) = cpu_need_and_cap();
    let job = sandbox.job("cpu");
    let plan = compile(
        "cpu",
        vec![ResourceNeeds::new().with_cpu_millis(need * 1000); 4],
        100,
    );
    tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(job.clone(), cap, 4)),
    )
    .await
    .expect("no deadlock")
    .expect("the plan runs");

    let spans = spans();
    assert_eq!(spans.len(), 4, "{spans:?}");
    assert_disjoint(&spans);
    let blocked = blocked(&job);
    assert!(
        blocked.iter().any(|(_, resource)| resource == "cpu"),
        "waiting nodes report the CPU block: {blocked:?}"
    );
    for idx in 0..4u64 {
        let count = blocked.iter().filter(|(node, _)| *node == idx).count();
        assert!(count <= 1, "one stage_blocked per wait: {blocked:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crossed_cpu_and_gpu_needs_never_deadlock() {
    let sandbox = Sandbox::new();
    let (need, cap) = cpu_need_and_cap();
    let job = sandbox.job("crossed");
    let cpu_then_gpu = ResourceNeeds::new()
        .with_cpu_millis(need * 1000)
        .with_gpu(1, 0);
    let gpu_then_cpu = ResourceNeeds::new()
        .with_gpu(1, 0)
        .with_cpu_millis(need * 1000);
    let plan = compile(
        "crossed",
        vec![
            cpu_then_gpu.clone(),
            gpu_then_cpu.clone(),
            cpu_then_gpu,
            gpu_then_cpu,
        ],
        50,
    );
    tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(job, cap, 4)),
    )
    .await
    .expect("no deadlock")
    .expect("the plan runs");
    let spans = spans();
    assert_eq!(spans.len(), 4, "{spans:?}");
    assert_disjoint(&spans);
}

#[tokio::test]
async fn a_need_that_can_never_fit_fails_naming_both_numbers() {
    let sandbox = Sandbox::new();
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get()) as u32;
    let plan = compile(
        "too-many-cores",
        vec![ResourceNeeds::new().with_cpu_millis((cores + 1) * 1000)],
        0,
    );
    let error = tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(sandbox.job("cores"), 1, 1)),
    )
    .await
    .expect("fails at once")
    .expect_err("more cores than the host has");
    let message = error.to_string();
    assert!(
        message.contains(&format!("needs {} CPU", cores + 1))
            && message.contains(&format!("has {cores} CPU")),
        "{message}"
    );

    let plan = compile(
        "too-much-ram",
        vec![ResourceNeeds::new().with_ram_bytes(3 << 30)],
        0,
    );
    let error = tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(
            plan,
            exec_ctx(sandbox.job("ram"), 1, 1).with_memory_budget(2),
        ),
    )
    .await
    .expect("fails at once")
    .expect_err("more RAM than the budget");
    let message = error.to_string();
    assert!(
        message.contains("needs 3 GiB") && message.contains("budget is 2 GiB"),
        "{message}"
    );
    assert!(spans().is_empty(), "nothing ran");
}
