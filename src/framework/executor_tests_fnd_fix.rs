// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for the general runner's FND-fix package (#146): a plan
//! whose nodes declare needs, or are command nodes, runs under the parallel
//! executor without `BLUT_EXECUTOR=parallel`; a pre-acquired lease wakes the
//! nodes waiting for its permits when it is released; and a node granted
//! after an in-process wait reports `StageAdmitted`, so it folds as running.

// The tests serialize on crate::TEST_ENV_LOCK, a std Mutex held across
// `.await`; it is never contended by real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::commands::stage::{CommandGpuStage, CommandStage};
use crate::framework::artifact::Artifact;
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::admission::ResourceNeeds;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

/// Holds `crate::TEST_ENV_LOCK` with `BLUT_EXECUTOR` unset,
/// `BLUT_ADMISSION_DIR` pointed at a fresh directory and `BLUT_BROKER_CONFIG`
/// at a missing file, restoring all three on drop.
struct Hermetic {
    _admission: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Hermetic {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let admission = tempfile::tempdir().unwrap();
        let saved = ["BLUT_EXECUTOR", "BLUT_ADMISSION_DIR", "BLUT_BROKER_CONFIG"]
            .into_iter()
            .map(|name| (name, std::env::var_os(name)))
            .collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
        unsafe {
            std::env::remove_var("BLUT_EXECUTOR");
            std::env::set_var("BLUT_ADMISSION_DIR", admission.path());
            std::env::set_var(
                "BLUT_BROKER_CONFIG",
                admission.path().join("absent-broker.toml"),
            );
        }
        Self {
            _admission: admission,
            saved,
            _lock: lock,
        }
    }
}

impl Drop for Hermetic {
    fn drop(&mut self) {
        for (name, value) in &self.saved {
            // SAFETY: TEST_ENV_LOCK is still held (dropped after this).
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "fnd-fix-test.tag";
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
#[serde(default)]
struct NapArgs {
    /// Keeps otherwise identical nodes distinct.
    id: u32,
    /// How long the stage runs.
    run_ms: u64,
}

/// When each node ran: `(id, start, stop)`.
static SPANS: std::sync::Mutex<Vec<(u32, Instant, Instant)>> = std::sync::Mutex::new(Vec::new());

/// Sleeps for `run_ms` and records when.
struct Nap;
#[async_trait]
impl Stage for Nap {
    const NAME: &'static str = "fnd_fix_nap";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = NapArgs;
    async fn run(&self, _: &StageContext, _: (), args: &NapArgs) -> Result<Tag, StageError> {
        let start = Instant::now();
        tokio::time::sleep(Duration::from_millis(args.run_ms)).await;
        SPANS.lock().unwrap().push((args.id, start, Instant::now()));
        Ok(Tag(args.id))
    }
}

fn plan_of(
    nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
    needs: Vec<Option<ResourceNeeds>>,
) -> CompiledPlan {
    let mut plan =
        CompiledPlan::from_erased_graph("fnd-fix", serde_json::Value::Null, nodes, vec![]).unwrap();
    for (node, needs) in plan.nodes.iter_mut().zip(needs) {
        node.control.needs = needs;
    }
    plan
}

fn nap(id: u32, run_ms: u64) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (
        Arc::new(Nap) as Arc<dyn StageDyn>,
        serde_json::json!({ "id": id, "run_ms": run_ms }),
    )
}

fn command_node(stage: Arc<dyn StageDyn>) -> (Arc<dyn StageDyn>, serde_json::Value) {
    let args = serde_json::json!({
        "node_id": "a",
        "argv": ["true"],
        "cwd": std::env::temp_dir(),
    });
    (stage, args)
}

#[test]
fn needs_or_a_command_node_pick_the_parallel_executor() {
    let _env = Hermetic::new();
    let ctx = ExecCtx::new(PathBuf::from("/nonexistent-fnd-fix"));
    let mode = |node: (Arc<dyn StageDyn>, serde_json::Value), needs: Option<ResourceNeeds>| {
        auto_executor_mode(&plan_of(vec![node], vec![needs]), &ctx)
    };
    use PreparedExecutorMode::{Parallel, Sequential};
    assert_eq!(mode(nap(0, 0), None), Sequential, "a plain node");
    assert_eq!(
        mode(nap(0, 0), Some(ResourceNeeds::new())),
        Sequential,
        "empty needs ask for nothing"
    );
    assert_eq!(
        mode(nap(0, 0), Some(ResourceNeeds::new().with_cpu_millis(8000))),
        Parallel,
        "a cpu need"
    );
    assert_eq!(
        mode(nap(0, 0), Some(ResourceNeeds::new().with_pool("disk", 1))),
        Parallel,
        "a pool need"
    );
    assert_eq!(
        mode(command_node(Arc::new(CommandStage)), None),
        Parallel,
        "a command node"
    );
    assert_eq!(
        mode(command_node(Arc::new(CommandGpuStage)), None),
        Parallel,
        "a command_gpu node"
    );
    // One such node anywhere in the plan is enough.
    let mixed = plan_of(
        vec![nap(0, 0), nap(1, 0)],
        vec![None, Some(ResourceNeeds::new().with_cpu_millis(1000))],
    );
    assert_eq!(auto_executor_mode(&mixed, &ctx), Parallel);
}

#[tokio::test]
async fn independent_nodes_with_needs_run_side_by_side() {
    let _env = Hermetic::new();
    SPANS.lock().unwrap().clear();
    let jobs = tempfile::tempdir().unwrap();
    let job_dir = jobs.path().join("job-fnd-fix-side-by-side");
    std::fs::create_dir_all(&job_dir).unwrap();
    let ctx = ExecCtx::new(job_dir).with_resource_limit(Resource::Cpu, 2);
    let one_core = || Some(ResourceNeeds::new().with_cpu_millis(1000));
    let plan = plan_of(vec![nap(0, 600), nap(1, 600)], vec![one_core(), one_core()]);
    tokio::time::timeout(Duration::from_secs(30), execute_plan(plan, ctx))
        .await
        .expect("the plan finishes")
        .expect("the plan runs");
    let spans = std::mem::take(&mut *SPANS.lock().unwrap());
    assert_eq!(spans.len(), 2, "{spans:?}");
    let (a, b) = (spans[0], spans[1]);
    assert!(
        a.1 < b.2 && b.1 < a.2,
        "two independent nodes that fit together overlap: {spans:?}"
    );
}

/// A node environment over `ctx`, as the executor builds one, with no host
/// admission layer.
fn node_env(ctx: ExecCtx) -> NodeEnv {
    let training_io_resolver = TrainingIoResolver::from_ctx(&ctx).unwrap();
    NodeEnv {
        checkpoint_root: None,
        invocation: String::new(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody: match &ctx.run_custody {
            Some(run) => crate::framework::stage::LaunchCustody::recorded(run.clone()),
            None => crate::framework::stage::LaunchCustody::given(
                blut_types::trust::DataClass::Internal,
            ),
        },
        status: ctx.status,
        cancel: ctx.cancel,
        resources: ctx.resources,
        gpu: ctx.gpu,
        memory: ctx.memory,
        memory_budget_gib: ctx.memory_budget_gib,
        launch_target: ctx.launch_target,
        device_index: ctx.device_index,
        fb_warm: ctx.fb_warm,
        admitted_workers: ctx.admitted_workers,
        admitted_batch_size: ctx.admitted_batch_size,
        training_io_profiles: std::sync::RwLock::new(HashMap::new()),
        training_io_resolver,
        bypass_cache: false,
        recipe_name: "fnd-fix".into(),
        on_retry: None,
        deadline: ctx.deadline,
        diverged: Arc::new(std::sync::Mutex::new(HashMap::new())),
        #[cfg(feature = "p2p")]
        dispatch_policy: None,
        #[cfg(feature = "p2p")]
        execution_adapter: None,
        job_id: String::new(),
        host_admission: None,
        class: blut_types::admission::QueueClass::Interactive,
        admission_wait: None,
        node_slice: None,
        remote: None,
        admission_notify: Arc::new(tokio::sync::Notify::new()),
        run_env: Arc::new(Vec::new()),
        ticket_meta: blut_types::sched::TicketMeta::default(),
        node_class_settings: None,
        node_ram_ceiling: None,
        node_cpu_admission: false,
        plan_facts: Arc::new(Vec::new()),
    }
}

/// One Cpu permit, nothing else.
fn one_cpu() -> AdmissionRequest {
    AdmissionRequest {
        resources: vec![Resource::Cpu],
        gpu: None,
        memory_gib: 0,
        host_needs: ResourceNeeds::default(),
        host_label: None,
        host_step: None,
        preemptible: false,
        drain: false,
    }
}

/// Wait until node `idx` reports `StageBlocked`: it has tried, missed and
/// is waiting.
async fn blocked(events: &mut tokio::sync::broadcast::Receiver<StageEvent>, idx: u32) {
    loop {
        match events.recv().await {
            Ok(StageEvent::StageBlocked { node_idx, .. }) if node_idx == idx => return,
            Ok(_) => {}
            Err(error) => panic!("status stream ended before node {idx} blocked: {error}"),
        }
    }
}

#[tokio::test]
async fn a_released_pre_acquired_lease_wakes_an_admission_waiter_at_once() {
    let _env = Hermetic::new();
    let jobs = tempfile::tempdir().unwrap();
    let ctx =
        ExecCtx::new(jobs.path().join("job-fnd-fix-notify")).with_resource_limit(Resource::Cpu, 1);
    let mut events = ctx.status.subscribe();
    let env = node_env(ctx);
    let request = one_cpu();
    let lease = try_preacquire_admission(&request, &env).expect("the idle permit is free");

    let waiter = async {
        let lease = acquire_admission(&request, &env, 1, "waiter", None).await;
        (lease, Instant::now())
    };
    let release = async {
        blocked(&mut events, 1).await;
        // Well inside the waiter's retry tick, so only a signal wakes it soon.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let released = Instant::now();
        drop(lease);
        released
    };
    let ((granted, granted_at), released_at) =
        tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(waiter, release)
        })
        .await
        .expect("the waiter is granted");
    assert!(granted.is_ok(), "the waiter is admitted");
    let late = granted_at.saturating_duration_since(released_at);
    assert!(
        late < ADMISSION_RETRY_TICK / 2,
        "the waiter noticed the release {late:?} after it, not at once"
    );
}

#[tokio::test]
async fn an_in_process_wait_that_blocked_ends_with_stage_admitted() {
    let _env = Hermetic::new();
    let jobs = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(jobs.path().join("job-fnd-fix-admitted"))
        .with_resource_limit(Resource::Cpu, 1);
    let mut events = ctx.status.subscribe();
    let env = node_env(ctx);
    let request = one_cpu();

    // Granted at once: no wait, so nothing to end.
    let Ok(first) = acquire_admission(&request, &env, 0, "first", None).await else {
        panic!("the idle permit is free");
    };
    let waiter = acquire_admission(&request, &env, 1, "waiter", None);
    let release = async {
        blocked(&mut events, 1).await;
        drop(first);
    };
    let (granted, ()) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(waiter, release)
    })
    .await
    .expect("the waiter is granted");
    assert!(granted.is_ok(), "the waiter is admitted");

    let mut admitted = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let StageEvent::StageAdmitted {
            node_idx, grant, ..
        } = event
        {
            admitted.push((node_idx, grant));
        }
    }
    assert_eq!(
        admitted,
        vec![(1, None)],
        "only the node that waited reports its admission, with no host grant"
    );
}

#[tokio::test]
async fn a_node_admitted_after_an_in_process_wait_folds_as_running() {
    let _env = Hermetic::new();
    SPANS.lock().unwrap().clear();
    let jobs = tempfile::tempdir().unwrap();
    let job_dir = jobs.path().join("job-fnd-fix-fold");
    std::fs::create_dir_all(&job_dir).unwrap();
    // The wait comes from in-process CPU admission (off by default).
    let ctx = ExecCtx::new(job_dir.clone())
        .with_resource_limit(Resource::Cpu, 1)
        .with_cpu_admission(true);
    let one_core = || Some(ResourceNeeds::new().with_cpu_millis(1000));
    let plan = plan_of(vec![nap(0, 300), nap(1, 300)], vec![one_core(), one_core()]);
    let graph = plan.graph_structure().unwrap();
    tokio::time::timeout(Duration::from_secs(30), execute_plan(plan, ctx))
        .await
        .expect("the plan finishes")
        .expect("the plan runs");

    let lines: Vec<String> = std::fs::read_to_string(job_dir.join("status.jsonl"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    let line_of = |kind: &str, idx: u64| {
        lines.iter().position(|line| {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            value["kind"] == kind && value["node_idx"] == idx
        })
    };
    // The two nodes cannot share the one permit, so one of them waited.
    let waiter = (0..2u64)
        .find(|&idx| line_of("stage_blocked", idx).is_some())
        .unwrap_or_else(|| panic!("one node waits for the permit: {lines:#?}"));
    let end = line_of("stage_end", waiter).expect("the waiter ends");
    let blocked_at = line_of("stage_blocked", waiter).unwrap();
    let status = |upto: usize| {
        crate::framework::graph::fold_job(&graph, &lines[..upto])[waiter as usize].status
    };
    assert_eq!(
        status(blocked_at + 1),
        Some(crate::framework::graph::NodeStatus::Blocked),
        "the wait reads as blocked"
    );
    assert_eq!(
        status(end),
        Some(crate::framework::graph::NodeStatus::Running),
        "once granted, the node reads as running before it ends: {lines:#?}"
    );
}

#[tokio::test]
async fn reading_admission_state_creates_no_directory() {
    let _env = Hermetic::new();
    let root = tempfile::tempdir().unwrap();
    let admission = root.path().join("admission");
    // SAFETY: Hermetic holds TEST_ENV_LOCK and restores the variable.
    unsafe { std::env::set_var("BLUT_ADMISSION_DIR", &admission) };
    let job = "job-fnd-fix-reads";
    let job_dir = root.path().join("jobs").join(job);
    std::fs::create_dir_all(&job_dir).unwrap();

    // A plan run asks whether each node is paused before admitting it.
    let plan = plan_of(vec![nap(0, 0), nap(1, 0)], vec![None, None]);
    tokio::time::timeout(
        Duration::from_secs(30),
        execute_plan(plan, ExecCtx::new(job_dir)),
    )
    .await
    .expect("the plan finishes")
    .expect("the plan runs");
    assert!(!crate::pause::is_paused(job, 0));
    assert!(crate::pause::paused_nodes(job).unwrap().is_empty());
    assert!(crate::pause::read_pause(job, 0).unwrap().is_none());
    assert!(crate::pause::list_all().unwrap().is_empty());
    crate::pause::clear_pause(job, None).unwrap();
    assert!(crate::broker::ledger::queue_entries().unwrap().is_empty());
    assert!(crate::broker::ledger::pool_usage().unwrap().is_empty());
    assert!(
        !admission.exists(),
        "a read created {}",
        admission.display()
    );

    // A write creates it.
    crate::pause::record_pause(job, 0, &crate::pause::PauseRecord::new(None)).unwrap();
    assert!(crate::pause::is_paused(job, 0));
    assert!(admission.is_dir());
}

/// A request that runs here carried a class from the tenant alone: a launch
/// whose custody was Restricted was Internal to the local adapter. It now
/// carries the launch custody as it is when asked.
#[test]
fn a_local_request_carries_the_launch_custody() {
    use crate::framework::execution::DataClassification;
    let td = tempfile::tempdir().unwrap();
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let class = |ctx: ExecCtx| super::request::local_class(&node_env(ctx));
    let ctx = |run: &std::sync::Arc<crate::custody::gate::RunCustody>| {
        ExecCtx::new(td.path().join(run.job_id())).with_run_custody(run.clone())
    };
    let open = crate::custody::gate::testing::open_run(judge.clone(), td.path(), "open");
    assert_eq!(class(ctx(&open)), DataClassification::Internal);
    let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
    assert_eq!(
        class(ctx(&open).with_tenant(clinical)),
        DataClassification::Restricted
    );
    let tightened = crate::custody::gate::testing::open_run(judge, td.path(), "tightened");
    tightened
        .tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
        .unwrap();
    assert_eq!(class(ctx(&tightened)), DataClassification::Restricted);
}
