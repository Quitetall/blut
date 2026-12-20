// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for the host admission ledger, slices and GPU grants (#138, P138-exec).
//!
//! In-process admission is all-or-nothing across resources and honours
//! per-node needs: nodes whose needs cannot share the box never overlap,
//! crossed needs never deadlock, a waiting node holds no permit, a cancelled
//! wait leaks nothing, and a node held by the host gives its local permits
//! back while it waits.

// The tests serialize on one std Mutex held across `.await`, as
// executor_tests.rs does; it is never contended by real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::framework::artifact::Artifact;
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::admission::{HoldKind, HoldReason, ResourceNeeds};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Generous bound on every plan here: a deadlock shows as this timeout.
const DEADLOCK_BOUND: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "gr138-test.tag";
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
    /// Distinguishes otherwise identical nodes, so none is a cache hit or an
    /// in-flight duplicate of another.
    #[serde(default)]
    id: u32,
    /// How long the stage runs.
    #[serde(default)]
    run_ms: u64,
}

/// When each node ran: `(node_idx, start, stop)`.
static SPANS: std::sync::Mutex<Vec<(u32, Instant, Instant)>> = std::sync::Mutex::new(Vec::new());

fn take_spans() -> Vec<(u32, Instant, Instant)> {
    let mut spans = std::mem::take(&mut *SPANS.lock().unwrap());
    spans.sort_by_key(|span| span.1);
    spans
}

/// Runs for `run_ms` and records when.
struct Work;
#[async_trait]
impl Stage for Work {
    const NAME: &'static str = "gr138_work";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = WorkArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &WorkArgs) -> Result<Tag, StageError> {
        let start = Instant::now();
        tokio::time::sleep(Duration::from_millis(args.run_ms)).await;
        SPANS
            .lock()
            .unwrap()
            .push((ctx.node_idx, start, Instant::now()));
        Ok(Tag(args.id))
    }
}

/// `Work` after an upstream node.
struct WorkAfter;
#[async_trait]
impl Stage for WorkAfter {
    const NAME: &'static str = "gr138_work_after";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = Tag;
    type Output = Tag;
    type Args = WorkArgs;
    async fn run(&self, ctx: &StageContext, _: Tag, args: &WorkArgs) -> Result<Tag, StageError> {
        let start = Instant::now();
        tokio::time::sleep(Duration::from_millis(args.run_ms)).await;
        SPANS
            .lock()
            .unwrap()
            .push((ctx.node_idx, start, Instant::now()));
        Ok(Tag(args.id))
    }
}

/// Signals `running` when it starts, then keeps its admission until the test
/// signals `open` or the plan is cancelled.
struct Gate {
    running: Arc<tokio::sync::Notify>,
    open: Arc<tokio::sync::Notify>,
}
#[async_trait]
impl Stage for Gate {
    const NAME: &'static str = "gr138_gate";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = WorkArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &WorkArgs) -> Result<Tag, StageError> {
        self.running.notify_one();
        tokio::select! {
            _ = self.open.notified() => Ok(Tag(args.id)),
            _ = ctx.cancel.cancelled() => Err(StageError::Cancelled),
        }
    }
}

/// Finishes once `signal` fires: orders its downstream after an event in
/// another branch (a gate running, a node held by the host).
struct After {
    signal: Arc<tokio::sync::Notify>,
}
#[async_trait]
impl Stage for After {
    const NAME: &'static str = "gr138_after";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = WorkArgs;
    async fn run(&self, _: &StageContext, _: (), args: &WorkArgs) -> Result<Tag, StageError> {
        self.signal.notified().await;
        Ok(Tag(args.id))
    }
}

/// A stage declaring CPU, network, GPU and 7 GiB, for the envelope mapping.
struct Declared;
#[async_trait]
impl Stage for Declared {
    const NAME: &'static str = "gr138_declared";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu, Resource::Network, Resource::Gpu];
    const MEMORY_GIB: u32 = 7;
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = WorkArgs;
    async fn run(&self, _: &StageContext, _: (), args: &WorkArgs) -> Result<Tag, StageError> {
        Ok(Tag(args.id))
    }
}

/// A CPU need and a Cpu semaphore size such that two such nodes never fit
/// together ("3 of 4"). `for_explicit_needs` refuses a need above the host's
/// core count, so smaller hosts get a smaller pair with the same property.
fn cpu_need_and_cap() -> (u32, usize) {
    match std::thread::available_parallelism().map_or(1, |n| n.get()) {
        1 => (1, 1),
        2 => (2, 3),
        _ => (3, 4),
    }
}

fn cpu(cores: u32) -> ResourceNeeds {
    ResourceNeeds::new().with_cpu_millis(cores * 1000)
}

fn node<S: Stage + 'static>(
    stage: S,
    id: u32,
    run_ms: u64,
) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (
        Arc::new(stage) as Arc<dyn StageDyn>,
        serde_json::json!({ "id": id, "run_ms": run_ms }),
    )
}

fn plan_with_needs(
    name: &str,
    nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
    edges: Vec<(u32, u32)>,
    needs: Vec<Option<ResourceNeeds>>,
) -> CompiledPlan {
    let mut plan =
        CompiledPlan::from_erased_graph(name, serde_json::Value::Null, nodes, edges).unwrap();
    for (node, needs) in plan.nodes.iter_mut().zip(needs) {
        node.control.needs = needs;
    }
    plan
}

fn exec_ctx(job_dir: PathBuf, cpu_cap: usize, nodes: usize) -> ExecCtx {
    std::fs::create_dir_all(&job_dir).unwrap();
    let mut ctx = ExecCtx::new(job_dir)
        .with_resource_limit(Resource::Cpu, cpu_cap)
        .with_resource_limit(Resource::Gpu, 1)
        .with_max_in_flight(nodes);
    ctx.dag_optimizer = None;
    // These tests are about in-process CPU admission: declared cpu= takes
    // permits only with `[queue.admission] cpu` on.
    ctx.node_cpu_admission = true;
    ctx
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

/// `(node_idx, resource tag)` of every `stage_blocked` line of `job`.
fn blocked_lines(job: &Path) -> Vec<(u64, String)> {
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

/// Wait for the `StageBlocked` of `node_idx` on `resource`.
async fn blocked_on(
    events: &mut tokio::sync::broadcast::Receiver<StageEvent>,
    node_idx: u32,
    resource: Resource,
) {
    tokio::time::timeout(DEADLOCK_BOUND, async {
        loop {
            match events.recv().await {
                Ok(StageEvent::StageBlocked {
                    node_idx: idx,
                    resource: blocked,
                    ..
                }) if idx == node_idx && blocked == resource => return,
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(error) => panic!("status closed before node {node_idx} blocked: {error}"),
            }
        }
    })
    .await
    .expect("the node blocks");
}

// ── Envelope mapping ───────────────────────────────────────────────────

#[test]
fn explicit_needs_replace_the_stage_envelope() {
    let args = serde_json::json!({ "id": 0, "run_ms": 0 });
    let needs = ResourceNeeds::new()
        .with_cpu_millis(2500)
        .with_ram_bytes(3 << 29)
        .with_gpu(2, 8192);
    let request =
        AdmissionRequest::for_stage(&Declared, &args, 16, None, Some(&needs), true).unwrap();
    assert_eq!(
        request.resources,
        vec![
            Resource::Cpu,
            Resource::Cpu,
            Resource::Cpu,
            Resource::Network
        ],
        "ceil(2500 / 1000) Cpu permits; network kept"
    );
    assert_eq!(request.memory_gib, 2, "ceil(1.5 GiB)");
    assert_eq!(
        request.gpu,
        Some(crate::broker::gpu::GpuRequest {
            count: 2,
            min_vram_mib: 8192,
            exclusive: true,
        })
    );
    assert_eq!(request.host_needs, needs);

    let none = ResourceNeeds::new();
    let request =
        AdmissionRequest::for_stage(&Declared, &args, 16, None, Some(&none), true).unwrap();
    assert_eq!(
        request.resources,
        vec![Resource::Cpu, Resource::Network],
        "at least one Cpu permit"
    );
    assert_eq!(request.memory_gib, 0);
    assert_eq!(request.gpu, None, "a zero GPU need takes no device");
}

#[test]
fn without_needs_the_request_is_unchanged() {
    let args = serde_json::json!({ "id": 0, "run_ms": 0 });
    let request = AdmissionRequest::for_stage(&Declared, &args, 16, None, None, true).unwrap();
    assert_eq!(request.resources, vec![Resource::Cpu, Resource::Network]);
    assert_eq!(request.memory_gib, 7);
    assert_eq!(
        request.gpu,
        Some(<Declared as Stage>::gpu_request(
            &Declared,
            &WorkArgs::default()
        ))
    );
    let clamped = AdmissionRequest::for_stage(&Declared, &args, 4, None, None, true).unwrap();
    assert_eq!(clamped.memory_gib, 4, "the historical clamp to the budget");
}

#[test]
fn a_need_that_can_never_fit_names_both_numbers() {
    let args = serde_json::json!({ "id": 0, "run_ms": 0 });
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let too_many = cpu(cores as u32 + 1);
    let error =
        AdmissionRequest::for_stage(&Work, &args, 16, None, Some(&too_many), true).unwrap_err();
    assert!(
        error.contains(&format!("needs {} CPU", cores + 1))
            && error.contains(&format!("has {cores} CPU")),
        "{error}"
    );
    let too_much = ResourceNeeds::new().with_ram_bytes(5 << 30);
    let error =
        AdmissionRequest::for_stage(&Work, &args, 4, None, Some(&too_much), true).unwrap_err();
    assert!(
        error.contains("needs 5 GiB") && error.contains("budget is 4 GiB"),
        "{error}"
    );
}

#[test]
fn without_cpu_admission_a_declared_cpu_takes_no_permit_and_never_overflows() {
    let args = serde_json::json!({ "id": 0, "run_ms": 0 });
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let needs = cpu(cores as u32 + 1).with_ram_bytes(1 << 30);
    // Off: the stage's own declarations stand, and cpu= above the machine's
    // cores is no error.
    let request =
        AdmissionRequest::for_stage(&Declared, &args, 16, None, Some(&needs), false).unwrap();
    assert_eq!(request.resources, vec![Resource::Cpu, Resource::Network]);
    assert_eq!(request.memory_gib, 1, "ram still maps to memory permits");
    assert_eq!(request.host_needs, needs, "the need is still recorded");
    // On: the same declaration is refused, as before.
    assert!(AdmissionRequest::for_stage(&Declared, &args, 16, None, Some(&needs), true).is_err());
    // ExecCtx starts with it off.
    assert!(!crate::framework::ExecCtx::new(std::env::temp_dir()).node_cpu_admission);
}

// ── All-or-nothing ─────────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nodes_needing_three_of_four_cpus_never_overlap() {
    let _g = lock();
    take_spans();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    let job = td.path().join("job-gr138-cpu");
    let plan = plan_with_needs(
        "gr138-cpu",
        (0..3).map(|id| node(Work, id, 150)).collect(),
        vec![],
        vec![Some(cpu(need)); 3],
    );
    tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(job.clone(), cap, 3)),
    )
    .await
    .expect("no deadlock")
    .expect("the plan runs");

    let spans = take_spans();
    assert_eq!(spans.len(), 3, "{spans:?}");
    assert_disjoint(&spans);
    let blocked = blocked_lines(&job);
    assert!(!blocked.is_empty(), "the waiting nodes report a block");
    for idx in 0..3u64 {
        let cpu_blocks = blocked
            .iter()
            .filter(|(node, resource)| *node == idx && resource == "cpu")
            .count();
        assert!(
            cpu_blocks <= 1,
            "one stage_blocked per resource per wait: {blocked:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn crossed_cpu_and_gpu_needs_both_finish() {
    let _g = lock();
    take_spans();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    // {cpu, gpu} and {gpu, cpu}, plus a GPU-only and a CPU-only node that
    // fill the gaps the first two leave.
    let plan = plan_with_needs(
        "gr138-crossed",
        (0..4).map(|id| node(Work, id, 100)).collect(),
        vec![],
        vec![
            Some(cpu(need).with_gpu(1, 0)),
            Some(
                ResourceNeeds::new()
                    .with_gpu(1, 0)
                    .with_cpu_millis(need * 1000),
            ),
            Some(ResourceNeeds::new().with_gpu(1, 0)),
            Some(cpu(1)),
        ],
    );
    tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(td.path().join("job-gr138-crossed"), cap, 4)),
    )
    .await
    .expect("no deadlock")
    .expect("the plan runs");

    let spans = take_spans();
    assert_eq!(spans.len(), 4, "{spans:?}");
    let gpu_spans: Vec<_> = spans.iter().copied().filter(|span| span.0 != 3).collect();
    assert_disjoint(&gpu_spans);
}

/// Node 0 holds its needs until `open` is signalled; node 2 asks for its
/// needs only once node 0 is running (node 1 orders it), so node 2 is the
/// one that waits.
fn gated_plan(
    name: &str,
    gate_needs: ResourceNeeds,
    waiter_needs: ResourceNeeds,
) -> (CompiledPlan, Arc<tokio::sync::Notify>) {
    let running = Arc::new(tokio::sync::Notify::new());
    let open = Arc::new(tokio::sync::Notify::new());
    let plan = plan_with_needs(
        name,
        vec![
            node(
                Gate {
                    running: running.clone(),
                    open: open.clone(),
                },
                0,
                0,
            ),
            node(After { signal: running }, 1, 0),
            node(WorkAfter, 2, 10),
        ],
        vec![(1, 2)],
        vec![Some(gate_needs), None, Some(waiter_needs)],
    );
    (plan, open)
}

#[tokio::test]
async fn a_waiting_node_holds_no_cpu_permit() {
    let _g = lock();
    take_spans();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    // Node 0 holds the only GPU (and one Cpu permit); node 2 needs the GPU
    // and `need` Cpu permits.
    let (plan, open) = gated_plan(
        "gr138-waiting",
        ResourceNeeds::new().with_gpu(1, 0),
        cpu(need).with_gpu(1, 0),
    );
    let ctx = exec_ctx(td.path().join("job-gr138-waiting"), cap, 3);
    let cpu_sem = ctx.resources[&Resource::Cpu].clone();
    let mut events = ctx.status.subscribe();
    let run = tokio::spawn(ParallelExecutor::execute(plan, ctx));

    blocked_on(&mut events, 2, Resource::Gpu).await;
    // On this current-thread runtime a read cannot interleave with a try, so
    // it sees the permits as they are between tries.
    assert_eq!(
        cpu_sem.available_permits(),
        cap - 1,
        "only the GPU holder's one Cpu permit is taken"
    );
    // Across a retry tick, still nothing held.
    tokio::time::sleep(ADMISSION_RETRY_TICK + Duration::from_millis(200)).await;
    assert_eq!(cpu_sem.available_permits(), cap - 1);

    open.notify_one();
    tokio::time::timeout(DEADLOCK_BOUND, run)
        .await
        .expect("the plan finishes")
        .unwrap()
        .expect("the plan runs");
    assert_eq!(cpu_sem.available_permits(), cap);
    assert_eq!(take_spans().len(), 1);
}

#[tokio::test]
async fn cancelling_a_waiting_node_leaks_nothing() {
    let _g = lock();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    let (plan, _open) = gated_plan(
        "gr138-cancel",
        ResourceNeeds::new().with_gpu(1, 0).with_ram_bytes(1 << 30),
        cpu(need).with_gpu(1, 0).with_ram_bytes(2 << 30),
    );
    let ctx = exec_ctx(td.path().join("job-gr138-cancel"), cap, 3).with_memory_budget(4);
    let cpu_sem = ctx.resources[&Resource::Cpu].clone();
    let memory = ctx.memory.clone();
    let gpu = ctx.gpu.clone();
    let cancel = ctx.cancel.clone();
    let mut events = ctx.status.subscribe();
    let run = tokio::spawn(ParallelExecutor::execute(plan, ctx));

    blocked_on(&mut events, 2, Resource::Gpu).await;
    assert_eq!(memory.available_permits(), 3, "only the holder's 1 GiB");
    cancel.cancel();
    let result = tokio::time::timeout(DEADLOCK_BOUND, run)
        .await
        .expect("cancel ends the plan")
        .unwrap();
    assert!(
        matches!(result, Err(PlanError::Cancelled)),
        "{:?}",
        result.err()
    );
    assert_eq!(cpu_sem.available_permits(), cap, "no Cpu permit leaked");
    assert_eq!(memory.available_permits(), 4, "no memory leaked");
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_some(),
        "no GPU leaked"
    );
}

#[tokio::test]
async fn an_unsatisfiable_gpu_need_fails_instead_of_waiting() {
    let _g = lock();
    let td = tempfile::tempdir().unwrap();
    let plan = plan_with_needs(
        "gr138-unsatisfiable",
        vec![node(Work, 0, 0)],
        vec![],
        vec![Some(ResourceNeeds::new().with_gpu(1, 1 << 20))],
    );
    let error = tokio::time::timeout(
        DEADLOCK_BOUND,
        ParallelExecutor::execute(plan, exec_ctx(td.path().join("job-gr138-vram"), 1, 1)),
    )
    .await
    .expect("fails at once")
    .expect_err("no device has 1 TiB of VRAM");
    assert!(error.to_string().contains("GPU admission"), "{error}");
}

// ── Host layer ─────────────────────────────────────────────────────────

/// Holds node `held` until `released` is set, signalling `held_signal` at
/// each hold; admits everything else. Records the free Cpu permits at every
/// ask about `held`.
#[derive(Debug)]
struct HoldFirst {
    held: u32,
    released: AtomicBool,
    held_signal: Arc<tokio::sync::Notify>,
    cpu: Arc<tokio::sync::Semaphore>,
    free_at_ask: std::sync::Mutex<Vec<usize>>,
    calls: std::sync::Mutex<Vec<String>>,
}

impl HostAdmission for HoldFirst {
    fn name(&self) -> &str {
        "hold-first"
    }
    fn enqueue(&self, q: &AdmissionQuery) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("enqueue {}", q.node_idx));
    }
    fn try_admit(&self, q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        if q.node_idx != self.held {
            return HostVerdict::Admit(HostLease::new("hold-first"));
        }
        self.free_at_ask
            .lock()
            .unwrap()
            .push(self.cpu.available_permits());
        if self.released.load(Ordering::SeqCst) {
            return HostVerdict::Admit(HostLease::new("hold-first"));
        }
        self.held_signal.notify_one();
        HostVerdict::Hold(vec![HoldReason::new("test-hold", HoldKind::Capacity)])
    }
    fn withdraw(&self, q: &AdmissionQuery) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("withdraw {}", q.node_idx));
    }
    fn poll_interval(&self) -> Duration {
        Duration::from_millis(20)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_node_held_by_the_host_releases_its_local_permits() {
    let _g = lock();
    take_spans();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    // Node 0 is held by the host until node 2 has run. Node 2 needs the same
    // Cpu permits and starts only after node 1 saw node 0 held. If a held
    // node kept its local permits, node 2 could never start and node 0 would
    // never be released.
    let held_signal = Arc::new(tokio::sync::Notify::new());
    let plan = plan_with_needs(
        "gr138-host-hold",
        vec![
            node(Work, 0, 10),
            node(
                After {
                    signal: held_signal.clone(),
                },
                1,
                0,
            ),
            node(WorkAfter, 2, 50),
        ],
        vec![(1, 2)],
        vec![Some(cpu(need)), None, Some(cpu(need))],
    );
    let ctx = exec_ctx(td.path().join("job-gr138-host"), cap, 3);
    let cpu_sem = ctx.resources[&Resource::Cpu].clone();
    let host = Arc::new(HoldFirst {
        held: 0,
        released: AtomicBool::new(false),
        held_signal,
        cpu: cpu_sem.clone(),
        free_at_ask: std::sync::Mutex::new(Vec::new()),
        calls: std::sync::Mutex::new(Vec::new()),
    });
    let ctx = ctx.with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    let mut events = ctx.status.subscribe();
    let watcher = {
        let host = host.clone();
        tokio::spawn(async move {
            // Release node 0 once node 2 has finished.
            loop {
                match events.recv().await {
                    Ok(StageEvent::StageEnd { node_idx: 2, .. }) => {
                        host.released.store(true, Ordering::SeqCst);
                        return;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(_) => return,
                }
            }
        })
    };
    tokio::time::timeout(DEADLOCK_BOUND, ParallelExecutor::execute(plan, ctx))
        .await
        .expect("a held node does not hoard local permits")
        .expect("the plan runs");
    watcher.await.unwrap();

    let spans = take_spans();
    let span = |idx: u32| spans.iter().find(|span| span.0 == idx).copied().unwrap();
    assert!(
        span(2).2 <= span(0).1,
        "node 2 ran while node 0 was held: {spans:?}"
    );
    let free = host.free_at_ask.lock().unwrap().clone();
    assert!(free.len() >= 2, "held, then admitted: {free:?}");
    assert!(
        free.iter().all(|&free| free == cap - need as usize),
        "the host is asked only with the in-process permits in hand: {free:?}"
    );
    assert_eq!(cpu_sem.available_permits(), cap);
    let calls = host.calls.lock().unwrap().clone();
    assert_eq!(
        calls.iter().filter(|call| *call == "enqueue 0").count(),
        1,
        "filed once: {calls:?}"
    );
}

/// Admits every node at once.
#[derive(Debug)]
struct AdmitAll;

impl HostAdmission for AdmitAll {
    fn name(&self) -> &str {
        "admit-all"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        HostVerdict::Admit(HostLease::new("admit-all"))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_admission_wait_starts_at_the_first_host_ask() {
    let _g = lock();
    take_spans();
    let (need, cap) = cpu_need_and_cap();
    let td = tempfile::tempdir().unwrap();
    // One node waits about 300 ms for the other's Cpu permits, far beyond
    // the 50 ms admission wait; each is admitted at its first host ask.
    let plan = plan_with_needs(
        "gr138-wait",
        (0..2).map(|id| node(Work, id, 300)).collect(),
        vec![],
        vec![Some(cpu(need)); 2],
    );
    let ctx = exec_ctx(td.path().join("job-gr138-wait"), cap, 2)
        .with_host_admission(Some(Arc::new(AdmitAll) as Arc<dyn HostAdmission>))
        .with_admission_wait(Some(Duration::from_millis(50)));
    tokio::time::timeout(DEADLOCK_BOUND, ParallelExecutor::execute(plan, ctx))
        .await
        .expect("no deadlock")
        .expect("waiting for sibling nodes is not host admission");
    let spans = take_spans();
    assert_eq!(spans.len(), 2);
    assert_disjoint(&spans);
}
