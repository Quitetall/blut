//! Executor test suite — fixture stages + end-to-end plan/cache/retry
//! integration tests. Split out of `executor.rs` purely for navigability
//! (the suite had grown larger than the executor itself); mounted as
//! `executor::tests`, so `use super::*` still resolves to the executor
//! module's private items exactly as before the split. The shared fixtures
//! live here; the tests are grouped by area under `tests/`.

// intentional (BLD-C2): the executor tests serialize on a process-wide
// `TEST_LOCK` std Mutex held across `.await` to stop concurrent tests from
// racing on the shared content cache / job dirs. A std guard across an await
// is exactly the pattern clippy flags, but here it is the deliberate
// serialization mechanism — the guard is never contended by real async work,
// only by the test harness, so it cannot deadlock the runtime.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::backends::LamuTrainerBackend;
use crate::framework::artifact::Artifact;
use crate::framework::compat::Compatible;
use crate::framework::object_store::{BlockingObjectStore, ObjectKey};
use crate::framework::plan::{CompiledConditionGate, ExecutionOverrides, Plan};
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::partition::{PartitionKey, PartitionValue};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

// The suite is split by area; each file glob-imports this module.
mod atomic_outputs;
mod cache_key;
mod control_kill;
mod custody;
mod divergence;
mod gpu_release;
mod gpu_sampler_leak;
mod lifecycle;
mod parallel_exec;
mod retry;
mod runtime_spawn;
mod seeded;

use atomic_outputs::*;
use cache_key::*;
use divergence::*;
use parallel_exec::*;

fn speculative_admission_fixture() -> (
    HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    crate::broker::gpu::GpuScheduler,
    Arc<tokio::sync::Semaphore>,
) {
    let resources = HashMap::from([
        (Resource::Cpu, Arc::new(tokio::sync::Semaphore::new(1))),
        (Resource::Network, Arc::new(tokio::sync::Semaphore::new(1))),
        (Resource::Disk, Arc::new(tokio::sync::Semaphore::new(1))),
    ]);
    let gpu = crate::broker::gpu::GpuScheduler::new(crate::broker::gpu::GpuInventory::homogeneous(
        1, 40_960,
    ));
    let memory = Arc::new(tokio::sync::Semaphore::new(4));
    (resources, gpu, memory)
}

fn speculative_admission_request() -> AdmissionRequest {
    AdmissionRequest {
        resources: vec![Resource::Cpu, Resource::Network, Resource::Disk],
        gpu: Some(crate::broker::gpu::GpuRequest::default()),
        memory_gib: 3,
        host_needs: blut_types::admission::ResourceNeeds::default(),
        host_label: None,
        host_step: None,
        preemptible: false,
        drain: false,
    }
}

#[test]
fn speculative_admission_try_holds_and_releases_complete_envelope() {
    let (resources, gpu, memory) = speculative_admission_fixture();
    let lease =
        try_acquire_admission_from(&speculative_admission_request(), &resources, &gpu, &memory)
            .expect("the complete idle envelope is immediately available");

    assert!(resources.values().all(|sem| sem.available_permits() == 0));
    assert_eq!(memory.available_permits(), 1);
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_none()
    );

    drop(lease);
    assert!(resources.values().all(|sem| sem.available_permits() == 1));
    assert_eq!(memory.available_permits(), 4);
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_some()
    );
}

#[test]
fn speculative_admission_try_resource_contention_touches_later_gates() {
    let (resources, gpu, memory) = speculative_admission_fixture();
    let held_cpu = resources[&Resource::Cpu]
        .clone()
        .try_acquire_owned()
        .expect("hold CPU");

    assert!(
        try_acquire_admission_from(&speculative_admission_request(), &resources, &gpu, &memory,)
            .is_none()
    );
    assert_eq!(resources[&Resource::Network].available_permits(), 1);
    assert_eq!(resources[&Resource::Disk].available_permits(), 1);
    assert_eq!(memory.available_permits(), 4);
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_some()
    );
    drop(held_cpu);
}

#[test]
fn speculative_admission_try_gpu_contention_rolls_back_resources() {
    let (resources, gpu, memory) = speculative_admission_fixture();
    let held_gpu = gpu
        .try_acquire(crate::broker::gpu::GpuRequest::default())
        .expect("hold GPU");

    assert!(
        try_acquire_admission_from(&speculative_admission_request(), &resources, &gpu, &memory,)
            .is_none()
    );
    assert!(resources.values().all(|sem| sem.available_permits() == 1));
    assert_eq!(memory.available_permits(), 4);
    drop(held_gpu);
}

#[test]
fn speculative_admission_try_memory_contention_rolls_back_resources_and_gpu() {
    let (resources, gpu, memory) = speculative_admission_fixture();
    let held_memory = memory
        .clone()
        .try_acquire_many_owned(4)
        .expect("hold memory");

    assert!(
        try_acquire_admission_from(&speculative_admission_request(), &resources, &gpu, &memory,)
            .is_none()
    );
    assert!(resources.values().all(|sem| sem.available_permits() == 1));
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_some()
    );
    drop(held_memory);
}

#[test]
fn speculative_admission_preserves_ordinary_heterogeneous_vram_device() {
    let resources = HashMap::new();
    let gpu = crate::broker::gpu::GpuScheduler::new(
        crate::broker::gpu::GpuInventory::from_devices(vec![
            crate::broker::gpu::GpuDevice {
                index: 0,
                uuid: "GPU-40G".into(),
                vram_total_mib: 40_960,
                vram_free_mib: 40_960,
                model: "40 GiB fixture".into(),
            },
            crate::broker::gpu::GpuDevice {
                index: 1,
                uuid: "GPU-8G".into(),
                vram_total_mib: 8_192,
                vram_free_mib: 8_192,
                model: "8 GiB fixture".into(),
            },
        ]),
    );
    let memory = Arc::new(tokio::sync::Semaphore::new(0));
    let candidate = AdmissionRequest {
        resources: Vec::new(),
        gpu: Some(crate::broker::gpu::GpuRequest {
            count: 1,
            min_vram_mib: 0,
            exclusive: true,
        }),
        memory_gib: 0,
        host_needs: blut_types::admission::ResourceNeeds::default(),
        host_label: None,
        host_step: None,
        preemptible: false,
        drain: false,
    };
    let ordinary = AdmissionRequest {
        resources: Vec::new(),
        gpu: Some(crate::broker::gpu::GpuRequest {
            count: 1,
            min_vram_mib: 32_768,
            exclusive: true,
        }),
        memory_gib: 0,
        host_needs: blut_types::admission::ResourceNeeds::default(),
        host_label: None,
        host_step: None,
        preemptible: false,
        drain: false,
    };
    let ordinary_demands = HashMap::from([(7, ordinary.clone())]);

    let speculative_lease =
        admission_is_spare_after_ordinary(&candidate, &ordinary_demands, &resources, &gpu, &memory)
            .then(|| try_acquire_admission_from(&candidate, &resources, &gpu, &memory))
            .flatten();
    assert!(
        speculative_lease.is_none(),
        "optional work must not seize the only device satisfying an ordinary request"
    );

    let ordinary_lease = try_acquire_admission_from(&ordinary, &resources, &gpu, &memory)
        .expect("the ordinary request must acquire its qualifying device");
    assert_eq!(
        ordinary_lease
            .gpu
            .as_ref()
            .expect("ordinary GPU request has a grant")
            .devices,
        vec![0],
        "the 32 GiB ordinary request must receive the 40 GiB device"
    );
}

// Toy artifacts.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Counter {
    n: u32,
}
impl Artifact for Counter {
    const KIND: &'static str = "test.counter";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.n.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct EmptyArgs;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Wait until `counter` reaches `at_least`. Tests use it to order events
/// across concurrent stages explicitly; a sleep only orders them on a quiet
/// host. Bounded by the caller's hang guard.
async fn until_count(counter: &AtomicU32, at_least: u32) {
    while counter.load(Ordering::SeqCst) < at_least {
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

static MAKE_RUN_COUNT: AtomicU32 = AtomicU32::new(0);

// --- next_ready: cache/priority/critical-path ready-node selection -------

/// Build a `ScheduleHint` carrying only a non-neutral critical-path length.
fn cp_hint(critical_path_len: u32) -> crate::framework::dag_opt::ScheduleHint {
    crate::framework::dag_opt::ScheduleHint {
        critical_path_len,
        ..Default::default()
    }
}

#[test]
fn next_ready_prefers_longer_critical_path() {
    // The higher-priority node (2) has the LARGER id, so the old
    // smallest-id rule would have wrongly returned 1.
    let ready: BTreeSet<NodeId> = [1, 2].into_iter().collect();
    let hints: HashMap<NodeId, _> = [(1, cp_hint(1)), (2, cp_hint(3))].into_iter().collect();
    assert_eq!(next_ready(&ready, &hints), Some(2));
}

#[test]
fn next_ready_tie_breaks_ascending_id() {
    // Equal critical paths → smallest NodeId, matching the historical
    // `ready.iter().next()` behaviour (byte-equal output).
    let ready: BTreeSet<NodeId> = [1, 4].into_iter().collect();
    let hints: HashMap<NodeId, _> = [(1, cp_hint(1)), (4, cp_hint(1))].into_iter().collect();
    assert_eq!(next_ready(&ready, &hints), Some(1));
}

#[test]
fn next_ready_empty_hints_is_smallest_id() {
    // No optimizer configured (empty map) → smallest id, identical to today.
    let ready: BTreeSet<NodeId> = [5, 6].into_iter().collect();
    let hints: HashMap<NodeId, crate::framework::dag_opt::ScheduleHint> = HashMap::new();
    assert_eq!(next_ready(&ready, &hints), Some(5));
}

#[test]
fn next_ready_injected_node_defaults_to_zero() {
    // A runtime-injected node (id 100, absent from hints) defaults to
    // cp=0, so the critical-path original (id 2, cp=3) is picked first.
    let ready: BTreeSet<NodeId> = [2, 100].into_iter().collect();
    let hints: HashMap<NodeId, _> = [(2, cp_hint(3))].into_iter().collect();
    assert_eq!(next_ready(&ready, &hints), Some(2));
}

#[test]
fn next_ready_empty_set_is_none() {
    // Preserves the `else break` termination in the spawn loop.
    let ready: BTreeSet<NodeId> = BTreeSet::new();
    let hints: HashMap<NodeId, crate::framework::dag_opt::ScheduleHint> = HashMap::new();
    assert_eq!(next_ready(&ready, &hints), None);
}

#[test]
fn dag_opt_advanced_gate_pipeline_abandoned_predicted_key_requeues_deferred_waiter() {
    let key = InvocationKey::from_digest(ContentHash::of_bytes(b"abandoned-pipeline-key"));
    let mut inflight_keys = HashSet::from([key]);
    let mut node_key_of = HashMap::from([(11, key)]);
    let mut deferred = HashMap::from([(key, vec![21, 22])]);
    let mut cache_probes = HashMap::from([(key, None)]);
    let mut prepared_cache_hits = HashMap::new();
    let mut ready = BTreeSet::new();
    let pruned = HashSet::from([22]);

    abandon_inflight_key(
        11,
        key,
        &mut inflight_keys,
        &mut node_key_of,
        &mut deferred,
        &mut cache_probes,
        &mut prepared_cache_hits,
        &mut ready,
        &pruned,
    );

    assert!(!inflight_keys.contains(&key));
    assert!(!node_key_of.contains_key(&11));
    assert!(!deferred.contains_key(&key));
    assert!(!cache_probes.contains_key(&key));
    assert_eq!(ready, BTreeSet::from([21]));
}

struct OptionalLocalInsertHookReset;

impl Drop for OptionalLocalInsertHookReset {
    fn drop(&mut self) {
        crate::framework::cache::set_optional_local_insert_hook(None);
    }
}

#[test]
fn dag_opt_advanced_gate_pipeline_cancel_after_cache_rename_rolls_back_before_lifecycle() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let temp = tempfile::tempdir().unwrap();
    let job_dir = temp.path().join("job");
    let remote_root = temp.path().join("remote");
    let cache = Arc::new(
        CacheHandle::job_local(job_dir.join("_cache"))
            .with_remote(BlockingObjectStore::filesystem(remote_root.clone()))
            .with_custody(crate::custody::gate::testing::open_run(
                crate::custody::gate::testing::RuleJudge::new(),
                temp.path(),
                "job",
            )),
    );
    let mut ctx = ExecCtx::new(job_dir.clone());
    ctx.cache = cache.clone();
    let training_io_resolver = TrainingIoResolver::from_ctx(&ctx).unwrap();
    let mut events = ctx.status.subscribe();
    let env = NodeEnv {
        checkpoint_root: None,
        invocation: String::new(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody: crate::framework::stage::LaunchCustody::given(
            blut_types::trust::DataClass::Internal,
        ),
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
        recipe_name: "pipeline-publication-test".into(),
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
    };

    let parent_key = InvocationKey::from_digest(ContentHash::of_bytes(b"pipeline-parent-key"));
    let child_key = InvocationKey::from_digest(ContentHash::of_bytes(b"pipeline-child-key"));
    let parent_output = ErasedArtifact::from_typed(&Counter { n: 0 }).unwrap();
    let parent_stage_dir = job_dir.join("stages/0-parent");
    cache
        .insert(parent_key, &MakeOne, &parent_output, &parent_stage_dir)
        .unwrap();
    let parent_cache_path = cache.entry_path_for_write(parent_key);
    let child_cache_path = cache.entry_path_for_write(child_key);
    std::fs::create_dir_all(&parent_stage_dir).unwrap();
    std::fs::write(parent_stage_dir.join("kept"), b"parent").unwrap();

    let scratch_root = job_dir.join(".pipeline/private-child");
    let scratch_stage_dir = scratch_root.join("stages/1-make_one");
    std::fs::create_dir_all(&scratch_stage_dir).unwrap();
    std::fs::write(scratch_stage_dir.join("private"), b"child").unwrap();
    let prepared = SpeculativePrepared {
        _scratch: SpeculationScratch(scratch_root.clone()),
        scratch_stage_dir,
        node_id: 1,
        node_idx: 1,
        stage: Arc::new(MakeOne),
        stage_name: MakeOne::NAME.into(),
        input_hash: ContentHash::of_bytes(b"pipeline-child-input"),
        input_content_ids: Vec::new(),
        canon_args: b"{}".to_vec(),
        key: child_key,
        output: ErasedArtifact::from_typed(&Counter { n: 1 }).unwrap(),
        elapsed: std::time::Duration::from_millis(1),
        training_io_profile: None,
        buffered_steps: vec![StageEvent::StageStep {
            node_idx: 1,
            stage_name: MakeOne::NAME.into(),
            update: serde_json::json!({"private": true}),
        }],
    };

    let cancel = env.cancel.clone();
    let expected_child_path = child_cache_path.clone();
    crate::framework::cache::set_optional_local_insert_hook(Some(Arc::new(move |path| {
        assert_eq!(path, expected_child_path);
        cancel.cancel();
    })));
    let _hook_reset = OptionalLocalInsertHookReset;
    let error = match publish_speculative(prepared, &env, None, Instant::now(), true) {
        Ok(_) => panic!("cache-boundary cancellation must reject private publication"),
        Err(error) => error,
    };

    assert!(matches!(error, NodeFailure::Plan(PlanError::Cancelled)));
    assert!(!child_cache_path.exists());
    assert!(
        child_cache_path.parent().unwrap().is_dir(),
        "typed cache namespace is shared with retained invocation objects"
    );
    assert!(parent_cache_path.is_file());
    assert_eq!(
        std::fs::read(parent_stage_dir.join("kept")).unwrap(),
        b"parent"
    );
    assert!(!job_dir.join("stages/1-make_one").exists());
    assert!(!scratch_root.exists());
    assert!(
        remote_root
            .join(ObjectKey::CacheInvocation(parent_key).relative_path())
            .is_file()
    );
    assert!(
        !remote_root
            .join(ObjectKey::CacheInvocation(child_key).relative_path())
            .exists()
    );
    assert!(events.try_recv().is_err());
}

#[test]
fn ordinary_speculation_cache_insert_is_the_cancellation_linearization_point() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let temp = tempfile::tempdir().unwrap();
    let job_dir = temp.path().join("job");
    let remote_root = temp.path().join("remote");
    let cache = Arc::new(
        CacheHandle::job_local(job_dir.join("_cache"))
            .with_remote(BlockingObjectStore::filesystem(remote_root.clone()))
            .with_custody(crate::custody::gate::testing::open_run(
                crate::custody::gate::testing::RuleJudge::new(),
                temp.path(),
                "job",
            )),
    );
    let mut ctx = ExecCtx::new(job_dir.clone());
    ctx.cache = cache.clone();
    let training_io_resolver = TrainingIoResolver::from_ctx(&ctx).unwrap();
    let mut events = ctx.status.subscribe();
    let env = NodeEnv {
        checkpoint_root: None,
        invocation: String::new(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody: crate::framework::stage::LaunchCustody::given(
            blut_types::trust::DataClass::Internal,
        ),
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
        recipe_name: "ordinary-publication-test".into(),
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
    };

    let child_key =
        InvocationKey::from_digest(ContentHash::of_bytes(b"ordinary-speculative-child-key"));
    let child_cache_path = cache.entry_path_for_write(child_key);
    let scratch_root = job_dir.join(".speculative/private-child");
    let scratch_stage_dir = scratch_root.join("stages/1-make_one");
    std::fs::create_dir_all(&scratch_stage_dir).unwrap();
    std::fs::write(scratch_stage_dir.join("private"), b"child").unwrap();
    let prepared = SpeculativePrepared {
        _scratch: SpeculationScratch(scratch_root.clone()),
        scratch_stage_dir,
        node_id: 1,
        node_idx: 1,
        stage: Arc::new(MakeOne),
        stage_name: MakeOne::NAME.into(),
        input_hash: ContentHash::of_bytes(b"ordinary-speculative-child-input"),
        input_content_ids: Vec::new(),
        canon_args: b"{}".to_vec(),
        key: child_key,
        output: ErasedArtifact::from_typed(&Counter { n: 1 }).unwrap(),
        elapsed: std::time::Duration::from_millis(1),
        training_io_profile: None,
        buffered_steps: vec![StageEvent::StageStep {
            node_idx: 1,
            stage_name: MakeOne::NAME.into(),
            update: serde_json::json!({"private": true}),
        }],
    };

    let cancel = env.cancel.clone();
    let expected_child_path = child_cache_path.clone();
    crate::framework::cache::set_optional_local_insert_hook(Some(Arc::new(move |path| {
        assert_eq!(path, expected_child_path);
        cancel.cancel();
    })));
    let _hook_reset = OptionalLocalInsertHookReset;
    let outcome = match publish_speculative(prepared, &env, None, Instant::now(), false) {
        Ok(outcome) => outcome,
        Err(_) => panic!("ordinary publication already linearized at its local cache insert"),
    };

    assert_eq!(outcome.node_id, 1);
    assert!(child_cache_path.is_file());
    assert!(job_dir.join("stages/1-make_one/private").is_file());
    assert!(!scratch_root.exists());
    assert!(
        remote_root
            .join(ObjectKey::CacheInvocation(child_key).relative_path())
            .is_file(),
        "portable cache publication writes invocation record"
    );
    assert!(
        remote_root
            .join(ObjectKey::Artifact(outcome.content_id).relative_path())
            .is_file(),
        "portable cache publication writes content object"
    );
    assert!(matches!(
        events.try_recv(),
        Ok(StageEvent::StageBegin { node_idx: 1, .. })
    ));
    assert!(matches!(
        events.try_recv(),
        Ok(StageEvent::StageStep { node_idx: 1, .. })
    ));
    assert!(matches!(
        events.try_recv(),
        Ok(StageEvent::StageEnd { node_idx: 1, .. })
    ));
}

/// CACHE-2: a speculative node took the key it was planned with before
/// its node-start gate salted it with its reads, and published (and rolled
/// back) its output under that unsalted key, an entry the node's own run
/// never writes. It publishes under the key its private run ran with.
#[tokio::test(flavor = "current_thread")]
async fn a_speculative_node_publishes_under_the_key_its_reads_salted() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let temp = tempfile::tempdir().unwrap();
    let job_dir = temp.path().join("job");
    let run = crate::custody::gate::testing::open_run(
        crate::custody::gate::testing::RuleJudge::new(),
        temp.path(),
        "job",
    );
    let mut ctx = ExecCtx::new(job_dir.clone());
    ctx.cache = Arc::new(CacheHandle::job_local(job_dir.join("_cache")).with_custody(run.clone()));
    let training_io_resolver = TrainingIoResolver::from_ctx(&ctx).unwrap();
    let env = NodeEnv {
        checkpoint_root: None,
        invocation: String::new(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody: crate::framework::stage::LaunchCustody::recorded(run.clone()),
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
        recipe_name: "salted-speculation-test".into(),
        on_retry: None,
        deadline: ctx.deadline,
        diverged: Arc::new(std::sync::Mutex::new(HashMap::new())),
        #[cfg(feature = "p2p")]
        dispatch_policy: None,
        #[cfg(feature = "p2p")]
        execution_adapter: None,
        job_id: "job".into(),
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
    };
    let stage: Arc<dyn StageDyn> = Arc::new(MakeOne);
    let args = serde_json::json!({});
    let planned = InvocationKey::from_digest(ContentHash::of_bytes(b"planned-speculative-key"));
    let cancel = CancellationToken::new();
    let task = NodeTask {
        node_id: 1,
        node_idx: 1,
        stage: stage.clone(),
        args: args.clone(),
        canon_args: b"{}".to_vec(),
        input: ErasedArtifact::from_typed(&()).unwrap(),
        input_content_ids: Vec::new(),
        input_hash: ContentHash::of_bytes(b"salted-speculation-input"),
        key: planned,
        prepared_cache_hit: None,
        retry: crate::framework::retry::RetryPolicy::NONE,
        timeout: stage.timeout(),
        node_cancel: KillSlot::new(cancel.clone()),
        pipeline_emitter: None,
        control: crate::framework::plan::NodeControl::default(),
        partition: None,
        seed: None,
    };
    let (resources, gpu, memory) = speculative_admission_fixture();
    let lease = try_acquire_admission_from(
        &AdmissionRequest {
            resources: Vec::new(),
            gpu: None,
            memory_gib: 0,
            host_needs: blut_types::admission::ResourceNeeds::default(),
            host_label: None,
            host_step: None,
            preemptible: false,
            drain: false,
        },
        &resources,
        &gpu,
        &memory,
    )
    .expect("an empty envelope is admitted");
    let prepared = prepare_speculative(
        task,
        Arc::new(env),
        cancel,
        lease,
        job_dir.join(".speculative/private"),
    )
    .await
    .unwrap_or_else(|_| panic!("the private run succeeds"));
    let salt = run
        .gate_node("1", &args)
        .unwrap()
        .expect("an Open job's node is salted by its reads");
    assert_ne!(prepared.key, planned, "not the key it was planned with");
    assert_eq!(
        prepared.key,
        crate::framework::cache::salted_with_reads(planned, &salt),
        "the key its node-start gate salted"
    );
}

#[test]
fn speculative_external_reference_succeeds_without_portable_cache() {
    let _lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let temp = tempfile::tempdir().unwrap();
    let job_dir = temp.path().join("job");
    let external = tempfile::tempdir().unwrap();
    let external_path = external.path().join("corpus.bin");
    std::fs::write(&external_path, b"externally managed corpus").unwrap();
    let cache = Arc::new(CacheHandle::job_local(job_dir.join("_cache")));
    let mut ctx = ExecCtx::new(job_dir.clone());
    ctx.cache = cache.clone();
    let training_io_resolver = TrainingIoResolver::from_ctx(&ctx).unwrap();
    let mut events = ctx.status.subscribe();
    let env = NodeEnv {
        checkpoint_root: None,
        invocation: String::new(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody: crate::framework::stage::LaunchCustody::given(
            blut_types::trust::DataClass::Internal,
        ),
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
        recipe_name: "speculative-external-reference-test".into(),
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
    };

    let key = InvocationKey::from_digest(ContentHash::of_bytes(b"external-speculative-key"));
    let scratch_root = job_dir.join(".speculative/private-external");
    let scratch_stage_dir = scratch_root.join("stages/1-make_external_ref");
    std::fs::create_dir_all(&scratch_stage_dir).unwrap();
    let logical_hash = ContentHash::hash_file(&external_path).unwrap();
    let prepared = SpeculativePrepared {
        _scratch: SpeculationScratch(scratch_root.clone()),
        scratch_stage_dir,
        node_id: 1,
        node_idx: 1,
        stage: Arc::new(MakeExternalRef),
        stage_name: MakeExternalRef::NAME.into(),
        input_hash: ContentHash::of_bytes(b"external-speculative-input"),
        input_content_ids: Vec::new(),
        canon_args: b"{}".to_vec(),
        key,
        output: ErasedArtifact::from_typed(&ExternalRef {
            path: external_path.clone(),
            content_hash: logical_hash,
        })
        .unwrap(),
        elapsed: std::time::Duration::from_millis(1),
        training_io_profile: None,
        buffered_steps: Vec::new(),
    };

    let outcome = match publish_speculative(prepared, &env, None, Instant::now(), false) {
        Ok(outcome) => outcome,
        Err(_) => panic!("non-portable speculative output must degrade to an uncached result"),
    };

    assert_eq!(outcome.node_id, 1);
    assert_eq!(outcome.logical, logical_hash);
    assert!(!cache.entry_path_for_write(key).exists());
    let final_stage_dir = job_dir.join("stages/1-make_external_ref");
    assert!(final_stage_dir.is_dir());
    assert!(!final_stage_dir.join("cache-proof.json").exists());
    let metadata: serde_json::Value = serde_json::from_slice(
        &std::fs::read(final_stage_dir.join("output.metadata.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(metadata["extra"]["persisted"], false);
    assert!(external_path.is_file());
    assert!(!scratch_root.exists());
    assert!(matches!(
        events.try_recv(),
        Ok(StageEvent::StageBegin { node_idx: 1, .. })
    ));
    assert!(matches!(
        events.try_recv(),
        Ok(StageEvent::StageEnd { node_idx: 1, .. })
    ));
}

#[test]
fn dag_opt_advanced_gate_pipeline_corrupt_spill_cleanup_failure_is_fatal() {
    let temp = tempfile::tempdir().unwrap();
    let scratch_root = temp.path().join(".blut-test-pipeline-cleanup-failure");
    std::fs::create_dir_all(&scratch_root).unwrap();
    let spilled = SpilledPipelinePrepared {
        _scratch: SpeculationScratch(scratch_root.clone()),
        scratch_stage_dir: scratch_root.join("stage"),
        input_path: scratch_root.join("pipeline-input.bin"),
        payload_path: scratch_root.join("pipeline-prepared.bin"),
        node_id: 1,
        node_idx: 1,
        stage: Arc::new(MakeOne),
        stage_name: MakeOne::NAME.into(),
        input_hash: ContentHash::of_bytes(b"input"),
        input_content_ids: Vec::new(),
        canon_args: Vec::new(),
        key: InvocationKey::from_digest(ContentHash::of_bytes(b"key")),
        elapsed: std::time::Duration::ZERO,
        training_io_profile: None,
        max_spill_bytes: 4096,
    };

    let load_failure = match spilled.load_failure(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "corrupt spill",
    )) {
        Ok(_) => panic!("injected cleanup refusal must dominate spill corruption"),
        Err(failure) => failure,
    };
    assert!(matches!(
        allow_pipeline_load_fallback(load_failure),
        Err(NodeFailure::SpeculationCleanup { path, .. }) if path == scratch_root
    ));
}

#[test]
fn dag_opt_advanced_gate_pipeline_corrupt_spill_falls_back_without_partial_publication() {
    assert!(
        allow_pipeline_load_fallback(NodeFailure::Other("corrupt private spill".into())).is_ok(),
        "ordinary spill corruption is optional-work failure and may fall back before publication"
    );
}

// --- ADR 0102 pass #4: user-priority ready-queue scheduling ------------

/// A hint carrying a user priority (and optionally a critical-path length).
fn prio_hint(
    user_priority: i32,
    critical_path_len: u32,
) -> crate::framework::dag_opt::ScheduleHint {
    crate::framework::dag_opt::ScheduleHint {
        critical_path_len,
        user_priority,
        ..Default::default()
    }
}

#[test]
fn dag_opt_priority_reorders_ready_queue() {
    // Node 3 has the LONGEST critical path (100) but node 1 carries an explicit
    // user priority — priority DOMINATES critical-path length, so 1 wins.
    let ready: BTreeSet<NodeId> = [1, 2, 3].into_iter().collect();
    let hints: HashMap<NodeId, _> = [
        (1, prio_hint(50, 1)),
        (2, prio_hint(0, 10)),
        (3, prio_hint(0, 100)),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        next_ready(&ready, &hints),
        Some(1),
        "user priority must outrank critical-path length"
    );
}

#[test]
fn dag_opt_priority_zero_is_byte_identical_to_critical_path() {
    // With all user_priority = 0 (the `priority_aware`-off default), selection
    // falls back to exactly the historical `(critical_path_len, Reverse(id))`.
    let ready: BTreeSet<NodeId> = [1, 2].into_iter().collect();
    let with_prio: HashMap<NodeId, _> = [(1, prio_hint(0, 1)), (2, prio_hint(0, 3))]
        .into_iter()
        .collect();
    let cp_only: HashMap<NodeId, _> = [(1, cp_hint(1)), (2, cp_hint(3))].into_iter().collect();
    assert_eq!(next_ready(&ready, &with_prio), next_ready(&ready, &cp_only));
    assert_eq!(next_ready(&ready, &with_prio), Some(2));
}

#[test]
fn dag_opt_priority_only_selects_ready_never_bypasses_admission() {
    // A very-high-priority node that is NOT in `ready` (e.g. deps unmet, or the
    // broker has not admitted it) is NEVER selected — priority reorders the
    // ready queue only; it can neither conjure a non-ready node nor bypass the
    // admission the spawn loop applies AFTER selection.
    let ready: BTreeSet<NodeId> = [2].into_iter().collect();
    let hints: HashMap<NodeId, _> = [(5, prio_hint(1000, 1))].into_iter().collect();
    assert_eq!(next_ready(&ready, &hints), Some(2));
}

#[tokio::test]
async fn cache_warm_probe_skips_control_pruned_ready_nodes() {
    // A completing second parent may re-add a descendant after another parent
    // was intentionally killed. The spawn loop discards that pruned node; the
    // cache probe must not demand the killed parent's absent logical hash first.
    let plan = Plan::<(), LamuTrainerBackend>::new("pruned_probe", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();
    let view = plan.exec_view();
    let ready: BTreeSet<NodeId> = [0].into_iter().collect();
    let pruned: HashSet<NodeId> = [0].into_iter().collect();
    let appended = Vec::new();
    let logical_outputs = HashMap::new();
    let temp = tempfile::tempdir().unwrap();
    let cache = Arc::new(CacheHandle::job_local(temp.path().join("cache")));
    let mut hints = HashMap::new();
    let mut probes = HashMap::new();
    let mut prepared_hits = HashMap::new();
    let node_idx_of = HashMap::from([(0, 0)]);
    let cancel = CancellationToken::new();
    let started = Instant::now();

    refresh_cache_warm_hints(
        &ready,
        &pruned,
        &view,
        &appended,
        view.nodes.len(),
        view.edges,
        &logical_outputs,
        &node_idx_of,
        temp.path(),
        cache,
        false,
        &cancel,
        None,
        started,
        &mut hints,
        &mut probes,
        &mut prepared_hits,
    )
    .await
    .expect("a pruned ready node is intentionally unprobeable");
    assert!(hints.is_empty());
    assert!(probes.is_empty());
    assert!(prepared_hits.is_empty());
}

struct MakeOne;
#[async_trait]
impl Stage for MakeOne {
    const NAME: &'static str = "make_one";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        MAKE_RUN_COUNT.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: 1 })
    }
}

static INC_RUN_COUNT: AtomicU32 = AtomicU32::new(0);

struct Increment;
#[async_trait]
impl Stage for Increment {
    const NAME: &'static str = "increment";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        INC_RUN_COUNT.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: input.n + 1 })
    }
}

impl Compatible<LamuTrainerBackend> for MakeOne {}
impl Compatible<LamuTrainerBackend> for Increment {}

struct AlwaysFail;
#[async_trait]
impl Stage for AlwaysFail {
    const NAME: &'static str = "always_fail";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        Err(StageError::BadInput("forced failure".into()))
    }
}
impl Compatible<LamuTrainerBackend> for AlwaysFail {}

// An ADVISORY gate that always fails — models a dry-run/verdict gate after
// training (ADR 0156). Its failure must NOT fail the plan.
struct AdvisoryGate;
#[async_trait]
impl Stage for AdvisoryGate {
    const NAME: &'static str = "advisory_gate";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const ADVISORY: bool = true;
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        Err(StageError::BadInput(
            "advisory verdict: would-not-promote".into(),
        ))
    }
}
impl Compatible<LamuTrainerBackend> for AdvisoryGate {}

/// A context in a new directory, with no custody record: Restricted for
/// every dispatch, which these tests do not make.
fn fresh_ctx() -> (tempfile::TempDir, ExecCtx) {
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf());
    (td, ctx)
}

/// A context in a new directory whose launch was judged and recorded Open:
/// what a dispatch to a peer or the cloud needs (docs/EXPORT_BOUNDARY.md
/// §4.2).
#[cfg(feature = "p2p")]
fn open_ctx() -> (tempfile::TempDir, ExecCtx) {
    let (td, ctx) = fresh_ctx();
    let run = crate::custody::gate::testing::open_run(
        crate::custody::gate::testing::RuleJudge::new(),
        td.path(),
        "job",
    );
    (td, ctx.with_run_custody(run))
}

#[tokio::test]
async fn linear_plan_executes_in_order() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let result = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(result.n_stages, 3);
    assert_eq!(result.n_cache_misses, 3);
    assert_eq!(result.n_cache_hits, 0);
    let out = result.final_output.unwrap();
    let counter: Counter = out.into_typed().unwrap();
    assert_eq!(counter.n, 3);
}

#[tokio::test]
async fn advisory_gate_failure_is_non_fatal_and_preserves_output() {
    // ADR 0156: train (MakeOne) → an advisory gate that FAILS. The plan must
    // NOT fail; the warning is recorded and the train output is surfaced.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(AdvisoryGate, EmptyArgs)
        .finish()
        .into_compiled();
    let result = SequentialExecutor::execute(plan, ctx)
        .await
        .expect("an advisory gate's failure must NOT fail the plan");
    assert_eq!(result.warnings.len(), 1, "the advisory failure is recorded");
    assert_eq!(result.warnings[0].stage, "advisory_gate");
    // ADR 0072 A5: the coordinator/sequential paths don't downcast the
    // failure to a `StageFailure` before building the warning today, so
    // there's no origin to thread through yet — this pins that current
    // behaviour rather than silently starting to assume a value.
    assert_eq!(result.warnings[0].origin, None);
    // The upstream train output is surfaced even though the terminal gate tripped.
    let counter: Counter = result
        .final_output
        .expect("train output preserved past the advisory gate")
        .into_typed()
        .unwrap();
    assert_eq!(counter.n, 1);
}

/// ADR 0072 A5: `StageWarning::origin` can carry fault-attribution data
/// when it's available. `StageWarning` isn't `Serialize` and its
/// `warnings` Vec is only ever inspected in-memory (printed by `cli.rs`,
/// asserted on directly in tests) — no serde round-trip exists to pin,
/// so this is a plain construction + field-access regression test.
#[test]
fn stage_warning_carries_optional_fault_origin() {
    let w = StageWarning {
        idx: 0,
        stage: "advisory_gate".to_string(),
        reason: "upstream service timed out".to_string(),
        origin: Some(crate::framework::error_domain::FaultOrigin::Engine),
    };
    assert_eq!(
        w.origin,
        Some(crate::framework::error_domain::FaultOrigin::Engine)
    );
    // Clone must preserve it too (StageWarning derives Clone).
    let cloned = w.clone();
    assert_eq!(cloned.origin, w.origin);
}

#[tokio::test]
async fn cache_hit_skips_run_on_repeat_execution() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();

    let plan = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let r1 = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(r1.n_cache_misses, 2);
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1);

    let td_keepalive_for_second_run = tempfile::tempdir().unwrap();
    let job_dir2 = td_keepalive_for_second_run.path().to_path_buf();
    let ctx2 = ExecCtx::new(job_dir2);
    let ctx2 = ExecCtx { cache, ..ctx2 };
    let plan2 = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let r2 = SequentialExecutor::execute(plan2, ctx2).await.unwrap();
    assert_eq!(
        r2.n_cache_hits, 2,
        "second run should hit cache for both stages"
    );
    assert_eq!(r2.n_cache_misses, 0);
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn partitioned_plans_do_not_share_cache_entries() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();
    let key = |value| {
        PartitionKey::new(vec![PartitionValue::new("site", value)]).expect("valid partition key")
    };
    let plan = |value| {
        Plan::<(), LamuTrainerBackend>::new("partitioned", serde_json::json!({}))
            .start(MakeOne, EmptyArgs)
            .finish()
            .into_compiled()
            .with_partition(key(value))
    };

    let first = SequentialExecutor::execute(plan("tuh"), ctx).await.unwrap();
    assert_eq!(first.n_cache_misses, 1);

    let second_job = tempfile::tempdir().unwrap();
    let second_ctx = ExecCtx {
        cache: cache.clone(),
        ..ExecCtx::new(second_job.path().to_path_buf())
    };
    let second = SequentialExecutor::execute(plan("chb"), second_ctx)
        .await
        .unwrap();
    assert_eq!(second.n_cache_misses, 1, "a different partition is cold");

    let repeat_job = tempfile::tempdir().unwrap();
    let repeat_ctx = ExecCtx {
        cache,
        ..ExecCtx::new(repeat_job.path().to_path_buf())
    };
    let repeat = SequentialExecutor::execute(plan("tuh"), repeat_ctx)
        .await
        .unwrap();
    assert_eq!(repeat.n_cache_hits, 1, "the same partition is warm");
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 2);
}

/// INC D (S4): `with_bypass_cache(true)` forces a recompute — a stage with a
/// WARM cache entry still EXECUTES (run counts climb, all misses), and the
/// fresh result is STILL cached, so a subsequent NON-bypass run hits again.
#[tokio::test]
async fn bypass_cache_forces_rerun_but_still_caches() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);

    // Run 1 (cold): both stages execute + populate the cache.
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();
    let plan = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let r1 = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(r1.n_cache_misses, 2);
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 1);
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1);

    // Run 2 (BYPASS, shared cache): warm entries exist, but bypass forces
    // every stage to run again — all misses, run counts climb to 2.
    let td2 = tempfile::tempdir().unwrap();
    let ctx2 = ExecCtx::new(td2.path().to_path_buf());
    let ctx2 = ExecCtx {
        cache: cache.clone(),
        ..ctx2
    }
    .with_bypass_cache(true);
    let plan2 = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let r2 = SequentialExecutor::execute(plan2, ctx2).await.unwrap();
    assert_eq!(r2.n_cache_hits, 0, "bypass: warm entries are NOT read");
    assert_eq!(r2.n_cache_misses, 2, "bypass: every stage executes");
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 2, "MakeOne re-ran");
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 2, "Increment re-ran");

    // Run 3 (NO bypass, shared cache): the fresh result Run 2 wrote is still
    // cached → both stages hit, run counts stay at 2.
    let td3 = tempfile::tempdir().unwrap();
    let ctx3 = ExecCtx::new(td3.path().to_path_buf());
    let ctx3 = ExecCtx { cache, ..ctx3 };
    let plan3 = Plan::<(), LamuTrainerBackend>::new("test", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let r3 = SequentialExecutor::execute(plan3, ctx3).await.unwrap();
    assert_eq!(
        r3.n_cache_hits, 2,
        "bypass still wrote fresh entries → later run hits"
    );
    assert_eq!(r3.n_cache_misses, 0);
    assert_eq!(
        MAKE_RUN_COUNT.load(Ordering::SeqCst),
        2,
        "Run 3 did not execute"
    );
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 2);
}

/// INC G (C3): a declarative `.toml` recipe COMPILES (via
/// `DeclarativeRecipe::compile`) AND EXECUTES to completion through the
/// same executor `launch_compiled_plan` drives. This is the load-bearing
/// half of the CLI `recipe declare --run` launch path — the CLI half only
/// adds job-dir/admission/lock plumbing on top of this compile→execute
/// chain. A small `make_one → increment` chain runs end-to-end and produces
/// its `Counter` output, proving the `.toml` → CompiledPlan → execute bridge.
#[tokio::test]
async fn declarative_toml_compiles_and_executes_to_completion() {
    use crate::framework::cookbook::{Catalog, Cookbook};
    use crate::framework::stage::ErasedStageCtor;
    use crate::recipes::declarative::DeclarativeRecipe;
    use crate::recipes::recipe::RecipeDef;

    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);

    // A cookbook exposing the two toy stages as erased ctors — exactly what
    // `Catalog::find_erased_stage` resolves a `.toml` stage NAME against.
    static ERASED: &[(&str, ErasedStageCtor)] = &[
        ("make_one", || std::sync::Arc::new(MakeOne)),
        ("increment", || std::sync::Arc::new(Increment)),
    ];
    static NO_RECIPES: &[&RecipeDef] = &[];
    struct ToyCookbook;
    impl Cookbook for ToyCookbook {
        fn name(&self) -> &'static str {
            "toy"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            NO_RECIPES
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            ERASED
        }
    }
    let mut reg = Catalog::new();
    reg.register(Box::new(ToyCookbook));

    // The declarative recipe: () → make_one → increment.
    let toml = r#"
        name = "toy_chain"
        backend = "lamu"
        [[stages]]
        stage = "make_one"
        [[stages]]
        stage = "increment"
    "#;
    let recipe = DeclarativeRecipe::parse(toml, "toy_chain.toml").unwrap();
    // Compile through the SAME path the CLI launch uses.
    let plan = recipe
        .compile(&reg)
        .expect("declarative recipe compiles + kind-checks");
    assert_eq!(plan.n_nodes(), 2);
    assert_eq!(plan.name(), "toy_chain");

    // Execute to completion (the half `launch_compiled_plan` runs internally).
    let (_td, ctx) = fresh_ctx();
    let result = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(result.n_stages, 2);
    assert_eq!(result.n_cache_misses, 2, "both stages executed");
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 1, "make_one ran");
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1, "increment ran");
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(out.n, 2, "make_one(1) → increment(+1) = 2");
}

#[tokio::test]
async fn stage_failure_propagates_as_plan_error() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("failing", serde_json::json!({}))
        .start(AlwaysFail, EmptyArgs)
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await;
    match r {
        Err(PlanError::StageFailed { idx, stage, source }) => {
            assert_eq!(idx, 0);
            assert_eq!(stage, "always_fail");
            assert!(matches!(source, StageError::BadInput(_)));
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[tokio::test]
async fn cancel_before_first_stage_returns_cancelled() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    ctx.cancel.cancel();
    let plan = Plan::<(), LamuTrainerBackend>::new("c", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await;
    assert!(matches!(r, Err(PlanError::Cancelled)));
}

#[tokio::test]
async fn status_jsonl_persists_to_disk() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("p", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let _ = SequentialExecutor::execute(plan, ctx).await.unwrap();
    let path = td.path().join("status.jsonl");
    assert!(path.exists());
    let body = std::fs::read_to_string(&path).unwrap();
    let n_begin = body.matches("\"kind\":\"stage_begin\"").count();
    let n_end = body.matches("\"kind\":\"stage_end\"").count();
    assert_eq!(n_begin, 2);
    assert_eq!(n_end, 2);
}

#[tokio::test]
async fn args_json_persisted_at_job_root() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (td, ctx) = fresh_ctx();
    let recipe_args = serde_json::json!({"output_name": "test", "since": "30d"});
    let plan = Plan::<(), LamuTrainerBackend>::new("p", recipe_args.clone())
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();
    let _ = SequentialExecutor::execute(plan, ctx).await.unwrap();
    let body = std::fs::read_to_string(td.path().join("args.json")).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed, recipe_args);
}

#[tokio::test]
async fn sidecar_metadata_written_per_stage() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("p", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();
    let _ = SequentialExecutor::execute(plan, ctx).await.unwrap();
    let sidecar = td.path().join("stages/0-make_one/output.metadata.json");
    assert!(
        sidecar.exists(),
        "expected sidecar at {}",
        sidecar.display()
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&sidecar).unwrap()).unwrap();
    assert_eq!(parsed["kind"], "test.counter");
    assert_eq!(parsed["produced_by_stage"], "make_one");
}
