// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: `ParallelExecutor` equivalence, concurrency and fail-fast.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ════════════════════════════════════════════════════════════════
// ParallelExecutor — equivalence, concurrency, fail-fast.
// ════════════════════════════════════════════════════════════════

/// Sums a fork's two `Counter` outputs. Used to build a diamond
/// (fork → two branches → merge).
pub(super) struct SumTwo;
#[async_trait]
impl Stage for SumTwo {
    const NAME: &'static str = "sum_two";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = (Counter, Counter);
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: (Counter, Counter),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        Ok(Counter {
            n: input.0.n + input.1.n,
        })
    }
}
impl Compatible<LamuTrainerBackend> for SumTwo {}

/// Two concurrent `Cpu` stages that each rendezvous on a shared
/// barrier released only when BOTH have begun — proves genuine
/// overlap (would deadlock under sequential execution; guarded by a
/// test timeout). `peak` records the max concurrent live count.
///
/// `BarrierArgs.id` differs per instance so the two stages get
/// DISTINCT cache keys — otherwise the executor's single-flight
/// dedup (correctly) collapses two identical stage+args+input nodes
/// to one, and a barrier-of-2 would deadlock.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(super) struct BarrierArgs {
    pub(super) id: u32,
}
pub(super) struct Barrier {
    pub(super) gate: Arc<tokio::sync::Barrier>,
    pub(super) peak: Arc<std::sync::atomic::AtomicU32>,
    pub(super) live: Arc<std::sync::atomic::AtomicU32>,
}
#[async_trait]
impl Stage for Barrier {
    const NAME: &'static str = "barrier";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Counter;
    type Output = Counter;
    type Args = BarrierArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: Counter,
        _args: &BarrierArgs,
    ) -> Result<Counter, StageError> {
        let now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        self.gate.wait().await;
        self.live.fetch_sub(1, Ordering::SeqCst);
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for Barrier {}

#[tokio::test]
async fn parallel_linear_matches_sequential() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("pl", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(result.n_stages, 3);
    assert_eq!(result.n_cache_misses, 3);
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(counter.n, 3);
}

#[tokio::test]
async fn parallel_diamond_fork_merge() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    // MakeOne(1) → fork(Inc, Inc) → both produce 2 → merge SumTwo = 4.
    let plan = Plan::<(), LamuTrainerBackend>::new("diamond", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(Increment, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(counter.n, 4, "fork both branches (1→2, 1→2) then sum = 4");
}

#[tokio::test]
async fn parallel_cpu_stages_genuinely_overlap() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    // Give CPU enough permits for 2 concurrent, but only 1 GPU.
    let ctx = ExecCtx::new(td.path().to_path_buf()).with_resource_limit(Resource::Cpu, 4);
    let peak = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let live = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let gate = Arc::new(tokio::sync::Barrier::new(2));
    let b1 = Barrier {
        gate: gate.clone(),
        peak: peak.clone(),
        live: live.clone(),
    };
    let b2 = Barrier {
        gate: gate.clone(),
        peak: peak.clone(),
        live: live.clone(),
    };
    // MakeOne → fork(b1, b2). Distinct args (id 0/1) → distinct keys
    // → both spawn → both rendezvous on the barrier → must overlap.
    let plan = Plan::<(), LamuTrainerBackend>::new("overlap", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(b1, BarrierArgs { id: 0 }, b2, BarrierArgs { id: 1 })
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("parallel CPU stages must overlap (barrier would deadlock if serialized)")
        .unwrap();
    assert_eq!(
        peak.load(Ordering::SeqCst),
        2,
        "two CPU stages must run concurrently"
    );
    let _ = result;
}

/// Records peak concurrency; declares `MEMORY_GIB = 4` so the memory
/// admission can serialize two of these under a tight budget even though
/// CPU permits would allow overlap. No hard barrier (that would deadlock if
/// serialized) — a short sleep makes any overlap observable.
pub(super) struct MemHog {
    pub(super) peak: Arc<std::sync::atomic::AtomicU32>,
    pub(super) live: Arc<std::sync::atomic::AtomicU32>,
}
#[async_trait]
impl Stage for MemHog {
    const NAME: &'static str = "mem_hog";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const MEMORY_GIB: u32 = 4;
    type Input = Counter;
    type Output = Counter;
    type Args = BarrierArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: Counter,
        _args: &BarrierArgs,
    ) -> Result<Counter, StageError> {
        let now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        self.live.fetch_sub(1, Ordering::SeqCst);
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for MemHog {}

#[tokio::test]
async fn memory_budget_serializes_when_sum_exceeds_box_fit() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    // CPU permits allow 2 concurrent; the memory budget (4) fits only ONE
    // MEMORY_GIB=4 stage → the two must serialize despite being a fork.
    let peak = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let live = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_resource_limit(Resource::Cpu, 4)
        .with_memory_budget(4);
    let h1 = MemHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let h2 = MemHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let plan = Plan::<(), LamuTrainerBackend>::new("memgate", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(h1, BarrierArgs { id: 0 }, h2, BarrierArgs { id: 1 })
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "memory budget (4) must serialize two MEMORY_GIB=4 stages (sum 8 > budget)"
    );
    let _ = result;
}

/// A GPU stage that holds `gpu_permits = args.id + 1` permits (so id=1
/// requests 2 GPUs = a DDP job owning the whole 2-GPU pool, id=0 requests
/// 1). Records peak concurrency; a short sleep makes overlap observable.
pub(super) struct GpuHog {
    pub(super) peak: Arc<std::sync::atomic::AtomicU32>,
    pub(super) live: Arc<std::sync::atomic::AtomicU32>,
}
#[async_trait]
impl Stage for GpuHog {
    const NAME: &'static str = "gpu_hog";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    type Input = Counter;
    type Output = Counter;
    type Args = BarrierArgs;
    fn gpu_permits(&self, args: &BarrierArgs) -> u32 {
        // id>=2 → a 2-GPU DDP job; id 0/1 → a 1-GPU cell (distinct ids keep
        // distinct cache keys so the executor doesn't dedup the fork).
        if args.id >= 2 { 2 } else { 1 }
    }
    async fn run(
        &self,
        _ctx: &StageContext,
        input: Counter,
        _args: &BarrierArgs,
    ) -> Result<Counter, StageError> {
        let now = self.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        self.live.fetch_sub(1, Ordering::SeqCst);
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for GpuHog {}

#[tokio::test]
async fn ddp_stage_holds_whole_gpu_pool_blocking_single_gpu_cell() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    // A 2-GPU box. One branch is a DDP job (id=1 → 2 GPU permits = the whole
    // pool); the other is a single-GPU cell (id=0 → 1 permit). The DDP job
    // holding both permits MUST block the single-GPU cell — they serialize.
    let peak = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let live = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_resource_limit(Resource::Gpu, 2)
        .with_resource_limit(Resource::Cpu, 4);
    let ddp = GpuHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let cell = GpuHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let plan = Plan::<(), LamuTrainerBackend>::new("gpugate", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(ddp, BarrierArgs { id: 2 }, cell, BarrierArgs { id: 0 })
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(
        peak.load(Ordering::SeqCst),
        1,
        "a DDP job holding all GPU permits must block the single-GPU cell"
    );
    let _ = result;
}

#[tokio::test]
async fn two_single_gpu_cells_overlap_on_two_gpu_pool() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    // A 2-GPU box, two single-GPU cells (1 permit each) → they overlap.
    let peak = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let live = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_resource_limit(Resource::Gpu, 2)
        .with_resource_limit(Resource::Cpu, 4);
    let a = GpuHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let b = GpuHog {
        peak: peak.clone(),
        live: live.clone(),
    };
    let plan = Plan::<(), LamuTrainerBackend>::new("gpupair", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(a, BarrierArgs { id: 0 }, b, BarrierArgs { id: 1 })
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(
        peak.load(Ordering::SeqCst),
        2,
        "two 1-GPU cells must overlap on a 2-GPU pool"
    );
    let _ = result;
}

#[tokio::test]
async fn parallel_fail_fast_reports_first_error() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    // Two independent branches off MakeOne: one fails, one is a no-op
    // increment. Fail-fast must surface the failure.
    let plan = Plan::<(), LamuTrainerBackend>::new("ff", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(FailMid, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let r = ParallelExecutor::execute(plan, ctx).await;
    assert!(
        matches!(r, Err(PlanError::StageFailed { ref stage, .. }) if stage == "fail_mid"),
        "fail-fast must report the failing stage, got {r:?}"
    );
}

/// A stage that consumes a Counter and always fails (for a fork arm).
pub(super) struct FailMid;
#[async_trait]
impl Stage for FailMid {
    const NAME: &'static str = "fail_mid";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        Err(StageError::BadInput("fork-arm failure".into()))
    }
}
impl Compatible<LamuTrainerBackend> for FailMid {}

#[tokio::test]
async fn executor_equivalence_final_output_and_cache() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    // Run the SAME diamond under both executors with a shared cache:
    // the parallel run must hit the cache the sequential run populated
    // (proves identical cache keys), and produce the same output.
    let td = tempfile::tempdir().unwrap();
    let ctx_seq = ExecCtx::new(td.path().join("seq"));
    let cache = ctx_seq.cache.clone();
    let mk = || {
        Plan::<(), LamuTrainerBackend>::new("eq", serde_json::json!({}))
            .start(MakeOne, EmptyArgs)
            .fork(Increment, EmptyArgs, Increment, EmptyArgs)
            .merge(SumTwo, EmptyArgs)
            .finish()
            .into_compiled()
    };
    let seq = SequentialExecutor::execute(mk(), ctx_seq).await.unwrap();
    let seq_out: Counter = seq.final_output.unwrap().into_typed().unwrap();

    let ctx_par = ExecCtx::new(td.path().join("par"));
    let ctx_par = ExecCtx { cache, ..ctx_par };
    let par = ParallelExecutor::execute(mk(), ctx_par).await.unwrap();
    let par_out: Counter = par.final_output.unwrap().into_typed().unwrap();

    assert_eq!(
        seq_out.n, par_out.n,
        "both executors produce the same output"
    );
    assert_eq!(
        par.n_cache_hits, par.n_stages,
        "parallel run must hit the sequential run's cache for every stage (identical keys)"
    );
    assert_eq!(par.n_cache_misses, 0);
}
