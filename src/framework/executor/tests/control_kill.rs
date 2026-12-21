// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: dynamic runtime DAG mutation (KILL-on-NaN).

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::framework::retry::{Backoff, RetryOn, RetryPolicy};

// ════════════════════════════════════════════════════════════════
// #4 dynamic runtime DAG mutation — KILL-on-NaN.
// ════════════════════════════════════════════════════════════════

pub(super) static DIVERGER_RAN: AtomicU32 = AtomicU32::new(0);
pub(super) static NAN_OK_RAN: AtomicU32 = AtomicU32::new(0);

/// Emits a NON-FINITE step metric, then PARKS on its own cancel token
/// (which the control watcher fires on a KILL-on-NaN). Declares `Gpu` so a
/// freed-permit assertion after the kill is meaningful — the node holds the
/// single GPU permit the entire time it is parked.
pub(super) struct Diverger;
#[async_trait]
impl Stage for Diverger {
    const NAME: &'static str = "diverger";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        DIVERGER_RAN.fetch_add(1, Ordering::SeqCst);
        // A diverged step — KillOnNaN must fire on this.
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": "nan", "step": 1 }),
        });
        // Park until the coordinator kills THIS node (its stage cancel
        // fires). Guarded by the test's outer timeout if the kill never
        // arrives (which would itself be the failure).
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for Diverger {}

/// [`Diverger`], but it holds its non-finite step until the `Increment`
/// sibling has run. Without that ordering the test raced: on a loaded host the
/// kill and the fail-fast could land before the sibling was ever scheduled,
/// and fail-fast correctly never starts it.
pub(super) struct DivergeAfterIncrement;
#[async_trait]
impl Stage for DivergeAfterIncrement {
    const NAME: &'static str = "diverger";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        until_count(&INC_RUN_COUNT, 1).await;
        Diverger.run(ctx, input, args).await
    }
}
impl Compatible<LamuTrainerBackend> for DivergeAfterIncrement {}

/// Emits a non-finite step then returns Ok immediately. With NO control
/// policy the metric is inert data — the stage completes normally, proving
/// the watcher is truly off by default (byte-identical to pre-#4).
pub(super) struct NanThenOk;
#[async_trait]
impl Stage for NanThenOk {
    const NAME: &'static str = "nan_then_ok";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        NAN_OK_RAN.fetch_add(1, Ordering::SeqCst);
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": "nan" }),
        });
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for NanThenOk {}

#[tokio::test]
async fn divergence_kill_single_attempt_fails_and_frees_gpu() {
    // S1: `Diverger` has the DEFAULT retry (max_attempts=1), so its single
    // attempt diverges and EXHAUSTS retries immediately → a REAL surfaced
    // `Diverged` failure (the deliberate S1 change from the old silent
    // prune). Increment downstream never runs; the GPU permit is freed; the
    // diverged node leaves no promoted stage dir.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DIVERGER_RAN.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let ctx = ExecCtx::new(job_dir.clone())
        .with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));
    // Clone the GPU scheduler Arc so we can assert the device is returned
    // after the diverged node drops its grant (ADR 0087).
    let gpu = ctx.gpu.clone();

    // MakeOne(Cpu) → Diverger(Gpu, diverges) → Increment(Cpu, downstream).
    let plan = Plan::<(), LamuTrainerBackend>::new("kill", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Diverger, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("divergence kill must fire — a parked Diverger would otherwise hang");

    assert_eq!(
        DIVERGER_RAN.load(Ordering::SeqCst),
        1,
        "diverger ran once (max_attempts=1)"
    );
    assert!(
        matches!(
            result,
            Err(PlanError::StageFailed { ref stage, source: StageError::Diverged { .. }, .. })
                if stage == "diverger"
        ),
        "an exhausted divergence is a REAL failure (Diverged), not a silent prune: {result:?}"
    );
    assert_eq!(
        INC_RUN_COUNT.load(Ordering::SeqCst),
        0,
        "downstream Increment must never run (the diverged parent never produced its output)"
    );
    assert!(
        gpu.try_acquire(crate::broker::gpu::GpuRequest::default())
            .is_some(),
        "the diverged node's GPU device must be freed (re-grantable)"
    );
    // FW-2: a diverged node is NOT promoted → no `<idx>-diverger` stage dir
    // and no leftover tmp.
    let stages = job_dir.join("stages");
    if stages.is_dir() {
        for entry in std::fs::read_dir(&stages).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains("diverger"),
                "diverged node left a stage dir: {name}"
            );
        }
    }
}

#[tokio::test]
async fn divergence_kill_lets_concurrent_sibling_finish_before_failfast() {
    // S1: `Diverger` (default retry, max_attempts=1) diverges → exhausts →
    // fails the plan. The CONCURRENT Increment sibling must still run to
    // completion before the plan fails-fast (the kill targets only the
    // diverging node, never the sibling).
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DIVERGER_RAN.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    // MakeOne → fork(DivergeAfterIncrement[Gpu], Increment[Cpu]) → merge(SumTwo).
    let plan = Plan::<(), LamuTrainerBackend>::new("kill_fork", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(DivergeAfterIncrement, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("sibling must finish + divergence kill must fire");

    assert!(
        matches!(
            result,
            Err(PlanError::StageFailed { ref stage, .. }) if stage == "diverger"
        ),
        "the exhausted divergence surfaces a StageFailed: {result:?}"
    );
    assert_eq!(
        INC_RUN_COUNT.load(Ordering::SeqCst),
        1,
        "the sibling Increment branch must run to completion despite the divergence kill"
    );
}

pub(super) static PRUNED_RAN: AtomicU32 = AtomicU32::new(0);

/// A HEALTHY trial: emits a finite step metric, then parks on its cancel
/// token. Retries are enabled so a kill wrongly classified as a divergence
/// would show up as a second attempt.
pub(super) struct HealthyThenPark;
#[async_trait]
impl Stage for HealthyThenPark {
    const NAME: &'static str = "healthy_then_park";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 3,
        backoff: Backoff::None,
        retry_on: RetryOn::AllErrors,
    };
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        until_count(&INC_RUN_COUNT, 1).await;
        PRUNED_RAN.fetch_add(1, Ordering::SeqCst);
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "val_r": 0.25, "epoch": 1 }),
        });
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for HealthyThenPark {}

/// An early-stopping policy: prune `healthy_then_park` on its first step,
/// whatever the (finite) metric says. This is what ASHA / median / percentile
/// return for an underperforming trial.
pub(super) struct EarlyStopHealthy;
impl crate::framework::control::ControlPolicy for EarlyStopHealthy {
    fn on_step(
        &self,
        m: &crate::framework::control::StepMetrics,
    ) -> crate::framework::control::Control {
        if m.stage_name == HealthyThenPark::NAME {
            crate::framework::control::Control::KillBranch
        } else {
            crate::framework::control::Control::Continue
        }
    }
}

#[tokio::test]
async fn early_stop_kill_on_finite_metric_prunes_without_failing_the_plan() {
    // E2E regression: `blut hpo run --algo asha` (and median / percentile /
    // pbt) failed the WHOLE job on its first early stop, because every
    // `KillBranch` was treated as a divergence → retried → terminal
    // `Diverged`. A kill on a finite step is a prune: the trial runs once,
    // the sibling completes, and the plan does not surface `Diverged`.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    PRUNED_RAN.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(EarlyStopHealthy));

    let plan = Plan::<(), LamuTrainerBackend>::new("early_stop", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(HealthyThenPark, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("the early-stop kill must fire — a parked trial would otherwise hang");

    assert!(
        !matches!(result, Err(PlanError::StageFailed { .. })),
        "an early stop on a finite metric is a prune, not a stage failure: {result:?}"
    );
    assert_eq!(
        PRUNED_RAN.load(Ordering::SeqCst),
        1,
        "a pruned trial must not be retried as if it had diverged"
    );
    assert_eq!(
        INC_RUN_COUNT.load(Ordering::SeqCst),
        1,
        "the sibling branch still runs to completion"
    );
}

pub(super) static ISO_FAIL_RAN: AtomicU32 = AtomicU32::new(0);

/// A trial that crashes after its sibling has run (so the sibling is never
/// cancelled by an ordering race). Retries are on, to show an isolated
/// failure still honours them before it is recorded.
pub(super) struct CrashingTrial;
#[async_trait]
impl Stage for CrashingTrial {
    const NAME: &'static str = "crashing_trial";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::AllErrors,
    };
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        until_count(&INC_RUN_COUNT, 1).await;
        ISO_FAIL_RAN.fetch_add(1, Ordering::SeqCst);
        Err(StageError::Backend(anyhow::anyhow!("trial crashed")))
    }
}
impl Compatible<LamuTrainerBackend> for CrashingTrial {}

pub(super) fn crash_fork_plan() -> CompiledPlan {
    Plan::<(), LamuTrainerBackend>::new("isolated", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(CrashingTrial, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled()
}

#[tokio::test]
async fn an_isolated_stage_failure_prunes_only_its_branch() {
    // HPO trials are independent branches: one crashing trial must be
    // recorded as failed while its siblings run to completion. Without
    // isolation the same plan fails fast (the default, unchanged).
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for isolate in [true, false] {
        ISO_FAIL_RAN.store(0, Ordering::SeqCst);
        INC_RUN_COUNT.store(0, Ordering::SeqCst);
        let (td, base) = fresh_ctx();
        let ctx = if isolate {
            base.with_isolated_stage_failures()
        } else {
            base
        };
        let fut = ParallelExecutor::execute(crash_fork_plan(), ctx);
        let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
            .await
            .expect("plan must finish");
        assert_eq!(ISO_FAIL_RAN.load(Ordering::SeqCst), 2, "both attempts ran");
        assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1, "the sibling ran");
        if isolate {
            assert!(
                result.is_ok(),
                "an isolated failure must not fail the plan: {result:?}"
            );
            let status = std::fs::read_to_string(td.path().join("status.jsonl")).unwrap();
            assert!(
                status.contains("\"kind\":\"stage_failed\"") && status.contains("trial crashed"),
                "the failure is recorded with its error"
            );
        } else {
            assert!(
                matches!(result, Err(PlanError::StageFailed { ref stage, .. }) if stage == "crashing_trial"),
                "without isolation the plan fails fast: {result:?}"
            );
        }
    }
}

#[tokio::test]
async fn an_exhausted_divergence_is_isolated_like_any_failure() {
    // 2414f09 made a divergence retryable and an exhausted one a terminal
    // `Diverged`. Under isolation that terminal failure prunes the trial and
    // the sibling still finishes.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DIVERGER_RAN.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (td, base) = fresh_ctx();
    let ctx = base
        .with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN))
        .with_isolated_stage_failures();
    let plan = Plan::<(), LamuTrainerBackend>::new("isolated_div", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(DivergeAfterIncrement, EmptyArgs, Increment, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("divergence kill must fire");
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(DIVERGER_RAN.load(Ordering::SeqCst), 1);
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1);
    let status = std::fs::read_to_string(td.path().join("status.jsonl")).unwrap();
    assert!(
        status.contains("training diverged"),
        "recorded as a divergence"
    );
}

pub(super) static SLOT_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
pub(super) static SLOT_CRASH: AtomicBool = AtomicBool::new(true);
pub(super) static SLOT_RESUMED: AtomicBool = AtomicBool::new(false);

/// A checkpointing trial: with `SLOT_CRASH` set it writes a checkpoint and
/// a marker from an exited trainer, then crashes.
pub(super) struct SlotTrial;
#[async_trait]
impl Stage for SlotTrial {
    const NAME: &'static str = "slot_trial";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    fn checkpoint_slot(&self, _: &EmptyArgs) -> bool {
        true
    }
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        SLOT_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        let slot = ctx.checkpoint.as_ref().expect("opted-in stage gets a slot");
        if slot.resume {
            SLOT_RESUMED.store(true, Ordering::SeqCst);
        }
        if SLOT_CRASH.load(Ordering::SeqCst) {
            until_count(&INC_RUN_COUNT, 1).await;
            std::fs::write(slot.dir.join("step-0000000003.pt"), b"weights").unwrap();
            let mut child = std::process::Command::new("true").spawn().unwrap();
            let dead_pid = child.id();
            child.wait().unwrap();
            let marker = serde_json::json!({
                "status": "running",
                "run_id": slot.run_id,
                "pid": dead_pid,
                "host": crate::framework::stage_checkpoint::hostname(),
                "heartbeat_unix": std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_secs(),
                "step": 3,
                "epoch": 1,
                "attempt_id": slot.attempt_id,
                "resumed_from_step": null,
            });
            std::fs::write(slot.dir.join("state.json"), marker.to_string()).unwrap();
            return Err(StageError::BadInput("trial lost at step 3".into()));
        }
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for SlotTrial {}

#[tokio::test]
async fn an_isolated_failure_keeps_its_checkpoint_slot_for_the_rerun() {
    // Isolation must not change what a failure leaves behind: the failed
    // trial's slot is released (not left locked) and kept, so re-running the
    // search resumes that trial from its checkpoint instead of step 0.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    SLOT_ATTEMPTS.store(0, Ordering::SeqCst);
    SLOT_CRASH.store(true, Ordering::SeqCst);
    SLOT_RESUMED.store(false, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let ckpt_root = td.path().join("checkpoints");
    let plan = || {
        Plan::<(), LamuTrainerBackend>::new("isolated_slot", serde_json::json!({}))
            .start(MakeOne, EmptyArgs)
            .fork(SlotTrial, EmptyArgs, Increment, EmptyArgs)
            .merge(SumTwo, EmptyArgs)
            .finish()
            .into_compiled()
    };
    let first = ExecCtx::new(td.path().join("job-1"))
        .with_checkpoint_root(ckpt_root.clone())
        .with_isolated_stage_failures();
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        ParallelExecutor::execute(plan(), first),
    )
    .await
    .expect("first run finishes");
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 1, "the sibling ran");

    SLOT_CRASH.store(false, Ordering::SeqCst);
    let second = ExecCtx::new(td.path().join("job-2"))
        .with_checkpoint_root(ckpt_root)
        .with_isolated_stage_failures();
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        ParallelExecutor::execute(plan(), second),
    )
    .await
    .expect("second run finishes");
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(SLOT_ATTEMPTS.load(Ordering::SeqCst), 2);
    assert!(
        SLOT_RESUMED.load(Ordering::SeqCst),
        "the re-run resumed the failed trial from its kept slot"
    );
}

#[tokio::test]
async fn no_control_policy_is_byte_identical_nan_ignored() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    NAN_OK_RAN.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx(); // no control policy

    // With no watcher, a non-finite step metric is inert: the stage
    // completes and the plan produces its final output exactly as before.
    let plan = Plan::<(), LamuTrainerBackend>::new("noop", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(NanThenOk, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(NAN_OK_RAN.load(Ordering::SeqCst), 1);
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(counter.n, 1, "plan completes normally; NaN metric ignored");
    assert_eq!(result.n_cache_misses, 2);
}
