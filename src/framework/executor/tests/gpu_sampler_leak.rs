// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: GPU sampler leaked on panic (audit finding 4).

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ── GPU sampler leaked on panic (audit finding 4) ───────────────────
//
// `GpuSamplerHandle` (gpu_sampler.rs) has no `Drop` impl — a bare drop
// only DETACHES its background nvidia-smi poller (it keeps sampling
// until process exit) — so `run_node` must always reach `h.stop().await`
// to tear it down cleanly. Pre-fix, that call sat strictly after the
// stage's run future was awaited, so a panic inside the stage unwound
// straight past it, leaking the sampler task. The fix wraps the
// run-with-timeout future in `catch_unwind`, runs the same `.stop()`
// teardown on a caught panic, then `resume_unwind`s.
//
// `GpuSamplerHandle`'s inner `JoinHandle` is private to gpu_sampler.rs,
// so the leak itself isn't observable from here; this test instead
// pins the two properties that ARE observable at this layer: a
// panicking GPU-resource stage still reports as a plan-level panic
// (not swallowed, not silently downgraded to a normal `StageFailed`),
// and the catch_unwind wrapping doesn't hang the plan.
pub(super) struct PanickingGpuStage;
#[async_trait]
impl Stage for PanickingGpuStage {
    const NAME: &'static str = "panicking_gpu_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        panic!("simulated stage panic — GpuSamplerHandle must still be stopped");
    }
}
impl Compatible<LamuTrainerBackend> for PanickingGpuStage {}

#[tokio::test]
async fn panicking_gpu_stage_is_reported_and_does_not_hang() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("gpu_panic", serde_json::json!({}))
        .start(PanickingGpuStage, EmptyArgs)
        .finish()
        .into_compiled();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, ParallelExecutor::execute(plan, ctx))
        .await
        .expect("a panicking GPU-resource stage must not hang the plan");
    match result {
        Err(PlanError::Other(msg)) => {
            assert!(
                msg.contains("panicked"),
                "expected a 'node task panicked' PlanError::Other, got: {msg}"
            );
        }
        other => panic!("expected PlanError::Other(\"node task panicked...\"), got {other:?}"),
    }
}

#[tokio::test]
async fn checked_status_writer_failure_prevents_success() {
    let handle = tokio::spawn(async {
        Err(std::io::Error::new(
            std::io::ErrorKind::WriteZero,
            "injected lifecycle persistence failure",
        ))
    });
    let error = await_status_writer(handle)
        .await
        .expect_err("authoritative status persistence failure must be fatal on success");
    assert!(
        error
            .to_string()
            .contains("injected lifecycle persistence failure")
    );
}

#[tokio::test]
async fn status_writer_failure_is_aggregated_with_stage_failure() {
    let _g = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (_td, mut ctx) = fresh_ctx();
    ctx.status_writer_failure = Some(std::io::ErrorKind::WriteZero);
    let plan = Plan::<(), LamuTrainerBackend>::new("double_failure", serde_json::json!({}))
        .start(AlwaysFail, EmptyArgs)
        .finish()
        .into_compiled();

    let error = SequentialExecutor::execute(plan, ctx)
        .await
        .expect_err("both the stage and lifecycle writer fail");
    let message = error.to_string();
    assert!(
        message.contains("forced failure"),
        "primary failure was lost: {message}"
    );
    assert!(
        message.contains("injected lifecycle persistence failure"),
        "status persistence failure was lost: {message}"
    );
}

#[tokio::test]
async fn args_setup_failure_precedes_and_never_detaches_the_status_writer() {
    let _g = TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (td, mut ctx) = fresh_ctx();
    std::fs::create_dir(td.path().join("args.json")).expect("plant args.json directory collision");
    let writer_started = Arc::new(AtomicBool::new(false));
    ctx.status_writer_failure = Some(std::io::ErrorKind::WriteZero);
    ctx.status_writer_started = Some(writer_started.clone());
    let plan = Plan::<(), LamuTrainerBackend>::new("setup_failure", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();

    let error = SequentialExecutor::execute(plan, ctx)
        .await
        .expect_err("args.json setup must fail before any lifecycle task exists");
    assert!(
        matches!(error, PlanError::Io(_)),
        "the setup error remains primary and typed: {error}"
    );
    assert!(
        !writer_started.load(Ordering::SeqCst),
        "the injected failing writer must never be spawned or detached"
    );
    assert!(
        !error
            .to_string()
            .contains("injected lifecycle persistence failure"),
        "an unstarted writer cannot contribute a synthetic secondary error"
    );
}

#[test]
fn exec_ctx_normalizes_relative_job_root_before_deriving_paths() {
    let ctx = ExecCtx::new(PathBuf::from("relative-job-root"));

    assert!(ctx.job_dir.is_absolute());
    assert!(ctx.cache.job_local.is_absolute());
    assert_eq!(ctx.cache.job_local, ctx.job_dir.join("_cache"));
}
