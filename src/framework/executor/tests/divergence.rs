// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: S1 divergence kill, retryable `Diverged` and the stale-step race.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::framework::retry::{Backoff, RetryOn, RetryPolicy};

// ════════════════════════════════════════════════════════════════
// S1 / ADR 0044 P7 — divergence kill → RETRYABLE Diverged + auto-resume,
// and the new `Stage::divergence_check` invocation.
// ════════════════════════════════════════════════════════════════

pub(super) static DIV_RESUME_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
pub(super) static DIV_RESUME_SAW_RESUME: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A trainer that DIVERGES once (emits a non-finite step, parks on its
/// cancel token, bails) then SUCCEEDS on the auto-resumed retry. Writes a
/// `running` resume marker on attempt 1 so the executor's S3 `decide_resume`
/// returns Resume on attempt 2 and injects `resume_from`. Mirrors
/// `ResumableFlaky` but the failure mechanism is a DIVERGENCE KILL (the
/// coordinator cancels its token after the NaN step), not a returned error.
pub(super) struct DivergeThenResume;
impl DivergeThenResume {
    pub(super) fn resume_dir(ctx: &StageContext) -> std::path::PathBuf {
        ctx.job_dir.join("diverge_resume_dir")
    }
}
#[async_trait]
impl Stage for DivergeThenResume {
    const NAME: &'static str = "diverge_then_resume";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    };
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    fn resume_handle(
        &self,
        ctx: &StageContext,
        _args: &EmptyArgs,
    ) -> Option<crate::framework::resume::ResumeToken> {
        Some(crate::framework::resume::ResumeToken {
            resume_dir: Self::resume_dir(ctx),
            required_keys: &[],
        })
    }
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        DIV_RESUME_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        if ctx.attempt == 1 {
            // Write a `running` marker keyed on THIS run's id so the retry
            // (same run_id) resolves to Resume.
            let dir = Self::resume_dir(ctx);
            std::fs::create_dir_all(&dir).unwrap();
            let run_id = ctx
                .job_dir
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            let state = crate::framework::resume::ResumeState {
                status: "running".into(),
                run_id,
                pid: 0,
                heartbeat_unix: now,
                ..Default::default()
            };
            std::fs::write(
                dir.join("state.json"),
                serde_json::to_string(&state).unwrap(),
            )
            .unwrap();
            // Diverge: emit a non-finite step. The coordinator's KillOnNaN
            // watcher records the divergence + cancels THIS node's token.
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: Self::NAME.to_string(),
                update: serde_json::json!({ "loss": "nan", "step": 1 }),
            });
            // Park until the kill fires, then bail like a SIGTERM'd trainer.
            ctx.cancel.cancelled().await;
            return Err(StageError::Cancelled);
        }
        // Attempt 2: the executor must have injected the resume dir (auto-resume).
        if ctx.resume_from.as_deref() == Some(Self::resume_dir(ctx).as_path()) {
            DIV_RESUME_SAW_RESUME.store(true, Ordering::SeqCst);
        }
        Ok(Counter { n: input.n + 1 })
    }
}
impl Compatible<LamuTrainerBackend> for DivergeThenResume {}

#[tokio::test]
async fn divergence_kill_retries_resumes_and_completes() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DIV_RESUME_ATTEMPTS.store(0, Ordering::SeqCst);
    DIV_RESUME_SAW_RESUME.store(false, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    // MakeOne → DivergeThenResume (diverges on attempt 1, resumes on 2).
    let plan = Plan::<(), LamuTrainerBackend>::new("div_resume", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(DivergeThenResume, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("divergence kill must fire + retry — a parked stage would hang")
        .expect("a diverged-then-resumed run RECOVERS → execute returns Ok");

    assert_eq!(
        DIV_RESUME_ATTEMPTS.load(Ordering::SeqCst),
        2,
        "ran twice: diverge (killed) then resumed"
    );
    assert!(
        DIV_RESUME_SAW_RESUME.load(Ordering::SeqCst),
        "attempt 2 must see resume_from = the checkpoint dir (S3 auto-resume reached)"
    );
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(
        counter.n, 2,
        "the recovered run produces its real output (1 → 2)"
    );
}

pub(super) static ALWAYS_DIV_ATTEMPTS: AtomicU32 = AtomicU32::new(0);

/// ALWAYS diverges: every attempt emits a non-finite step + parks + bails.
/// Must exhaust its retries then surface a REAL `Diverged` failure — NOT a
/// silent prune.
pub(super) struct AlwaysDiverge;
#[async_trait]
impl Stage for AlwaysDiverge {
    const NAME: &'static str = "always_diverge";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 3,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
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
        ALWAYS_DIV_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": "nan" }),
        });
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for AlwaysDiverge {}

#[tokio::test]
async fn always_diverges_exhausts_retries_then_fails_not_pruned() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    ALWAYS_DIV_ATTEMPTS.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    let plan = Plan::<(), LamuTrainerBackend>::new("always_div", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(AlwaysDiverge, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("repeated divergence must keep firing the kill + bounded retry");

    // Terminal: a REAL surfaced failure (NOT a silent Ok-with-pruned-branch).
    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "always_diverge");
            assert!(
                matches!(source, StageError::Diverged { .. }),
                "exhausted divergence must surface StageError::Diverged, got {source:?}"
            );
        }
        other => panic!("expected StageFailed(Diverged), got {other:?}"),
    }
    assert_eq!(
        ALWAYS_DIV_ATTEMPTS.load(Ordering::SeqCst),
        3,
        "diverged node retries up to max_attempts (3) before the terminal failure"
    );
}

// ════════════════════════════════════════════════════════════════
// S1 RACE — stale buffered divergence steps must NOT re-kill the retry.
//
// A REAL diverging trainer emits MANY `{"loss":"nan"}` StageSteps before its
// killpg teardown reaps the subprocess. Those steps buffer in the lossy
// broadcast and arrive at the coordinator AFTER `run_node` promoted the kill
// to `Diverged`, re-armed the slot with a FRESH token, and started attempt 2.
// WITHOUT the `kill_flagged` latch a stale step finds the fresh (un-cancelled)
// token, slips past the idempotency guard, and cancels it — spuriously killing
// attempt 2. These two tests emit ≥3 NaN steps per attempt to exercise that
// window (the prior single-NaN-step tests never could).
// ════════════════════════════════════════════════════════════════

pub(super) static MULTI_DIV_RESUME_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
pub(super) static MULTI_DIV_RESUME_SAW_RESUME: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Like `DivergeThenResume`, but models a REAL diverging trainer faithfully:
/// it emits a BURST of non-finite steps (all flushed to the broadcast BEFORE
/// the stage future returns — exactly as the lamu backend's `run` joins its
/// stdout reader via `stdout_reader.await` before returning, so every
/// `StageStep` precedes the worker's `StageRetrying`), then parks + bails. The
/// burst is long (≥3 is the spec; the extra steps just make the coordinator's
/// drain lag the worker's re-arm reliably, so the race is hit on every run).
///
/// The race (needs the multi-thread runtime, hence the test's `multi_thread`
/// flavor): NaN#1 fires the kill (latch set); while the coordinator still has
/// NaN#2/#3 BUFFERED and undrained, the worker — on the other thread — bails,
/// re-arms the slot with a FRESH token, and emits `StageRetrying`. WITHOUT the
/// `kill_flagged` latch the coordinator then drains NaN#2 against that fresh
/// (un-cancelled) token, slips past the `is_cancelled()` guard, and re-fires
/// the kill → attempt 2 is spuriously killed → exhausted → the plan FAILS.
/// WITH the latch, NaN#2/#3 short-circuit at the `kill_flagged` guard until
/// the node's `StageRetrying` clears it (and the single broadcast guarantees
/// all of attempt-1's NaN steps precede that `StageRetrying`).
///
/// Attempt 2 sleeps a beat (watching its own cancel token) so a pre-fix
/// re-kill lands mid-run: the re-kill cancels it → it bails → a 3rd attempt
/// runs → the attempt-count assertion (== 2) trips.
pub(super) struct MultiStepDivergeThenResume;
impl MultiStepDivergeThenResume {
    pub(super) fn resume_dir(ctx: &StageContext) -> std::path::PathBuf {
        ctx.job_dir.join("multi_diverge_resume_dir")
    }
}
#[async_trait]
impl Stage for MultiStepDivergeThenResume {
    const NAME: &'static str = "multi_step_diverge_then_resume";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    };
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    fn resume_handle(
        &self,
        ctx: &StageContext,
        _args: &EmptyArgs,
    ) -> Option<crate::framework::resume::ResumeToken> {
        Some(crate::framework::resume::ResumeToken {
            resume_dir: Self::resume_dir(ctx),
            required_keys: &[],
        })
    }
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        MULTI_DIV_RESUME_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        if ctx.attempt == 1 {
            // Write a `running` marker so the retry auto-resumes (S3).
            let dir = Self::resume_dir(ctx);
            std::fs::create_dir_all(&dir).unwrap();
            let run_id = ctx
                .job_dir
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs();
            let state = crate::framework::resume::ResumeState {
                status: "running".into(),
                run_id,
                pid: 0,
                heartbeat_unix: now,
                ..Default::default()
            };
            std::fs::write(
                dir.join("state.json"),
                serde_json::to_string(&state).unwrap(),
            )
            .unwrap();
            // Burst of NaN steps, all emitted BEFORE this future returns
            // (faithful to the joined stdout reader). They land in the
            // broadcast in order; the steps after the first are the stale
            // buffered steps the coordinator may not drain until after the
            // re-arm. A long burst widens the window: while the coordinator
            // works through the queue, the worker (other thread) bails +
            // re-arms, so a later step is drained against the FRESH token. ≥3
            // satisfies the spec; the extra steps just make the race reliable.
            for step in 1..=24u32 {
                let _ = ctx.status_tx.send(StageEvent::StageStep {
                    node_idx: ctx.node_idx,
                    stage_name: Self::NAME.to_string(),
                    update: serde_json::json!({ "loss": "nan", "step": step }),
                });
            }
            // Park until the kill fires (NaN#1), then bail like a SIGTERM'd
            // trainer. The return → re-arm → StageRetrying happens while the
            // coordinator may still have NaN#2/#3 buffered.
            ctx.cancel.cancelled().await;
            return Err(StageError::Cancelled);
        }
        // Attempt 2: must have been auto-resumed AND not spuriously re-killed.
        if ctx.resume_from.as_deref() == Some(Self::resume_dir(ctx).as_path()) {
            MULTI_DIV_RESUME_SAW_RESUME.store(true, Ordering::SeqCst);
        }
        // Stay alive a beat, watching our own cancel token, so a pre-fix
        // re-kill (from a stale buffered NaN step) lands mid-run → bail → a
        // 3rd attempt → the attempt-count assertion (== 2) trips. With the
        // fix nothing cancels us and we return Ok.
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_millis(200)) => {}
            _ = ctx.cancel.cancelled() => {
                return Err(StageError::Cancelled);
            }
        }
        Ok(Counter { n: input.n + 1 })
    }
}
impl Compatible<LamuTrainerBackend> for MultiStepDivergeThenResume {}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_step_divergence_burst_does_not_re_kill_the_retry() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MULTI_DIV_RESUME_ATTEMPTS.store(0, Ordering::SeqCst);
    MULTI_DIV_RESUME_SAW_RESUME.store(false, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    // MakeOne → MultiStepDivergeThenResume (3 NaN steps on attempt 1, resumes).
    let plan = Plan::<(), LamuTrainerBackend>::new("multi_div_resume", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(MultiStepDivergeThenResume, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("divergence kill must fire + retry — a parked stage would hang")
        // THE BUG: without the latch, stale step #2/#3 cancel attempt 2's
        // fresh token → attempt 2 is killed → exhausted → `Err(Diverged)`.
        // With the latch, attempt 2 runs clean and the plan RECOVERS.
        .expect("a multi-NaN-step diverge must still recover (attempt 2 not re-killed)");

    assert_eq!(
        MULTI_DIV_RESUME_ATTEMPTS.load(Ordering::SeqCst),
        2,
        "ran exactly twice: attempt 1 diverged (burst of NaN), attempt 2 succeeded — \
         the stale buffered steps must NOT inflate the attempt count by re-killing"
    );
    assert!(
        MULTI_DIV_RESUME_SAW_RESUME.load(Ordering::SeqCst),
        "attempt 2 must see resume_from (auto-resume reached) and run to completion"
    );
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(
        counter.n, 2,
        "the recovered run produces its real output (1 → 2)"
    );
}

pub(super) static MULTI_ALWAYS_DIV_ATTEMPTS: AtomicU32 = AtomicU32::new(0);

/// ALWAYS diverges, emitting a long BURST of NaN steps every attempt (≥3 is
/// the spec; 24 makes the coordinator's drain lag the worker's re-arm reliably
/// — same rationale as `MultiStepDivergeThenResume`). The extra stale steps
/// must neither INFLATE the count (re-kill a fresh attempt with a straggler so
/// the run burns attempts faster than it should) nor DEFLATE it — it must
/// terminate as `Diverged` after EXACTLY `max_attempts`.
pub(super) struct MultiStepAlwaysDiverge;
#[async_trait]
impl Stage for MultiStepAlwaysDiverge {
    const NAME: &'static str = "multi_step_always_diverge";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 3,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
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
        MULTI_ALWAYS_DIV_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        for step in 1..=24u32 {
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: Self::NAME.to_string(),
                update: serde_json::json!({ "loss": "nan", "step": step }),
            });
        }
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for MultiStepAlwaysDiverge {}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_step_always_diverge_exhausts_exactly_max_attempts() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MULTI_ALWAYS_DIV_ATTEMPTS.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    let plan = Plan::<(), LamuTrainerBackend>::new("multi_always_div", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(MultiStepAlwaysDiverge, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("repeated multi-step divergence must keep firing the kill + bounded retry");

    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "multi_step_always_diverge");
            assert!(
                matches!(source, StageError::Diverged { .. }),
                "exhausted divergence must surface StageError::Diverged, got {source:?}"
            );
        }
        other => panic!("expected StageFailed(Diverged), got {other:?}"),
    }
    assert_eq!(
        MULTI_ALWAYS_DIV_ATTEMPTS.load(Ordering::SeqCst),
        3,
        "the burst of stale NaN steps must NOT inflate or deflate the count — \
         exactly max_attempts (3) attempts, then terminal Diverged"
    );
}

pub(super) static TARGETED_KILL_RAN: AtomicU32 = AtomicU32::new(0);

/// Under S1 a `KillBranch` on a DIVERGED step is a divergence kill (it populates the
/// registry), so the only PLAIN (non-divergence) cancel reachable through the
/// public API is a plan cancel. This node parks WITHOUT emitting a divergence
/// step, so a plan cancel leaves the registry empty → the prior fail-fast
/// `Cancelled` (no retry) path, byte-identical to before S1.
pub(super) struct SlowOnce;
#[async_trait]
impl Stage for SlowOnce {
    const NAME: &'static str = "slow_once";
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
        TARGETED_KILL_RAN.fetch_add(1, Ordering::SeqCst);
        // Park on the (plan-rooted) cancel token; bail when it fires. No
        // divergence step emitted → no registry entry → a PLAIN cancel.
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for SlowOnce {}

#[tokio::test]
async fn plan_cancel_of_non_diverging_node_does_not_retry() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    TARGETED_KILL_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    // Control policy ON (so the registry exists), but the node never diverges.
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));
    let cancel = ctx.cancel.clone();

    let plan = Plan::<(), LamuTrainerBackend>::new("plain_cancel", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(SlowOnce, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    // Fire a plan cancel once SlowOnce is running — parked, not diverged.
    // Cancelling on a timer instead raced the launch: on a loaded host the
    // cancel could land before SlowOnce started, and it then never ran.
    tokio::spawn(async move {
        until_count(&TARGETED_KILL_RAN, 1).await;
        cancel.cancel();
    });
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("plan cancel must unwind promptly");
    assert!(
        matches!(result, Err(PlanError::Cancelled)),
        "a plan cancel of a non-diverged node is Cancelled (fail-fast), not retried/Diverged"
    );
    assert_eq!(
        TARGETED_KILL_RAN.load(Ordering::SeqCst),
        1,
        "a plain (non-divergence) cancel must NOT retry — runs exactly once"
    );
}

pub(super) static DCHECK_RAN: AtomicU32 = AtomicU32::new(0);

/// Emits a BENIGN-looking step (finite loss) but overrides
/// `divergence_check` to return true on it — proving the coordinator now
/// INVOKES `divergence_check` (previously dead code). Diverges once then
/// succeeds on the (plain, non-resumable) retry.
pub(super) struct DivergenceCheckStage;
#[async_trait]
impl Stage for DivergenceCheckStage {
    const NAME: &'static str = "divergence_check_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    };
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    fn divergence_check(&self, step: &serde_json::Value) -> bool {
        // Fire on a FINITE metric KillOnNaN would let pass → only the
        // divergence_check invocation can produce this kill.
        step.get("loss")
            .and_then(|v| v.as_f64())
            .is_some_and(|l| l > 100.0)
    }
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        let attempt = DCHECK_RAN.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt == 1 {
            // A BENIGN-looking (finite) but huge loss — KillOnNaN ignores it;
            // only divergence_check fires.
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: Self::NAME.to_string(),
                update: serde_json::json!({ "loss": 9999.0, "step": 1 }),
            });
            ctx.cancel.cancelled().await;
            return Err(StageError::Cancelled);
        }
        Ok(Counter { n: input.n + 5 })
    }
}
impl Compatible<LamuTrainerBackend> for DivergenceCheckStage {}

#[tokio::test]
async fn divergence_check_override_fires_kill_and_retry() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DCHECK_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    let plan = Plan::<(), LamuTrainerBackend>::new("dcheck", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(DivergenceCheckStage, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("divergence_check kill must fire + retry")
        .expect("diverged-then-recovered → Ok");

    assert_eq!(
        DCHECK_RAN.load(Ordering::SeqCst),
        2,
        "divergence_check fired the kill on attempt 1 (finite metric KillOnNaN ignores), retried"
    );
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(counter.n, 6, "recovered run produces its output (1 → 6)");
}

pub(super) static SIB_DIV_RAN: AtomicU32 = AtomicU32::new(0);
pub(super) static SIB_OK_RAN: AtomicU32 = AtomicU32::new(0);

/// A sibling that runs normally (no divergence) — must complete even when a
/// concurrent sibling is divergence-killed.
pub(super) struct QuietSibling;
#[async_trait]
impl Stage for QuietSibling {
    const NAME: &'static str = "quiet_sibling";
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
        // Stay in flight until the diverging branch has been killed once and
        // retried, so a kill demonstrably happens while this node is running.
        until_count(&SIB_DIV_RAN, 2).await;
        SIB_OK_RAN.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: input.n + 10 })
    }
}
impl Compatible<LamuTrainerBackend> for QuietSibling {}

/// ALWAYS diverges on a `Gpu` so it is concurrent with the `Cpu` sibling and
/// (after exhausting retries) fails the plan — proving the kill targets ONLY
/// the diverging node, never its sibling.
pub(super) struct AlwaysDivergeGpu;
#[async_trait]
impl Stage for AlwaysDivergeGpu {
    const NAME: &'static str = "always_diverge_gpu";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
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
        let attempt = SIB_DIV_RAN.fetch_add(1, Ordering::SeqCst) + 1;
        // The final attempt diverges only after the sibling has completed, so
        // the plan's fail-fast cannot pre-empt a sibling that had not yet run.
        if attempt == Self::RETRY.max_attempts {
            until_count(&SIB_OK_RAN, 1).await;
        }
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": "nan" }),
        });
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}
impl Compatible<LamuTrainerBackend> for AlwaysDivergeGpu {}

#[tokio::test]
async fn divergence_kill_does_not_affect_concurrent_sibling() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    SIB_DIV_RAN.store(0, Ordering::SeqCst);
    SIB_OK_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(crate::framework::control::KillOnNaN));

    // MakeOne → fork(AlwaysDivergeGpu[Gpu], QuietSibling[Cpu]) → merge(SumTwo).
    // The Gpu branch diverges (killed, retried, then fails the plan); the Cpu
    // sibling runs CONCURRENTLY and must complete before the plan fails-fast.
    let plan = Plan::<(), LamuTrainerBackend>::new("sib_div", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(AlwaysDivergeGpu, EmptyArgs, QuietSibling, EmptyArgs)
        .merge(SumTwo, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("sibling must finish; diverging branch must exhaust + fail");

    // The plan fails on the exhausted divergence (a REAL failure now).
    assert!(
        matches!(
            result,
            Err(PlanError::StageFailed { ref stage, .. }) if stage == "always_diverge_gpu"
        ),
        "the exhausted-divergence branch surfaces a StageFailed, got {result:?}"
    );
    assert_eq!(
        SIB_OK_RAN.load(Ordering::SeqCst),
        1,
        "the concurrent QUIET sibling must run to completion despite the divergence kill"
    );
    assert_eq!(
        SIB_DIV_RAN.load(Ordering::SeqCst),
        2,
        "the diverging node ran its max_attempts (2), never touching the sibling"
    );
}
