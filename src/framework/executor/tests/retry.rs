// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: D1 retry, D2 timeout and S3 auto-resume.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ════════════════════════════════════════════════════════════════
// D1 retry + D2 timeout.
// ════════════════════════════════════════════════════════════════

use crate::framework::retry::{Backoff, RetryOn, RetryPolicy, StageTimeout};

pub(super) static FLAKY_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
pub(super) static FLAKY_FAILS: AtomicU32 = AtomicU32::new(0);

/// Fails its first `FLAKY_FAILS` attempts (transient Backend error),
/// then succeeds.
pub(super) struct Flaky;
#[async_trait]
impl Stage for Flaky {
    const NAME: &'static str = "flaky";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 4,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    };
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        let n = FLAKY_ATTEMPTS.fetch_add(1, Ordering::SeqCst) + 1;
        if n <= FLAKY_FAILS.load(Ordering::SeqCst) {
            Err(StageError::Backend(anyhow::anyhow!("transient blip #{n}")))
        } else {
            Ok(Counter { n })
        }
    }
}
impl Compatible<LamuTrainerBackend> for Flaky {}

#[tokio::test]
async fn retry_succeeds_after_transient_failures() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    FLAKY_ATTEMPTS.store(0, Ordering::SeqCst);
    FLAKY_FAILS.store(2, Ordering::SeqCst); // fail twice, succeed on #3
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let ctx = ExecCtx::new(job_dir.clone());
    let mut rx = ctx.status.subscribe();
    let plan = Plan::<(), LamuTrainerBackend>::new("retry", serde_json::json!({}))
        .start(Flaky, EmptyArgs)
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(FLAKY_ATTEMPTS.load(Ordering::SeqCst), 3, "ran 3 attempts");
    assert_eq!(r.n_cache_misses, 1);
    assert_eq!(
        cache_entry_count(&job_dir),
        1,
        "only the successful attempt is cached"
    );
    let mut retrying = 0;
    while let Ok(evt) = rx.try_recv() {
        if matches!(evt, StageEvent::StageRetrying { .. }) {
            retrying += 1;
        }
    }
    assert_eq!(retrying, 2, "two retry events for two transient failures");
}

#[tokio::test]
async fn retry_hook_runs_after_non_gpu_admission_is_released() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    FLAKY_ATTEMPTS.store(0, Ordering::SeqCst);
    FLAKY_FAILS.store(1, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let mut ctx = ExecCtx::new(td.path().to_path_buf())
        .with_resource_limit(Resource::Cpu, 1)
        .with_max_in_flight(1);
    let cpu = ctx.resources[&Resource::Cpu].clone();
    let released_before_hook = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let hook_observation = released_before_hook.clone();
    ctx = ctx.with_retry_hook(Arc::new(move |_| {
        hook_observation.store(cpu.available_permits() == 1, Ordering::SeqCst);
    }));
    let plan = Plan::<(), LamuTrainerBackend>::new("retry-release", serde_json::json!({}))
        .start(Flaky, EmptyArgs)
        .finish()
        .into_compiled();

    ParallelExecutor::execute(plan, ctx).await.unwrap();

    assert!(
        released_before_hook.load(Ordering::SeqCst),
        "ordinary CPU admission must be released before the retry hook runs"
    );
}

// ── S3 auto-resume: a retry injects --resume from the checkpoint ──
pub(super) static RESUMABLE_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
pub(super) static RESUMABLE_SAW_RESUME: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Fails transiently on attempt 1 (after writing a `running` resume marker),
/// succeeds on attempt 2 — and asserts the Executor injected `resume_from`
/// (the auto-resume wiring) by then.
pub(super) struct ResumableFlaky;
impl ResumableFlaky {
    pub(super) fn resume_dir(ctx: &StageContext) -> std::path::PathBuf {
        ctx.job_dir.join("resume_dir")
    }
}
#[async_trait]
impl Stage for ResumableFlaky {
    const NAME: &'static str = "resumable_flaky";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 2,
        backoff: Backoff::None,
        retry_on: RetryOn::Transient,
    };
    type Input = ();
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
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        let n = RESUMABLE_ATTEMPTS.fetch_add(1, Ordering::SeqCst) + 1;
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
            return Err(StageError::OutOfMemory {
                detail: "transient #1".into(),
            });
        }
        // Attempt 2: the executor must have injected the resume dir.
        if ctx.resume_from.as_deref() == Some(Self::resume_dir(ctx).as_path()) {
            RESUMABLE_SAW_RESUME.store(true, Ordering::SeqCst);
        }
        Ok(Counter { n })
    }
}
impl Compatible<LamuTrainerBackend> for ResumableFlaky {}

#[tokio::test]
async fn retry_auto_injects_resume_from_checkpoint() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    RESUMABLE_ATTEMPTS.store(0, Ordering::SeqCst);
    RESUMABLE_SAW_RESUME.store(false, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf());
    let plan = Plan::<(), LamuTrainerBackend>::new("resume", serde_json::json!({}))
        .start(ResumableFlaky, EmptyArgs)
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(
        RESUMABLE_ATTEMPTS.load(Ordering::SeqCst),
        2,
        "ran twice (fail then resume)"
    );
    assert!(
        RESUMABLE_SAW_RESUME.load(Ordering::SeqCst),
        "attempt 2 must see resume_from = the checkpoint dir (auto-resume wired)"
    );
    let _ = r;
}

pub(super) static DET_ATTEMPTS: AtomicU32 = AtomicU32::new(0);

/// Always fails with a DETERMINISTIC error (BadInput) — must NOT be
/// retried even under `AllErrors` with `max_attempts=5`.
pub(super) struct DeterministicFail;
#[async_trait]
impl Stage for DeterministicFail {
    const NAME: &'static str = "deterministic_fail";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: RetryPolicy = RetryPolicy {
        max_attempts: 5,
        backoff: Backoff::None,
        retry_on: RetryOn::AllErrors,
    };
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        DET_ATTEMPTS.fetch_add(1, Ordering::SeqCst);
        Err(StageError::BadInput("nope".into()))
    }
}
impl Compatible<LamuTrainerBackend> for DeterministicFail {}

#[tokio::test]
async fn deterministic_error_not_retried() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DET_ATTEMPTS.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("det", serde_json::json!({}))
        .start(DeterministicFail, EmptyArgs)
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await;
    assert!(matches!(r, Err(PlanError::StageFailed { .. })));
    assert_eq!(
        DET_ATTEMPTS.load(Ordering::SeqCst),
        1,
        "a deterministic BadInput must run exactly once despite max_attempts=5"
    );
}

/// Sleeps far longer than its hard timeout — tests the HARD timeout.
pub(super) struct SleepForever;
#[async_trait]
impl Stage for SleepForever {
    const NAME: &'static str = "sleep_forever";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const TIMEOUT: StageTimeout = StageTimeout {
        soft: None,
        hard: Some(std::time::Duration::from_millis(100)),
    };
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        Ok(Counter { n: 1 })
    }
}
impl Compatible<LamuTrainerBackend> for SleepForever {}

#[tokio::test]
async fn hard_timeout_fails_a_hung_stage() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("to", serde_json::json!({}))
        .start(SleepForever, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = SequentialExecutor::execute(plan, ctx);
    let r = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("hard timeout must fire before the test's hang guard");
    match r {
        Err(PlanError::StageFailed { source, .. }) => {
            assert!(
                matches!(source, StageError::Timeout { .. }),
                "got {source:?}"
            );
        }
        other => panic!("expected StageFailed(Timeout), got {other:?}"),
    }
}
