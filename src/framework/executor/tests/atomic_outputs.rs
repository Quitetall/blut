// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: FW-2 atomic stage outputs.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ── FW-2 atomic stage outputs ────────────────────────────────────
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(super) struct WriteThenArgs {
    pub(super) mode: String,
}

pub(super) struct WriteThen;
#[async_trait]
impl Stage for WriteThen {
    const NAME: &'static str = "write_then";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = WriteThenArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &WriteThenArgs,
    ) -> Result<Counter, StageError> {
        let marker = ctx.stage_dir.join("partial.txt");
        std::fs::write(&marker, b"half-written").map_err(|source| StageError::Io {
            path: marker,
            source,
        })?;
        match args.mode.as_str() {
            "ok" => Ok(Counter { n: 1 }),
            "cancel" => {
                ctx.cancel.cancel();
                Ok(Counter { n: 1 })
            }
            _ => Err(StageError::BadInput("forced mid-stage failure".into())),
        }
    }
}
impl Compatible<LamuTrainerBackend> for WriteThen {}

pub(super) fn write_then_final_dir(job_dir: &Path) -> PathBuf {
    job_dir.join("stages").join("0-write_then")
}

pub(super) fn leftover_tmp_dirs(job_dir: &Path) -> Vec<PathBuf> {
    let stages = job_dir.join("stages");
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&stages) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with(".tmp-") {
                out.push(e.path());
            }
        }
    }
    out
}

pub(super) fn cache_entry_count(job_dir: &Path) -> usize {
    std::fs::read_dir(job_dir.join("_cache/v1/cache-invocations"))
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().is_file())
        .count()
}

#[tokio::test]
async fn partial_output_cleaned_on_stage_error() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let ctx = ExecCtx::new(job_dir.clone());
    let plan = Plan::<(), LamuTrainerBackend>::new("fw2-err", serde_json::json!({}))
        .start(WriteThen, WriteThenArgs { mode: "err".into() })
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await;
    assert!(
        matches!(r, Err(PlanError::StageFailed { .. })),
        "stage must fail"
    );
    let final_dir = write_then_final_dir(&job_dir);
    assert!(!final_dir.exists(), "FW-2: no final dir after error");
    assert!(
        leftover_tmp_dirs(&job_dir).is_empty(),
        "FW-2: tmp removed on error"
    );
    assert_eq!(
        cache_entry_count(&job_dir),
        0,
        "FW-2: failed stage not cached"
    );
}

#[tokio::test]
async fn partial_output_cleaned_on_cancel() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let ctx = ExecCtx::new(job_dir.clone());
    let plan = Plan::<(), LamuTrainerBackend>::new("fw2-cancel", serde_json::json!({}))
        .start(
            WriteThen,
            WriteThenArgs {
                mode: "cancel".into(),
            },
        )
        .finish()
        .into_compiled();
    let r = SequentialExecutor::execute(plan, ctx).await;
    assert!(
        matches!(r, Err(PlanError::Cancelled)),
        "mid-stage cancel → Cancelled, got {r:?}"
    );
    let final_dir = write_then_final_dir(&job_dir);
    assert!(
        !final_dir.exists(),
        "FW-2: cancelled stage leaves no partial"
    );
    assert!(
        leftover_tmp_dirs(&job_dir).is_empty(),
        "FW-2: tmp removed on cancel"
    );
    assert_eq!(
        cache_entry_count(&job_dir),
        0,
        "FW-2: cancelled stage not cached"
    );
}

#[tokio::test]
async fn successful_stage_output_promoted_atomically() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let ctx = ExecCtx::new(job_dir.clone());
    let cache = ctx.cache.clone();
    let plan = Plan::<(), LamuTrainerBackend>::new("fw2-ok", serde_json::json!({}))
        .start(WriteThen, WriteThenArgs { mode: "ok".into() })
        .finish()
        .into_compiled();
    let res = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(res.n_cache_misses, 1);
    let final_dir = write_then_final_dir(&job_dir);
    assert!(
        final_dir.join("partial.txt").exists(),
        "promoted output present"
    );
    assert!(
        final_dir.join("output.metadata.json").exists(),
        "sidecar in promoted dir"
    );
    assert!(
        leftover_tmp_dirs(&job_dir).is_empty(),
        "no tmp survives promote"
    );
    assert_eq!(
        cache_entry_count(&job_dir),
        1,
        "FW-2: successful stage cached"
    );
    let ctx2 = ExecCtx::new(td.path().join("job2"));
    let ctx2 = ExecCtx { cache, ..ctx2 };
    let plan2 = Plan::<(), LamuTrainerBackend>::new("fw2-ok", serde_json::json!({}))
        .start(WriteThen, WriteThenArgs { mode: "ok".into() })
        .finish()
        .into_compiled();
    let res2 = SequentialExecutor::execute(plan2, ctx2).await.unwrap();
    assert_eq!(res2.n_cache_hits, 1, "second run hits promoted cache");
    assert_eq!(res2.n_cache_misses, 0);
}

#[tokio::test]
async fn stale_partial_does_not_contaminate_rerun() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().to_path_buf();
    let final_dir = write_then_final_dir(&job_dir);
    std::fs::create_dir_all(&final_dir).unwrap();
    std::fs::write(final_dir.join("orphan.txt"), b"stale junk").unwrap();
    let ctx = ExecCtx::new(job_dir.clone());
    let plan = Plan::<(), LamuTrainerBackend>::new("fw2-stale", serde_json::json!({}))
        .start(WriteThen, WriteThenArgs { mode: "ok".into() })
        .finish()
        .into_compiled();
    SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert!(
        final_dir.join("partial.txt").exists(),
        "fresh output present"
    );
    assert!(
        !final_dir.join("orphan.txt").exists(),
        "FW-2: stale orphan gone"
    );
}
