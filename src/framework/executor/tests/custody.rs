// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: the launch custody every way off the box obeys
//! (docs/EXPORT_BOUNDARY.md, "Launch custody").

// See tests.rs: the suite serializes on a lock held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;
use blut_types::trust::DataClass;

/// How many times [`AsksToLeave`] ran.
static ASKED: AtomicU32 = AtomicU32::new(0);

/// `() -> Counter`: 1 when its context lets it send its job's bytes off the
/// machine, as `connector_store` asks before its put; else 0.
struct AsksToLeave;
#[async_trait]
impl Stage for AsksToLeave {
    const NAME: &'static str = "custody_asks_to_leave";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        ASKED.fetch_add(1, Ordering::SeqCst);
        Ok(Counter {
            n: u32::from(ctx.may_leave_box()),
        })
    }
}
impl Compatible<LamuTrainerBackend> for AsksToLeave {}

fn asks(recipe_args: serde_json::Value) -> CompiledPlan {
    Plan::<(), LamuTrainerBackend>::new("custody_asks", recipe_args)
        .start(AsksToLeave, EmptyArgs)
        .finish()
        .into_compiled()
}

/// Whether the stage of a run of `recipe_args` under `ctx` may leave.
async fn may_leave(ctx: ExecCtx, recipe_args: serde_json::Value) -> bool {
    let result = execute_plan(asks(recipe_args), ctx).await.unwrap();
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    out.n == 1
}

/// Points the stores the export boundary reads into `dir` while held.
struct Stores {
    _lock: std::sync::MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl Stores {
    fn under(dir: &Path) -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let vars = [
            ("BLUT_TRAIN_DATA_DIR", dir.join("data")),
            ("BLUT_TRAIN_JOBS_DIR", dir.join("jobs")),
            ("BLUT_REGISTRY_DB", dir.join("data").join("registry.db")),
            ("BLUT_MEMORY_DB", dir.join("data").join("conversations.db")),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(key, value) };
        }
        Self { _lock: lock, saved }
    }
}

impl Drop for Stores {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// A run whose launcher gave no custody (a library caller of
/// `execute_plan`) ran its stages under an Internal custody unless an
/// adapter or SSH hosts were installed: `connector_store` put the bytes of
/// a plan whose arguments carry a restriction marker off the box. A stage
/// that asks now gets the boundary's judgement of the plan; open data still
/// leaves.
#[tokio::test]
async fn a_stage_of_a_run_no_launcher_judged_gets_the_boundarys_judgement() {
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let ctx = |name: &str| ExecCtx::new(td.path().join(name));
    let marked = serde_json::json!({ "data": { "data_class": "clinical" } });
    assert!(!may_leave(ctx("marked"), marked.clone()).await);
    assert!(may_leave(ctx("open"), serde_json::json!({ "lr": 1 })).await);
    // What a launcher gave is what the stage sees.
    assert!(
        !may_leave(
            ctx("given-r").with_custody(DataClass::Restricted),
            serde_json::json!({})
        )
        .await
    );
    assert!(may_leave(ctx("given-i").with_custody(DataClass::Internal), marked).await);
    // A restricted tenant never leaves.
    let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
    assert!(
        !may_leave(
            ctx("tenant")
                .with_tenant(clinical)
                .with_custody(DataClass::Internal),
            serde_json::json!({})
        )
        .await
    );
}

/// `--launcher slurm` and `--launcher ray` run the plan's stages on a
/// cluster, and were gated by the tenant and argument markers only: a run
/// whose launch custody the boundary judged Restricted (a clinical read by
/// path) was submitted. Now refused before any stage runs; an open run is
/// not.
#[tokio::test]
async fn a_cluster_launch_target_refuses_a_restricted_custody() {
    use crate::config::launcher::LaunchTarget;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    for target in [LaunchTarget::Slurm, LaunchTarget::Ray] {
        let name = target.as_str();
        let before = ASKED.load(Ordering::SeqCst);
        let ctx = ExecCtx::new(td.path().join(format!("{name}-r")))
            .with_custody(DataClass::Restricted)
            .with_launch_target(target);
        let error = execute_plan(asks(serde_json::json!({})), ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("--launcher {name} cannot place this plan"))
                && error.contains("launch custody is restricted")
                && error.contains("Nothing ran"),
            "{error}"
        );
        assert_eq!(ASKED.load(Ordering::SeqCst), before, "a stage ran");
        // Unjudged and marked: the executor judges it, and refuses.
        let ctx = ExecCtx::new(td.path().join(format!("{name}-m"))).with_launch_target(target);
        let marked = serde_json::json!({ "data_class": "restricted" });
        assert!(execute_plan(asks(marked), ctx).await.is_err());
        assert_eq!(ASKED.load(Ordering::SeqCst), before, "a stage ran");
        // Open: it runs.
        let ctx = ExecCtx::new(td.path().join(format!("{name}-o"))).with_launch_target(target);
        assert!(may_leave(ctx, serde_json::json!({ "lr": 1 })).await);
    }
}

/// A node of a launch whose custody is Restricted was sent to a p2p peer:
/// placement asked only whether the tenant was restricted. An open launch
/// still dispatches, and one no launcher judged is judged.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_restricted_launch_custody_keeps_every_node_off_the_peers() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockDispatchPolicy, MockExecutionAdapter};
    use super::seeded::SeededDispatchable;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let run = |name: &str, custody: Option<DataClass>, args: serde_json::Value| {
        let mut ctx = ExecCtx::new(td.path().join(name));
        ctx.custody = custody;
        async move {
            let submits = Arc::new(AtomicU32::new(0));
            let ctx = ctx.with_execution_adapter(
                Arc::new(MockDispatchPolicy {
                    dispatchable: "seeded_dispatchable",
                }),
                Arc::new(MockExecutionAdapter {
                    outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
                    submit_count: submits.clone(),
                }),
            );
            let plan = Plan::<(), LamuTrainerBackend>::new("custody_p2p", args)
                .start(SeededDispatchable, EmptyArgs)
                .finish()
                .into_compiled();
            let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
            let out: Counter = result.final_output.unwrap().into_typed().unwrap();
            (out.n, submits.load(Ordering::SeqCst))
        }
    };
    let open = serde_json::json!({});
    let marked = serde_json::json!({ "classification": "phi" });
    // The peer takes an open node; a Restricted one runs here (seed 0).
    assert_eq!(
        run("open", Some(DataClass::Internal), open.clone()).await,
        (42, 1)
    );
    assert_eq!(
        run("restricted", Some(DataClass::Restricted), open.clone()).await,
        (1000, 0)
    );
    // No custody given: the boundary judges the plan's arguments.
    assert_eq!(run("judged-open", None, open).await, (42, 1));
    assert_eq!(run("judged-marked", None, marked).await, (1000, 0));
}

/// `--launcher cloud` sends every stage to the workers: a launch whose
/// custody is Restricted is refused before any stage is submitted.
#[cfg(feature = "cloud")]
#[tokio::test]
async fn a_cloud_launch_with_a_restricted_custody_submits_nothing() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockDispatchPolicy, MockExecutionAdapter};
    use super::seeded::SeededDispatchable;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let submits = Arc::new(AtomicU32::new(0));
    let ctx = ExecCtx::new(td.path().join("cloud"))
        .with_custody(DataClass::Restricted)
        .with_launch_target(crate::config::launcher::LaunchTarget::Cloud)
        .with_execution_adapter(
            Arc::new(MockDispatchPolicy {
                dispatchable: "seeded_dispatchable",
            }),
            Arc::new(MockExecutionAdapter {
                outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
                submit_count: submits.clone(),
            }),
        );
    let plan = Plan::<(), LamuTrainerBackend>::new("custody_cloud", serde_json::json!({}))
        .start(SeededDispatchable, EmptyArgs)
        .finish()
        .into_compiled();
    let error = ParallelExecutor::execute(plan, ctx)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("--launcher cloud cannot place this plan")
            && error.contains("launch custody is restricted"),
        "{error}"
    );
    assert_eq!(submits.load(Ordering::SeqCst), 0);
}
