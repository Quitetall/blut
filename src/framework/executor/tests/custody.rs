// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: the launch custody every way off the box obeys
//! (docs/EXPORT_BOUNDARY.md, "Launch custody").

// See tests.rs: the suite serializes on a lock held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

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
/// adapter or SSH hosts were installed, and was later judged lazily by the
/// plan's arguments: `connector_store` put the bytes of a plan off the box
/// on a judgement nothing recorded. A run with no custody record is
/// Restricted for every dispatch now (O8), open arguments or not, and no
/// caller can declare a class instead (`ExecCtx::with_custody` is gone: a
/// declared Internal sent a run off the box with no record behind it). Only
/// a recorded Open custody leaves.
#[tokio::test]
async fn library_execute_plan_without_a_record_is_restricted_for_dispatch() {
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let ctx = |name: &str| ExecCtx::new(td.path().join(name));
    let marked = serde_json::json!({ "data": { "data_class": "clinical" } });
    assert!(!may_leave(ctx("marked"), marked).await);
    assert!(!may_leave(ctx("open"), serde_json::json!({ "lr": 1 })).await);
    // A recorded Open custody leaves; a restricted tenant never does.
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let recorded = |name: &str| {
        let run = crate::custody::gate::testing::open_run(judge.clone(), td.path(), name);
        ctx(name).with_run_custody(run)
    };
    assert!(may_leave(recorded("recorded"), serde_json::json!({})).await);
    let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
    assert!(
        !may_leave(
            recorded("recorded-clinical").with_tenant(clinical),
            serde_json::json!({})
        )
        .await
    );
}

/// `--launcher slurm` and `--launcher ray` run the plan's stages on a
/// cluster, and were gated by the tenant and argument markers only: a run
/// whose launch custody the boundary judged Restricted (a clinical read by
/// path) was submitted. Now refused before any stage runs, as is one with
/// no custody record; an open run is not.
#[tokio::test]
async fn a_cluster_launch_target_refuses_a_restricted_custody() {
    use crate::config::launcher::LaunchTarget;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let judge = crate::custody::gate::testing::RuleJudge::new();
    for target in [LaunchTarget::Slurm, LaunchTarget::Ray] {
        let name = target.as_str();
        let before = ASKED.load(Ordering::SeqCst);
        let restricted =
            crate::custody::gate::testing::open_run(judge.clone(), td.path(), &format!("{name}-r"));
        restricted
            .tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
            .unwrap();
        let ctx = ExecCtx::new(td.path().join(format!("{name}-r")))
            .with_run_custody(restricted)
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
        // No custody record, open arguments or not: Restricted, refused.
        for args in [
            serde_json::json!({ "data_class": "restricted" }),
            serde_json::json!({ "lr": 1 }),
        ] {
            let ctx = ExecCtx::new(td.path().join(format!("{name}-u"))).with_launch_target(target);
            assert!(execute_plan(asks(args), ctx).await.is_err());
            assert_eq!(ASKED.load(Ordering::SeqCst), before, "a stage ran");
        }
        // Recorded Open: it runs.
        let open =
            crate::custody::gate::testing::open_run(judge.clone(), td.path(), &format!("{name}-o"));
        let ctx = ExecCtx::new(td.path().join(format!("{name}-o")))
            .with_run_custody(open)
            .with_launch_target(target);
        assert!(may_leave(ctx, serde_json::json!({ "lr": 1 })).await);
    }
}

/// A node of a launch whose custody is Restricted was sent to a p2p peer:
/// placement asked only whether the tenant was restricted. An open launch
/// still dispatches, and one with no custody record does not.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_restricted_launch_custody_keeps_every_node_off_the_peers() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockDispatchPolicy, MockExecutionAdapter};
    use super::seeded::SeededDispatchable;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let run =
        |name: &str, custody: Option<blut_types::trust::DataClass>, args: serde_json::Value| {
            let mut ctx = ExecCtx::new(td.path().join(name));
            if let Some(class) = custody {
                let run = crate::custody::gate::testing::open_run(judge.clone(), td.path(), name);
                if class == blut_types::trust::DataClass::Restricted {
                    run.tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
                        .unwrap();
                }
                ctx = ctx.with_run_custody(run);
            }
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
        run(
            "open",
            Some(blut_types::trust::DataClass::Internal),
            open.clone()
        )
        .await,
        (42, 1)
    );
    assert_eq!(
        run(
            "restricted",
            Some(blut_types::trust::DataClass::Restricted),
            open.clone()
        )
        .await,
        (1000, 0)
    );
    // No custody given: no record, so Restricted, open arguments or not.
    assert_eq!(run("unrecorded-open", None, open).await, (1000, 0));
    assert_eq!(run("unrecorded-marked", None, marked).await, (1000, 0));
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

/// `{ path }`: a node whose argument names a file.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct PathArgs {
    path: String,
}

/// `() -> Counter`: 1 when its context lets it leave the machine, else 0.
struct ReadsPath;
#[async_trait]
impl Stage for ReadsPath {
    const NAME: &'static str = "custody_reads_path";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = PathArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &PathArgs,
    ) -> Result<Counter, StageError> {
        Ok(Counter {
            n: u32::from(ctx.may_leave_box()),
        })
    }
}
impl Compatible<LamuTrainerBackend> for ReadsPath {}

/// An Open job `id` under `root`, judged with nothing but `/srv/ward`
/// restricted, and recorded.
fn open_run(root: &Path, id: &str) -> Arc<crate::custody::gate::RunCustody> {
    let judge = crate::custody::gate::testing::RuleJudge::new();
    judge.restrict("/srv/ward");
    crate::custody::gate::testing::open_run(judge, root, id)
}

/// The causes the job `id` under `root` was tightened by.
fn tightened(root: &Path, id: &str) -> Vec<crate::custody::Cause> {
    crate::custody::record::read_log(&root.join(id))
        .unwrap()
        .into_iter()
        .filter_map(|entry| match entry {
            crate::custody::LogEntry::Tightened { cause, .. } => Some(cause),
            _ => None,
        })
        .collect()
}

/// The node-start gate, as the executor runs it: a node whose argument
/// was not judged at launch (the DAG optimizer or training-I/O admission
/// rewrote it) is judged as it starts. One that names a clinical record
/// tightens the Open job, and the node runs on under Restricted custody.
#[tokio::test(flavor = "current_thread")]
async fn the_executor_gates_each_node_as_it_starts() {
    let td = tempfile::tempdir().unwrap();
    let run = open_run(td.path(), "gated");
    let plan = |path: &str| {
        Plan::<(), LamuTrainerBackend>::new("custody_gated", serde_json::json!({}))
            .start(ReadsPath, PathArgs { path: path.into() })
            .finish()
            .into_compiled()
    };
    let leaves = |plan: CompiledPlan| async {
        let ctx = ExecCtx::new(td.path().join("gated")).with_run_custody(run.clone());
        let result = execute_plan(plan, ctx).await.unwrap();
        let out: Counter = result.final_output.unwrap().into_typed().unwrap();
        out.n == 1
    };
    assert!(leaves(plan("/srv/site/rec.edf")).await, "an open delta");
    assert!(run.is_open());
    assert!(!leaves(plan("/srv/ward/rec.edf")).await);
    assert!(!run.is_open());
    assert_eq!(
        tightened(td.path(), "gated"),
        [crate::custody::Cause::Node { node: "0".into() }]
    );
}

/// Spawns, on its first step, a sub-plan whose arguments name a clinical
/// record.
struct SpawnsClinical(AtomicBool);
impl crate::framework::control::ControlPolicy for SpawnsClinical {
    fn on_step(&self, _m: &StepMetrics) -> Control {
        if self.0.swap(true, Ordering::SeqCst) {
            return Control::Continue;
        }
        let subplan = Plan::<(), LamuTrainerBackend>::new(
            "spawned",
            serde_json::json!({ "data": "/srv/ward/rec.edf" }),
        )
        .start(
            ReadsPath,
            PathArgs {
                path: "/srv/site/x".into(),
            },
        )
        .finish()
        .into_compiled();
        Control::Spawn(Box::new(crate::framework::control::SpawnDelta::new(
            subplan,
            Some("clinical".into()),
        )))
    }
}

/// Spawn admission, as the executor runs it: a sub-plan an HPO or PBT
/// policy spawns at runtime is judged before it is injected, recorded as
/// `spawn-N`, and one that names a clinical record tightens the Open job.
#[tokio::test(flavor = "current_thread")]
async fn the_executor_admits_each_spawned_subplan() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let run = open_run(td.path(), "spawning");
    let ctx = ExecCtx::new(td.path().join("spawning"))
        .with_run_custody(run.clone())
        .with_control(Arc::new(SpawnsClinical(AtomicBool::new(false))));
    let plan = Plan::<(), LamuTrainerBackend>::new("custody_spawns", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(super::runtime_spawn::StepThenSleep, EmptyArgs)
        .finish()
        .into_compiled();
    tokio::time::timeout(crate::TEST_HANG_GUARD, execute_plan(plan, ctx))
        .await
        .expect("the run ends")
        .unwrap();
    assert!(!run.is_open());
    assert_eq!(
        tightened(td.path(), "spawning"),
        [crate::custody::Cause::Spawn { seq: 1 }]
    );
    assert_eq!(
        crate::custody::record::read_runtime_inputs(&td.path().join("spawning"))
            .unwrap()
            .len(),
        1,
        "spawn-1 is recorded"
    );
}

/// `{ path }` -> Counter: on its first attempt it points the symlink
/// `link` at `to` and fails; its retry returns 1 when its context lets it
/// leave the machine.
#[cfg(unix)]
struct RetargetsThenRetries {
    link: std::path::PathBuf,
    to: std::path::PathBuf,
}
#[cfg(unix)]
#[async_trait]
impl Stage for RetargetsThenRetries {
    const NAME: &'static str = "custody_retargets";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const RETRY: crate::framework::retry::RetryPolicy = crate::framework::retry::RetryPolicy {
        max_attempts: 2,
        backoff: crate::framework::retry::Backoff::None,
        retry_on: crate::framework::retry::RetryOn::AllErrors,
    };
    type Input = ();
    type Output = Counter;
    type Args = PathArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &PathArgs,
    ) -> Result<Counter, StageError> {
        if ctx.attempt == 1 {
            std::fs::remove_file(&self.link).unwrap();
            std::os::unix::fs::symlink(&self.to, &self.link).unwrap();
            return Err(StageError::Backend(anyhow::anyhow!(
                "the first attempt fails"
            )));
        }
        Ok(Counter {
            n: u32::from(ctx.may_leave_box()),
        })
    }
}
#[cfg(unix)]
impl Compatible<LamuTrainerBackend> for RetargetsThenRetries {}

/// Files `site/a.edf`, `site/b.edf` and `ward/c.edf` under `root`
/// (canonical), and the symlink `data.edf` to `site/a.edf`.
#[cfg(unix)]
fn retarget_fixture(
    root: &Path,
) -> (
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let root = root.canonicalize().unwrap();
    for (dir, file, bytes) in [
        ("site", "a.edf", "site a"),
        ("site", "b.edf", "site b"),
        ("ward", "c.edf", "ward c"),
    ] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
        std::fs::write(root.join(dir).join(file), bytes).unwrap();
    }
    let link = root.join("data.edf");
    std::os::unix::fs::symlink(root.join("site/a.edf"), &link).unwrap();
    (
        link,
        root.join("site/b.edf"),
        root.join("ward/c.edf"),
        root.join("ward"),
    )
}

#[cfg(unix)]
fn retargets(link: &Path, to: &Path) -> CompiledPlan {
    Plan::<(), LamuTrainerBackend>::new("custody_retargets", serde_json::json!({}))
        .start(
            RetargetsThenRetries {
                link: link.to_path_buf(),
                to: to.to_path_buf(),
            },
            PathArgs {
                path: link.display().to_string(),
            },
        )
        .finish()
        .into_compiled()
}

/// Launch-review leak: the node-start gate ran once, as the node's task
/// began: before its cache lookup, its admission, the pause gate, a host's
/// hold and every retry's wait. A read retargeted meanwhile (here, between
/// two attempts) started Open. The gate runs again just before each
/// attempt starts, and the retargeted read tightens the job.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn the_node_gate_runs_again_as_each_attempt_starts() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let (link, _, ward_file, ward) = retarget_fixture(td.path());
    let judge = crate::custody::gate::testing::RuleJudge::new();
    judge.restrict(ward.display().to_string());
    let run = crate::custody::gate::testing::open_run(judge, td.path(), "retargeted");
    let ctx = ExecCtx::new(td.path().join("retargeted")).with_run_custody(run.clone());
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        execute_plan(retargets(&link, &ward_file), ctx),
    )
    .await
    .expect("the run ends")
    .unwrap();
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(out.n, 0, "the retry ran Restricted");
    assert!(!run.is_open());
    assert_eq!(
        tightened(td.path(), "retargeted"),
        [crate::custody::Cause::Node { node: "0".into() }]
    );
}

/// The key a run's node 0 was cached under, by its `cache-proof.json`.
#[cfg(unix)]
fn proven_key(job_dir: &Path) -> String {
    let stages = job_dir.join("stages");
    let stage = std::fs::read_dir(&stages)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("0-"))
        })
        .unwrap();
    let proof: serde_json::Value =
        serde_json::from_slice(&std::fs::read(stage.join("cache-proof.json")).unwrap()).unwrap();
    proof["key"].to_string()
}

/// Launch-review gap: a node's cache key was salted with the reads its
/// gate saw as its task began, so an attempt that started on other reads
/// (a symlink retargeted before the retry) was cached under the key of
/// reads it never made. The key follows the gate that runs as the attempt
/// starts: a run whose read moved to `b` keys as one that read `b` from
/// the start.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn the_cache_key_covers_the_reads_the_attempt_starts_with() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let (link, b, _, _) = retarget_fixture(td.path());
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let run_once = |id: &'static str| {
        let run = crate::custody::gate::testing::open_run(judge.clone(), td.path(), id);
        let ctx = ExecCtx::new(td.path().join(id)).with_run_custody(run.clone());
        let plan = retargets(&link, &b);
        async move {
            let result = tokio::time::timeout(crate::TEST_HANG_GUARD, execute_plan(plan, ctx))
                .await
                .expect("the run ends")
                .unwrap();
            let out: Counter = result.final_output.unwrap().into_typed().unwrap();
            assert_eq!(out.n, 1, "it stays Open");
            assert!(run.is_open());
        }
    };
    // Moved from `a` to `b` before its retry.
    run_once("moved").await;
    // On `b` from the start.
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&b, &link).unwrap();
    run_once("on-b").await;
    assert_eq!(
        proven_key(&td.path().join("moved")),
        proven_key(&td.path().join("on-b"))
    );
}

/// How many times [`CountsRuns`] ran.
static RAN: AtomicU32 = AtomicU32::new(0);

/// `{ path }` -> Counter: counts its runs.
struct CountsRuns;
#[async_trait]
impl Stage for CountsRuns {
    const NAME: &'static str = "custody_counts_runs";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = PathArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &PathArgs,
    ) -> Result<Counter, StageError> {
        RAN.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: 1 })
    }
}
impl Compatible<LamuTrainerBackend> for CountsRuns {}

/// AL-L9: under `--launcher slurm` or `ray` every node is submitted to the
/// cluster, though it is placed "here", and only a node placed on another
/// host was held back when its job's custody tightened: a node whose own
/// gate restricted the job was submitted all the same. A launcher that runs
/// the plan off this machine sends no node of a job that is no longer Open.
#[tokio::test(flavor = "current_thread")]
async fn an_off_box_launcher_sends_no_node_of_a_job_that_tightened() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let plan = |path: &str| {
        Plan::<(), LamuTrainerBackend>::new("custody_off_box", serde_json::json!({}))
            .start(CountsRuns, PathArgs { path: path.into() })
            .finish()
            .into_compiled()
    };
    for target in [LaunchTarget::Slurm, LaunchTarget::Ray] {
        let name = target.as_str();
        let id = format!("{name}-tightens");
        let run = open_run(td.path(), &id);
        let ctx = ExecCtx::new(td.path().join(&id))
            .with_run_custody(run.clone())
            .with_launch_target(target);
        let before = RAN.load(Ordering::SeqCst);
        let error = execute_plan(plan("/srv/ward/rec.edf"), ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(!run.is_open(), "its gate tightened it");
        assert_eq!(
            RAN.load(Ordering::SeqCst),
            before,
            "{name}: the node was sent"
        );
        assert!(
            error.contains(&format!("--launcher {name} runs it off this machine"))
                && error.contains("no longer Open"),
            "{error}"
        );
        // An Open node still goes.
        let id = format!("{name}-open");
        let run = open_run(td.path(), &id);
        let ctx = ExecCtx::new(td.path().join(&id))
            .with_run_custody(run.clone())
            .with_launch_target(target);
        execute_plan(plan("/srv/site/rec.edf"), ctx).await.unwrap();
        assert_eq!(RAN.load(Ordering::SeqCst), before + 1);
        assert!(run.is_open());
    }
}

/// A dispatch policy that takes the seeded test stage, and as it is first
/// asked to place a node, tightens the run (as another node's gate, a spawn
/// or a sweep would while the node waits to start).
#[cfg(feature = "p2p")]
struct TightensAsItPlaces {
    run: Arc<crate::custody::gate::RunCustody>,
    asked: AtomicU32,
}

#[cfg(feature = "p2p")]
impl crate::p2p::dispatch::DispatchPolicy for TightensAsItPlaces {
    fn is_dispatchable(&self, stage_name: &str) -> bool {
        stage_name == "seeded_dispatchable"
    }
    fn classify_stage(
        &self,
        _stage_name: &str,
        _args: &serde_json::Value,
    ) -> crate::p2p::trust::DataClass {
        crate::p2p::trust::DataClass::Public
    }
    fn select_peer(
        &self,
        _stage_name: &str,
        _resources: &crate::p2p::task::ResourceRequest,
        _data_class: crate::p2p::trust::DataClass,
        _peers: &[crate::p2p::peer::PeerInfo],
    ) -> Option<crate::p2p::peer::PeerId> {
        unimplemented!("not exercised by the executor dispatch path")
    }
    fn verify_result(
        &self,
        _result: &crate::p2p::task::TaskResult,
        _expected: Option<crate::framework::ArtifactContentId>,
        _peer_pubkey: &ed25519_dalek::VerifyingKey,
    ) -> crate::p2p::dispatch::DispatchVerdict {
        unimplemented!("not exercised by the executor dispatch path")
    }
    fn remote_class(
        &self,
        stage: &dyn crate::framework::stage::StageDyn,
        args: &serde_json::Value,
    ) -> Option<crate::p2p::trust::DataClass> {
        if self.asked.fetch_add(1, Ordering::SeqCst) == 0 {
            self.run
                .tighten(
                    crate::custody::Cause::Node {
                        node: "other".into(),
                    },
                    Vec::new(),
                )
                .unwrap();
        }
        stage
            .placement_erased(args)
            .remote_class()
            .map(crate::p2p::trust::DataClass::from)
    }
}

/// AL-L3: a node was placed on a peer while its job was Open, and the job
/// tightened while the node waited to start (another node's gate, a spawn, a
/// sweep): the node was sent all the same, since placement was not asked
/// again. The node-start gate places it again when the job no longer runs
/// Open, and a tightened job's node runs here.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_node_placed_off_box_is_placed_again_when_its_job_tightens_before_it_starts() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockExecutionAdapter};
    use super::seeded::SeededDispatchable;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let run = open_run(td.path(), "placed");
    let submits = Arc::new(AtomicU32::new(0));
    let ctx = ExecCtx::new(td.path().join("placed"))
        .with_run_custody(run.clone())
        .with_execution_adapter(
            Arc::new(TightensAsItPlaces {
                run: run.clone(),
                asked: AtomicU32::new(0),
            }),
            Arc::new(MockExecutionAdapter {
                outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
                submit_count: submits.clone(),
            }),
        );
    let plan = Plan::<(), LamuTrainerBackend>::new("custody_placed", serde_json::json!({}))
        .start(SeededDispatchable, EmptyArgs)
        .finish()
        .into_compiled();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, execute_plan(plan, ctx))
        .await
        .expect("the run ends")
        .unwrap();
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert!(!run.is_open(), "the job tightened as the node was placed");
    assert_eq!(submits.load(Ordering::SeqCst), 0, "the node was sent");
    assert_eq!(out.n, 1000, "the node ran here");
}

/// What [`RestrictsWhileItWaits`] saw: whether the request carried the
/// job's custody, and whether it could leave once the restriction
/// committed.
#[cfg(feature = "p2p")]
#[derive(Default)]
struct Waited {
    carried: std::sync::atomic::AtomicBool,
    left: std::sync::atomic::AtomicBool,
}

/// An adapter that waits for a peer while a registry restriction of what
/// the job reads commits (the epoch moves; the job's log has no word of
/// it), then asks the request whether it may still leave, as the mesh and
/// cloud adapters do right before each send. It sends nothing it may not.
#[cfg(feature = "p2p")]
struct RestrictsWhileItWaits {
    judge: Arc<crate::custody::gate::testing::RuleJudge>,
    sends: super::lifecycle::MockExecutionAdapter,
    waited: Arc<Waited>,
}

#[cfg(feature = "p2p")]
#[async_trait]
impl crate::framework::execution::ExecutionAdapter for RestrictsWhileItWaits {
    fn mode(&self) -> crate::framework::execution::ExecutionMode {
        crate::framework::execution::ExecutionMode::P2p
    }

    async fn submit(
        &self,
        request: crate::framework::execution::ExecutionRequest,
    ) -> Result<
        Box<dyn crate::framework::execution::ExecutionHandle>,
        crate::framework::execution::ExecutionFailure,
    > {
        self.waited
            .carried
            .store(request.leave_check.is_some(), Ordering::SeqCst);
        self.judge.restrict("/srv/site");
        self.judge.bump_epoch();
        let left = request.may_leave_now();
        self.waited.left.store(left, Ordering::SeqCst);
        if !left {
            return Err(crate::framework::execution::ExecutionFailure::custody(
                "the job's custody no longer lets it leave",
            ));
        }
        self.sends.submit(request).await
    }
}

/// LAUNCH-1: under `--launcher p2p` a node placed on a peer while its job
/// was Open waited for a busy peer for up to an hour, and nothing on that
/// path asked the job's custody again: a restriction that committed
/// meanwhile (a registry write the job's log never saw) was sent all the
/// same. The request carries the job's custody, the adapter asks it right
/// before it sends, it settles the restriction epoch (the job is revoked),
/// and the node is placed again and runs here.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_node_whose_job_is_restricted_while_it_waits_for_a_peer_runs_here() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockExecutionAdapter};
    use super::seeded::SeededDispatchable;
    let td = tempfile::tempdir().unwrap();
    let _stores = Stores::under(td.path());
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let mut inputs = crate::custody::LaunchInputs::default();
    inputs.push(
        crate::custody::Origin::LaunchOptions,
        serde_json::json!({ "data": "/srv/site/rec.edf" }),
    );
    let judged = crate::custody::gate::JudgedLaunch::judge_by(
        judge.clone(),
        "waited",
        &td.path().join("waited"),
        &crate::tenant::Tenant::default(),
        inputs,
        None,
        &[],
    );
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let run = judged.run_custody();
    assert!(run.is_open());
    let submits = Arc::new(AtomicU32::new(0));
    let waited = Arc::new(Waited::default());
    let ctx = ExecCtx::new(td.path().join("waited"))
        .with_run_custody(run.clone())
        .with_launch_target(crate::config::launcher::LaunchTarget::P2P)
        .with_execution_adapter(
            Arc::new(super::lifecycle::MockDispatchPolicy {
                dispatchable: "seeded_dispatchable",
            }),
            Arc::new(RestrictsWhileItWaits {
                judge: judge.clone(),
                sends: MockExecutionAdapter {
                    outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
                    submit_count: submits.clone(),
                },
                waited: waited.clone(),
            }),
        );
    let plan = Plan::<(), LamuTrainerBackend>::new("custody_waited", serde_json::json!({}))
        .start(SeededDispatchable, EmptyArgs)
        .finish()
        .into_compiled();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, execute_plan(plan, ctx))
        .await
        .expect("the run ends")
        .unwrap();
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert!(
        waited.carried.load(Ordering::SeqCst),
        "the request carried the job's custody"
    );
    assert!(
        !waited.left.load(Ordering::SeqCst),
        "it could not leave once restricted"
    );
    assert_eq!(submits.load(Ordering::SeqCst), 0, "nothing was sent");
    assert!(!run.is_open(), "the job was revoked");
    assert!(
        crate::custody::record::read_log(&td.path().join("waited"))
            .unwrap()
            .iter()
            .any(|entry| matches!(entry, crate::custody::LogEntry::Revoked { .. })),
        "the revocation is in the job's log"
    );
    assert_eq!(out.n, 1000, "the node ran here");
}

/// The run [`TightensThenWaits`] tightens as it runs.
static TIGHTENS: std::sync::Mutex<Option<Arc<crate::custody::gate::RunCustody>>> =
    std::sync::Mutex::new(None);
/// Whether [`TightensThenWaits`] saw its cancel.
static STOPPED: AtomicU32 = AtomicU32::new(0);

/// `{ path }` -> Counter: as it runs, another node's gate tightens its job
/// ([`TIGHTENS`]); then it runs on, as a cluster job would, until cancelled
/// (or a bound passes, and it finishes).
struct TightensThenWaits;
#[async_trait]
impl Stage for TightensThenWaits {
    const NAME: &'static str = "custody_tightens_then_waits";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = PathArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &PathArgs,
    ) -> Result<Counter, StageError> {
        let run = TIGHTENS.lock().unwrap().clone();
        if let Some(run) = run {
            run.tighten(
                crate::custody::Cause::Node {
                    node: "another".into(),
                },
                Vec::new(),
            )
            .unwrap();
        }
        tokio::select! {
            () = ctx.cancel.cancelled() => {
                STOPPED.fetch_add(1, Ordering::SeqCst);
                Err(StageError::Cancelled)
            }
            () = tokio::time::sleep(std::time::Duration::from_secs(20)) => Ok(Counter { n: 1 }),
        }
    }
}
impl Compatible<LamuTrainerBackend> for TightensThenWaits {}

/// L6: under `--launcher slurm` or `ray` a node's job was refused when it
/// was not Open as the node started, but a job that tightened (or was
/// revoked) while its node ran on the cluster was left running there; only
/// K8s withdrew it. A node of a launcher that runs the plan off this
/// machine is watched while it runs, and cancelled once its job may no
/// longer leave: the stage is told to stop (and a Slurm job of the node is
/// cancelled with it), and the node fails.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_off_box_node_is_withdrawn_when_its_job_tightens_while_it_runs() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    for target in [LaunchTarget::Slurm, LaunchTarget::Ray] {
        let name = target.as_str();
        let id = format!("{name}-withdrawn");
        let run = open_run(td.path(), &id);
        *TIGHTENS.lock().unwrap() = Some(run.clone());
        let stopped = STOPPED.load(Ordering::SeqCst);
        let plan = Plan::<(), LamuTrainerBackend>::new("custody_withdrawn", serde_json::json!({}))
            .start(
                TightensThenWaits,
                PathArgs {
                    path: "/srv/site/rec.edf".into(),
                },
            )
            .finish()
            .into_compiled();
        let ctx = ExecCtx::new(td.path().join(&id))
            .with_run_custody(run.clone())
            .with_launch_target(target);
        let started = std::time::Instant::now();
        let error = execute_plan(plan, ctx).await.unwrap_err().to_string();
        *TIGHTENS.lock().unwrap() = None;
        assert!(
            error.contains("no longer Open") && error.contains("withdrawn"),
            "{name}: {error}"
        );
        assert_eq!(
            STOPPED.load(Ordering::SeqCst),
            stopped + 1,
            "{name}: the stage was told to stop"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(15),
            "{name}: withdrawn while it ran"
        );
    }
}

/// A cloud job that runs until it is cancelled: submitting it tightens its
/// job (as another node's gate would while it waits on the queue), and its
/// cancel is recorded.
#[cfg(feature = "p2p")]
struct TightensOnTheQueue {
    mode: crate::framework::execution::ExecutionMode,
    run: Arc<crate::custody::gate::RunCustody>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "p2p")]
struct RunsUntilCancelled {
    snapshot: crate::framework::execution::ExecutionSnapshot,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "p2p")]
#[async_trait]
impl crate::framework::execution::ExecutionHandle for RunsUntilCancelled {
    async fn snapshot(
        &self,
    ) -> Result<
        crate::framework::execution::ExecutionSnapshot,
        crate::framework::execution::ExecutionFailure,
    > {
        Ok(self.snapshot.clone())
    }

    async fn cancel(&self) -> Result<(), crate::framework::execution::ExecutionFailure> {
        self.cancelled.store(true, Ordering::SeqCst);
        Ok(())
    }
}

#[cfg(feature = "p2p")]
#[async_trait]
impl crate::framework::execution::ExecutionAdapter for TightensOnTheQueue {
    fn mode(&self) -> crate::framework::execution::ExecutionMode {
        self.mode
    }

    async fn submit(
        &self,
        _request: crate::framework::execution::ExecutionRequest,
    ) -> Result<
        Box<dyn crate::framework::execution::ExecutionHandle>,
        crate::framework::execution::ExecutionFailure,
    > {
        self.run
            .tighten(
                crate::custody::Cause::Node {
                    node: "another".into(),
                },
                Vec::new(),
            )
            .unwrap();
        let lifecycle = crate::framework::execution::ExecutionLifecycle::new(self.mode);
        lifecycle
            .transition(
                crate::framework::execution::ExecutionPhase::Assigned,
                Some(crate::framework::execution::Assignment::new(
                    "off-box-worker",
                    1,
                )),
            )
            .unwrap();
        lifecycle
            .transition(crate::framework::execution::ExecutionPhase::Running, None)
            .unwrap();
        Ok(Box::new(RunsUntilCancelled {
            snapshot: lifecycle.snapshot(),
            cancelled: self.cancelled.clone(),
        }))
    }
}

/// Run one node an adapter of `mode` places off this machine under the
/// plan launcher `target`, while submitting it tightens its job; answers
/// the plan's error and whether the adapter's job was cancelled.
#[cfg(feature = "p2p")]
async fn withdrawn_placed(
    mode: crate::framework::execution::ExecutionMode,
    target: crate::config::launcher::LaunchTarget,
    id: &str,
) -> (String, bool) {
    use super::seeded::SeededDispatchable;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let run = open_run(td.path(), id);
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ctx = ExecCtx::new(td.path().join(id))
        .with_run_custody(run.clone())
        .with_launch_target(target)
        .with_execution_adapter(
            Arc::new(super::lifecycle::MockDispatchPolicy {
                dispatchable: "seeded_dispatchable",
            }),
            Arc::new(TightensOnTheQueue {
                mode,
                run: run.clone(),
                cancelled: cancelled.clone(),
            }),
        );
    let plan = Plan::<(), LamuTrainerBackend>::new("custody_withdrawn", serde_json::json!({}))
        .start(SeededDispatchable, EmptyArgs)
        .finish()
        .into_compiled();
    let error = tokio::time::timeout(std::time::Duration::from_secs(20), execute_plan(plan, ctx))
        .await
        .expect("withdrawn while it ran, not left to run")
        .unwrap_err()
        .to_string();
    assert!(!run.is_open(), "its job tightened");
    (error, cancelled.load(Ordering::SeqCst))
}

/// L6, placed: under `--launcher cloud` an adapter put the node on the queue
/// while its job was Open, and a job that tightened while the node ran
/// there was left running: only a node the stage itself sends off was
/// watched. A placed node is watched the same way: its job is cancelled on
/// the queue, and the node fails.
#[cfg(feature = "p2p")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cloud_placed_node_is_withdrawn_when_its_job_tightens_while_it_runs() {
    let (error, cancelled) = withdrawn_placed(
        crate::framework::execution::ExecutionMode::Cloud,
        crate::config::launcher::LaunchTarget::Cloud,
        "cloud-withdrawn",
    )
    .await;
    assert!(
        error.contains("its placement runs it off this machine") && error.contains("withdrawn"),
        "{error}"
    );
    assert!(cancelled, "the job was cancelled on the queue");
}

/// The watcher was chosen by the plan's launcher: a node a mesh peer took
/// while the plan's launcher is local ran on there after its job stopped
/// being Open. It is chosen by where the node runs: the peer's job is
/// cancelled and the node fails, withdrawn.
#[cfg(feature = "p2p")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_peer_placed_node_of_a_local_plan_is_withdrawn_when_its_job_tightens() {
    let (error, cancelled) = withdrawn_placed(
        crate::framework::execution::ExecutionMode::P2p,
        crate::config::launcher::LaunchTarget::Local,
        "p2p-withdrawn",
    )
    .await;
    assert!(
        error.contains("its placement runs it off this machine") && error.contains("withdrawn"),
        "{error}"
    );
    assert!(cancelled, "the peer's job was cancelled");
}
