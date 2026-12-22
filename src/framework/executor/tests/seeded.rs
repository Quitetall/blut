// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: seeded stages (`Determinism::Seeded`, `CompiledPlan::with_seed`).
//!
//! A seeded stage's output is a function of its input and the seed its plan is
//! bound to. The executor hands the stage that seed and folds it into the
//! stage's cache key, so two seeds are two cache entries, the same seed hits,
//! and the stages around it keep their keys.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;
use blut_types::semantics::{Determinism, Effect, Partiality, StageSemantics};

pub(super) static SEEDED_RUNS: AtomicU32 = AtomicU32::new(0);

/// `Counter -> Counter`: adds ten times its seed. Seeded.
pub(super) struct SeededDraw;
#[async_trait]
impl Stage for SeededDraw {
    const NAME: &'static str = "seeded_draw";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = true;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::new(
        Determinism::Seeded,
        Effect::Pure,
        Partiality::Atomic,
    ));
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        SEEDED_RUNS.fetch_add(1, Ordering::SeqCst);
        let seed = u32::try_from(ctx.seed.unwrap_or(0)).expect("test seeds are small");
        Ok(Counter {
            n: input.n + 10 * seed,
        })
    }
}
impl Compatible<LamuTrainerBackend> for SeededDraw {}

/// `make_one -> seeded_draw -> increment`, bound to `seed` when given.
fn seeded_plan(seed: Option<u64>) -> CompiledPlan {
    let plan = Plan::<(), LamuTrainerBackend>::new("seeded", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(SeededDraw, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    match seed {
        Some(seed) => plan.with_seed(seed),
        None => plan,
    }
}

fn reset_counts() {
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    SEEDED_RUNS.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
}

fn counts() -> (u32, u32, u32) {
    (
        MAKE_RUN_COUNT.load(Ordering::SeqCst),
        SEEDED_RUNS.load(Ordering::SeqCst),
        INC_RUN_COUNT.load(Ordering::SeqCst),
    )
}

/// Run `seeded_plan(seed)` in a fresh job dir on the shared `cache`: the
/// final counter, and the hits and misses.
async fn run_seeded(cache: &Arc<CacheHandle>, seed: Option<u64>) -> (u32, usize, usize) {
    let job = tempfile::tempdir().unwrap();
    let ctx = ExecCtx {
        cache: cache.clone(),
        ..ExecCtx::new(job.path().to_path_buf())
    };
    let result = SequentialExecutor::execute(seeded_plan(seed), ctx)
        .await
        .unwrap();
    let out: Counter = result.final_output.unwrap().into_typed().unwrap();
    (out.n, result.n_cache_hits, result.n_cache_misses)
}

#[tokio::test]
async fn two_seeds_are_two_cache_entries_and_the_same_seed_hits() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    reset_counts();
    let (td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();

    // Seed 1, cold: every node runs, and the stage saw its seed.
    let first = SequentialExecutor::execute(seeded_plan(Some(1)), ctx)
        .await
        .unwrap();
    let out: Counter = first.final_output.unwrap().into_typed().unwrap();
    assert_eq!(out.n, 1 + 10 + 1);
    assert_eq!(first.n_cache_misses, 3);
    assert_eq!(cache_entry_count(td.path()), 3);

    // Seed 1 again: served whole from the cache.
    assert_eq!(run_seeded(&cache, Some(1)).await, (12, 3, 0));
    assert_eq!(counts(), (1, 1, 1));

    // Seed 2: the seeded node is a second entry; its unseeded upstream keeps
    // its key and hits, and its downstream reruns on the new bytes.
    assert_eq!(run_seeded(&cache, Some(2)).await, (1 + 20 + 1, 1, 2));
    assert_eq!(counts(), (1, 2, 2));
    assert_eq!(cache_entry_count(td.path()), 5);

    // Both seeds now hit.
    assert_eq!(run_seeded(&cache, Some(2)).await, (22, 3, 0));
    assert_eq!(run_seeded(&cache, Some(1)).await, (12, 3, 0));
    assert_eq!(counts(), (1, 2, 2));
}

#[tokio::test]
async fn an_unbound_run_is_its_own_entry_with_no_seed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    reset_counts();
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();

    // No seed bound: the stage gets `None` and uses its own fixed seed (0).
    assert_eq!(run_seeded(&cache, None).await, (2, 0, 3));
    assert_eq!(run_seeded(&cache, None).await, (2, 3, 0));
    // Seed 0 bound explicitly is still a different key from no seed at all, so
    // the seeded node reruns; it makes the same bytes, so its downstream,
    // keyed on content, hits.
    assert_eq!(run_seeded(&cache, Some(0)).await, (2, 2, 1));
    assert_eq!(counts(), (1, 2, 1));
}

#[test]
fn with_seed_keys_only_seeded_nodes() {
    let unbound = seeded_plan(None);
    assert!(unbound.seeds().is_empty());
    let bound = seeded_plan(Some(5));
    assert_eq!(bound.seeds(), vec![(1, 5)], "only the seeded node is bound");

    let input = ContentHash::of_bytes(b"input");
    let key = |plan: &CompiledPlan, id: usize| node_cache_key(&plan.nodes[id], input);
    // An unbound seeded node keys exactly as a legacy node does.
    let seeded = &unbound.nodes[1];
    assert_eq!(
        key(&unbound, 1),
        CacheHandle::key_for_canon_bytes(
            seeded.stage.name(),
            seeded.stage.schema(),
            input,
            &seeded.canon_args,
            &node_code_sha(seeded.stage.as_ref()),
        )
    );
    // A bound seed changes the seeded node's key, per seed, and nothing else.
    assert_ne!(key(&bound, 1), key(&unbound, 1));
    assert_ne!(key(&bound, 1), key(&seeded_plan(Some(6)), 1));
    assert_eq!(key(&bound, 1), key(&seeded_plan(Some(5)), 1));
    assert_eq!(key(&bound, 0), key(&unbound, 0));
    assert_eq!(key(&bound, 2), key(&unbound, 2));
    // The bound seed is part of the execution identity too.
    assert_ne!(
        bound.execution_fingerprint(),
        unbound.execution_fingerprint()
    );
}

#[test]
fn with_seed_binds_seeded_nodes_inside_map_templates() {
    let unbound = seeded_plan(None);
    let mut plan = seeded_plan(None);
    plan.expansions.push(crate::framework::plan::MapExpansion {
        parent: 0,
        template: Arc::new(crate::framework::plan::CompiledTemplate {
            root: 0,
            nodes: vec![unbound.nodes[1].clone()],
            edges: vec![],
            elem_kind: Counter::KIND.into(),
        }),
        label: None,
        pipeline: false,
    });
    let plan = plan.with_seed(3);
    assert_eq!(plan.expansions[0].template.nodes[0].seed, Some(3));
}

/// The seed each [`SeededProbe`] run was handed, in run order.
static PROBE_SEEDS: std::sync::Mutex<Vec<Option<u64>>> = std::sync::Mutex::new(Vec::new());

fn probe_seeds() -> Vec<Option<u64>> {
    PROBE_SEEDS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}

/// `Counter -> Counter`: records the seed it was handed. Seeded.
struct SeededProbe;
#[async_trait]
impl Stage for SeededProbe {
    const NAME: &'static str = "seeded_probe";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = true;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::new(
        Determinism::Seeded,
        Effect::Pure,
        Partiality::Atomic,
    ));
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        PROBE_SEEDS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(ctx.seed);
        let seed = u32::try_from(ctx.seed.unwrap_or(0)).expect("test seeds are small");
        Ok(Counter {
            n: input.n + 10 * seed,
        })
    }
}
impl Compatible<LamuTrainerBackend> for SeededProbe {}

/// On the first step, spawns `spawn_marker -> seeded_probe`, a sub-plan
/// bound to `own_seed` when given and unbound otherwise, as a control policy
/// (HPO, PBT, TPE) builds its trials.
struct SpawnSeededOnce {
    fired: AtomicBool,
    own_seed: Option<u64>,
}
impl crate::framework::control::ControlPolicy for SpawnSeededOnce {
    fn on_step(&self, _m: &StepMetrics) -> Control {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Control::Continue;
        }
        let subplan = Plan::<(), LamuTrainerBackend>::new("seeded_trial", serde_json::json!({}))
            .start(super::runtime_spawn::SpawnMarker, EmptyArgs)
            .then(SeededProbe, EmptyArgs)
            .finish()
            .into_compiled();
        let subplan = match self.own_seed {
            Some(seed) => subplan.with_seed(seed),
            None => subplan,
        };
        Control::Spawn(Box::new(crate::framework::control::SpawnDelta::new(
            subplan,
            Some("seeded_trial".into()),
        )))
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct NonceArgs {
    nonce: u32,
}

/// Hands each [`StepEveryRun`] node a nonce no other run has.
static NONCE: AtomicU32 = AtomicU32::new(0);

/// `() -> Counter`: emits one step, then sleeps so the policy's spawn lands
/// while it runs (as `step_then_sleep` does). Its nonce gives each run its own
/// key, so it runs, and steps, on every run. Not seeded.
struct StepEveryRun;
#[async_trait]
impl Stage for StepEveryRun {
    const NAME: &'static str = "step_every_run";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = NonceArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &NonceArgs,
    ) -> Result<Counter, StageError> {
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": 0.5, "step": 1 }),
        });
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        Ok(Counter { n: 1 })
    }
}
impl Compatible<LamuTrainerBackend> for StepEveryRun {}

/// One `step_every_run` node, which is not seeded, bound to `seed` when
/// given, under a [`SpawnSeededOnce`] policy, in a fresh job dir on the
/// shared `cache`.
async fn run_spawning(cache: &Arc<CacheHandle>, seed: Option<u64>, own_seed: Option<u64>) {
    let job = tempfile::tempdir().unwrap();
    let ctx = ExecCtx {
        cache: cache.clone(),
        ..ExecCtx::new(job.path().to_path_buf())
    }
    .with_control(Arc::new(SpawnSeededOnce {
        fired: AtomicBool::new(false),
        own_seed,
    }));
    let nonce = NonceArgs {
        nonce: NONCE.fetch_add(1, Ordering::SeqCst),
    };
    let plan = Plan::<(), LamuTrainerBackend>::new("seeded_spawner", serde_json::json!({}))
        .start(StepEveryRun, nonce)
        .finish()
        .into_compiled();
    let plan = match seed {
        Some(seed) => plan.with_seed(seed),
        None => plan,
    };
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, ParallelExecutor::execute(plan, ctx))
        .await
        .expect("the spawning run ends")
        .expect("the spawning run succeeds");
    assert_eq!(result.n_stages, 3, "the policy spawned its two-node trial");
}

#[tokio::test]
async fn a_spawned_sub_plan_is_bound_to_its_runs_seed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    PROBE_SEEDS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();

    // The run is bound to 7 and has no seeded node of its own: the trial its
    // policy spawns unbound runs with 7.
    run_spawning(&cache, Some(7), None).await;
    assert_eq!(probe_seeds(), vec![Some(7)]);
    // Seed 8 on the same cache: the trial is its own entry, not seed 7's.
    run_spawning(&cache, Some(8), None).await;
    assert_eq!(probe_seeds(), vec![Some(7), Some(8)]);
    // Seed 8 again hits its entry.
    run_spawning(&cache, Some(8), None).await;
    assert_eq!(probe_seeds(), vec![Some(7), Some(8)]);
    // A trial the policy bound to a seed of its own keeps that seed.
    run_spawning(&cache, Some(8), Some(3)).await;
    assert_eq!(probe_seeds(), vec![Some(7), Some(8), Some(3)]);
    // An unbound run spawns an unbound trial, as before.
    run_spawning(&cache, None, None).await;
    assert_eq!(probe_seeds(), vec![Some(7), Some(8), Some(3), None]);
}

#[test]
fn the_runs_seed_is_part_of_its_identity_with_no_seeded_node() {
    let plan = || {
        Plan::<(), LamuTrainerBackend>::new("unseeded", serde_json::json!({}))
            .start(MakeOne, EmptyArgs)
            .then(Increment, EmptyArgs)
            .finish()
            .into_compiled()
    };
    let bound = plan().with_seed(7);
    assert!(bound.seeds().is_empty(), "no node takes the seed");
    assert_eq!(bound.seed, Some(7), "the run keeps it for what it spawns");
    // What it spawns depends on the seed, so the identity does too.
    assert_ne!(
        bound.execution_fingerprint(),
        plan().with_seed(8).execution_fingerprint()
    );
    assert_ne!(
        bound.execution_fingerprint(),
        plan().execution_fingerprint()
    );
    // Merged components (an HPO fan-out) bound to one seed are a run bound to
    // it; bound to different seeds, there is no one seed to hand down.
    let merged = |seeds: [Option<u64>; 2]| {
        let components = seeds
            .into_iter()
            .map(|seed| match seed {
                Some(seed) => plan().with_seed(seed),
                None => plan(),
            })
            .collect();
        CompiledPlan::from_components("hpo".into(), serde_json::json!({}), components)
            .0
            .seed
    };
    assert_eq!(merged([Some(7), Some(7)]), Some(7));
    assert_eq!(merged([Some(7), Some(8)]), None);
    assert_eq!(merged([Some(7), None]), None);
    assert_eq!(merged([None, None]), None);
}

/// Runs of [`NondeterministicDraw`].
static NONDET_RUNS: AtomicU32 = AtomicU32::new(0);

/// `Counter -> Counter`: adds ten times its seed, and declares itself
/// nondeterministic. A stage that declares `Seeded` with `DETERMINISTIC =
/// false` is bound like this in a release build, where nothing asserts the
/// two agree.
struct NondeterministicDraw;
#[async_trait]
impl Stage for NondeterministicDraw {
    const NAME: &'static str = "nondeterministic_draw";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        NONDET_RUNS.fetch_add(1, Ordering::SeqCst);
        let seed = u32::try_from(ctx.seed.unwrap_or(0)).expect("test seeds are small");
        Ok(Counter {
            n: input.n + 10 * seed,
        })
    }
}
impl Compatible<LamuTrainerBackend> for NondeterministicDraw {}

#[tokio::test]
async fn a_nondeterministic_node_passes_its_seed_downstream() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    NONDET_RUNS.store(0, Ordering::SeqCst);
    INC_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();
    let cache = ctx.cache.clone();
    let run = |seed: u64| {
        let cache = cache.clone();
        async move {
            let job = tempfile::tempdir().unwrap();
            let ctx = ExecCtx {
                cache,
                ..ExecCtx::new(job.path().to_path_buf())
            };
            let mut plan =
                Plan::<(), LamuTrainerBackend>::new("nondet_seeded", serde_json::json!({}))
                    .start(MakeOne, EmptyArgs)
                    .then(NondeterministicDraw, EmptyArgs)
                    .then(Increment, EmptyArgs)
                    .finish()
                    .into_compiled();
            plan.nodes[1].seed = Some(seed);
            let result = SequentialExecutor::execute(plan, ctx).await.unwrap();
            let out: Counter = result.final_output.unwrap().into_typed().unwrap();
            out.n
        }
    };
    assert_eq!(run(1).await, 1 + 10 + 1);
    // Seed 2: the draw reruns under its new key, and its downstream sees a
    // new input, not seed 1's, so it reruns on the new bytes.
    assert_eq!(run(2).await, 1 + 20 + 1);
    assert_eq!(NONDET_RUNS.load(Ordering::SeqCst), 2);
    assert_eq!(INC_RUN_COUNT.load(Ordering::SeqCst), 2);
}

/// `() -> Counter`: `1000 + seed`. Seeded, and declares that it may run on a
/// peer, so only its seed keeps it here.
#[cfg(feature = "p2p")]
pub(super) struct SeededDispatchable;
#[cfg(feature = "p2p")]
#[async_trait]
impl Stage for SeededDispatchable {
    const NAME: &'static str = "seeded_dispatchable";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = true;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::new(
        Determinism::Seeded,
        Effect::Pure,
        Partiality::Atomic,
    ));
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        let seed = u32::try_from(ctx.seed.unwrap_or(0)).expect("test seeds are small");
        Ok(Counter { n: 1000 + seed })
    }
    fn placement(&self, _args: &EmptyArgs) -> crate::framework::stage::StagePlacement {
        crate::framework::stage::StagePlacement::remote(
            crate::framework::execution::DataClassification::Public,
        )
    }
}
#[cfg(feature = "p2p")]
impl Compatible<LamuTrainerBackend> for SeededDispatchable {}

#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_bound_seed_keeps_a_node_off_the_peers() {
    use super::lifecycle::{CanonicalAdapterOutcome, MockDispatchPolicy, MockExecutionAdapter};
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let run = |seed: Option<u64>| async move {
        let (_td, base) = fresh_ctx();
        let submits = Arc::new(AtomicU32::new(0));
        let ctx = base.with_execution_adapter(
            Arc::new(MockDispatchPolicy {
                dispatchable: "seeded_dispatchable",
            }),
            Arc::new(MockExecutionAdapter {
                outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
                submit_count: submits.clone(),
            }),
        );
        let plan = Plan::<(), LamuTrainerBackend>::new("seeded_p2p", serde_json::json!({}))
            .start(SeededDispatchable, EmptyArgs)
            .finish()
            .into_compiled();
        let plan = match seed {
            Some(seed) => plan.with_seed(seed),
            None => plan,
        };
        let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
        let out: Counter = result.final_output.unwrap().into_typed().unwrap();
        (out.n, submits.load(Ordering::SeqCst))
    };
    // Unbound, the peer takes it; bound, it runs here with its seed.
    assert_eq!(run(None).await, (42, 1));
    assert_eq!(run(Some(4)).await, (1004, 0));
}

/// A `seeded_dispatchable` plan bound to `seed` under a mock peer adapter,
/// launched with `launch`, under `target`: the result and how many requests
/// reached the adapter.
#[cfg(feature = "p2p")]
async fn run_dispatchable(
    seed: u64,
    launch: Option<blut_types::admission::NodeLaunch>,
    target: crate::config::launcher::LaunchTarget,
) -> (Result<PlanResult, PlanError>, u32) {
    use super::lifecycle::{CanonicalAdapterOutcome, MockDispatchPolicy, MockExecutionAdapter};
    let (_td, base) = fresh_ctx();
    let submits = Arc::new(AtomicU32::new(0));
    let ctx = base.with_launch_target(target).with_execution_adapter(
        Arc::new(MockDispatchPolicy {
            dispatchable: "seeded_dispatchable",
        }),
        Arc::new(MockExecutionAdapter {
            outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
            submit_count: submits.clone(),
        }),
    );
    let mut plan = Plan::<(), LamuTrainerBackend>::new("seeded_placed", serde_json::json!({}))
        .start(SeededDispatchable, EmptyArgs)
        .finish()
        .into_compiled()
        .with_seed(seed);
    plan.nodes[0].control.launch = launch;
    let result = ParallelExecutor::execute(plan, ctx).await;
    (result, submits.load(Ordering::SeqCst))
}

/// `launch = "p2p"` asks for a peer, and no peer may take a seeded node, so
/// the node fails: it is neither sent without its seed nor run here.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn launch_p2p_fails_a_seeded_node() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (result, submits) = run_dispatchable(
        4,
        Some(blut_types::admission::NodeLaunch::P2p),
        crate::config::launcher::LaunchTarget::Local,
    )
    .await;
    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "seeded_dispatchable");
            assert!(
                source.to_string().contains("no p2p peer can take it"),
                "{source}"
            );
        }
        other => panic!("launch p2p must fail a seeded node: {other:?}"),
    }
    assert_eq!(submits, 0, "nothing was sent to a peer");
}

/// `--launcher cloud` promises the stages run on the workers, and no worker
/// may take a seeded node, so the node fails, naming its seed: it is neither
/// sent without its seed nor run here.
#[cfg(feature = "cloud")]
#[tokio::test]
async fn launcher_cloud_fails_a_seeded_node() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (result, submits) =
        run_dispatchable(4, None, crate::config::launcher::LaunchTarget::Cloud).await;
    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "seeded_dispatchable");
            let source = source.to_string();
            assert!(
                source.contains("--launcher cloud cannot place stage 'seeded_dispatchable'")
                    && source.contains(SEEDED_STAYS_LOCAL),
                "{source}"
            );
        }
        other => panic!("--launcher cloud must fail a seeded node: {other:?}"),
    }
    assert_eq!(submits, 0, "nothing was sent to a worker");
}
