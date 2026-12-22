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
