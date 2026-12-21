// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: #4 runtime Spawn (PBT/TPE).

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ── #4 runtime Spawn (PBT/TPE) ──────────────────────────────────────
pub(super) static SPAWN_MARKER_RAN: AtomicU32 = AtomicU32::new(0);
pub(super) static SPAWN_CHILD_RAN: AtomicU32 = AtomicU32::new(0);
pub(super) static OVERSIZED_SPAWN_RAN: AtomicU32 = AtomicU32::new(0);

/// A spawned sub-plan ROOT (Input = ()): increments a counter so a test can
/// prove an injected node actually executed.
pub(super) struct SpawnMarker;
#[async_trait]
impl Stage for SpawnMarker {
    const NAME: &'static str = "spawn_marker";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        SPAWN_MARKER_RAN.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: 7 })
    }
}
impl Compatible<LamuTrainerBackend> for SpawnMarker {}

/// A runtime suggestion larger than the whole-job reservation. It must be
/// rejected before injection; semaphore clamping is not memory containment.
pub(super) struct OversizedSpawn;
#[async_trait]
impl Stage for OversizedSpawn {
    const NAME: &'static str = "oversized_spawn";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const MEMORY_GIB: u32 = 8;
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        OVERSIZED_SPAWN_RAN.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: 8 })
    }
}
impl Compatible<LamuTrainerBackend> for OversizedSpawn {}

/// A spawned sub-plan CHILD (depends on the root) — proves intra-delta edges
/// + the successor-decrement path work for injected nodes.
pub(super) struct SpawnChild;
#[async_trait]
impl Stage for SpawnChild {
    const NAME: &'static str = "spawn_child";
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
        SPAWN_CHILD_RAN.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for SpawnChild {}

/// Emits ONE benign step then sleeps briefly before completing — stays
/// in-flight long enough for the coordinator's watcher to read the step
/// (and the policy to queue its Spawn) before this node joins.
pub(super) struct StepThenSleep;
#[async_trait]
impl Stage for StepThenSleep {
    const NAME: &'static str = "step_then_sleep";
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
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": 0.5, "step": 1 }),
        });
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for StepThenSleep {}

/// Emits N benign steps (each followed by a short sleep) then completes —
/// drives a spawn-every-step policy for the bounded-termination test.
pub(super) struct MultiStepEmitter {
    pub(super) steps: u32,
}
#[async_trait]
impl Stage for MultiStepEmitter {
    const NAME: &'static str = "multi_step_emitter";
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
        for s in 0..self.steps {
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: Self::NAME.to_string(),
                update: serde_json::json!({ "loss": 0.5, "step": s }),
            });
            tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        }
        Ok(Counter { n: input.n })
    }
}
impl Compatible<LamuTrainerBackend> for MultiStepEmitter {}

/// Builds a fresh single- or two-node sub-plan to inject. Kept here so both
/// policies share one compile path.
pub(super) fn spawn_subplan(two_node: bool) -> CompiledPlan {
    let p = Plan::<(), LamuTrainerBackend>::new("spawned", serde_json::json!({}))
        .start(SpawnMarker, EmptyArgs);
    if two_node {
        p.then(SpawnChild, EmptyArgs).finish().into_compiled()
    } else {
        p.finish().into_compiled()
    }
}

/// Spawns a two-node sub-plan on the FIRST step, then never again.
pub(super) struct SpawnOnce {
    pub(super) fired: std::sync::atomic::AtomicBool,
}
impl crate::framework::control::ControlPolicy for SpawnOnce {
    fn on_step(&self, _m: &StepMetrics) -> Control {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Control::Continue;
        }
        Control::Spawn(Box::new(crate::framework::control::SpawnDelta::new(
            spawn_subplan(true),
            Some("child".into()),
        )))
    }
}

/// Spawns a single-node sub-plan on EVERY step — drives the bounded
/// termination test (spawned nodes emit no steps, so it converges).
pub(super) struct SpawnEveryStep;
impl crate::framework::control::ControlPolicy for SpawnEveryStep {
    fn on_step(&self, _m: &StepMetrics) -> Control {
        Control::Spawn(Box::new(crate::framework::control::SpawnDelta::new(
            spawn_subplan(false),
            None,
        )))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(super) struct ConditionalDecisionArgs {
    pub(super) value: bool,
}

pub(super) static SPARE_SELECTOR_STARTED: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(0);
pub(super) static SPARE_SELECTOR_RELEASE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(0);
pub(super) static SPARE_ORDINARY_STARTED: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(0);
pub(super) static SPARE_ORDINARY_RELEASE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(0);
pub(super) static SPARE_SPECULATION_STARTED: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(0);

pub(super) struct HeldSpareDecision;

#[async_trait]
impl Stage for HeldSpareDecision {
    const NAME: &'static str = "held_spare_decision";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = BranchDecision;
    type Args = ConditionalDecisionArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &ConditionalDecisionArgs,
    ) -> Result<BranchDecision, StageError> {
        SPARE_SELECTOR_STARTED.add_permits(1);
        tokio::select! {
            permit = SPARE_SELECTOR_RELEASE.acquire() => {
                permit.expect("spare selector release open").forget();
            }
            _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
        }
        Ok(BranchDecision { value: args.value })
    }
}
impl Compatible<LamuTrainerBackend> for HeldSpareDecision {}

pub(super) struct HeldOrdinarySibling;

#[async_trait]
impl Stage for HeldOrdinarySibling {
    const NAME: &'static str = "held_ordinary_sibling";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Network];
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        SPARE_ORDINARY_STARTED.add_permits(1);
        tokio::select! {
            permit = SPARE_ORDINARY_RELEASE.acquire() => {
                permit.expect("spare ordinary release open").forget();
            }
            _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
        }
        Ok(input)
    }
}
impl Compatible<LamuTrainerBackend> for HeldOrdinarySibling {}

pub(super) struct SpareSpeculationTarget;

#[async_trait]
impl Stage for SpareSpeculationTarget {
    const NAME: &'static str = "spare_speculation_target";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Network];
    const SPECULATION_SAFE: bool = true;
    type Input = Counter;
    type Output = Counter;
    type Args = EmptyArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        mut input: Counter,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        if ctx
            .job_dir
            .parent()
            .and_then(std::path::Path::file_name)
            .is_some_and(|name| name == ".speculation")
        {
            SPARE_SPECULATION_STARTED.add_permits(1);
        }
        input.n += 1;
        Ok(input)
    }
}
impl Compatible<LamuTrainerBackend> for SpareSpeculationTarget {}

pub(super) fn spare_speculation_plan() -> CompiledPlan {
    let selector = Plan::<(), LamuTrainerBackend>::new("selector", serde_json::json!({}))
        .start(HeldSpareDecision, ConditionalDecisionArgs { value: true })
        .finish()
        .into_compiled();
    let data = Plan::<(), LamuTrainerBackend>::new("data", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .fork(
            SpareSpeculationTarget,
            EmptyArgs,
            HeldOrdinarySibling,
            EmptyArgs,
        )
        .finish()
        .into_compiled();
    let (mut plan, offsets) = CompiledPlan::from_components(
        "spare-after-ordinary".into(),
        serde_json::Value::Null,
        vec![selector, data],
    );
    let target = offsets[1] + 1;
    let mut overrides = vec![ExecutionOverrides::default(); plan.exec_view().nodes.len()];
    overrides[target as usize].pure = true;
    plan.apply_execution_overrides(&overrides);
    plan.with_condition_gates(vec![CompiledConditionGate {
        condition: offsets[0],
        target,
        when: true,
    }])
    .expect("attach spare-capacity condition gate")
}

#[tokio::test]
async fn speculation_uses_slot_left_after_ordinary_ready_work_is_offered() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let plan = spare_speculation_plan();

    let (_td, mut ctx) = fresh_ctx();
    ctx.max_in_flight = 3;
    ctx.dag_optimizer = Some(crate::framework::dag_opt::DagOptimizer {
        speculative_execution: true,
        ..crate::framework::dag_opt::DagOptimizer::new()
    });
    let handle = tokio::spawn(ParallelExecutor::execute(plan, ctx));
    SPARE_SELECTOR_STARTED
        .acquire()
        .await
        .expect("selector started")
        .forget();
    SPARE_ORDINARY_STARTED
        .acquire()
        .await
        .expect("ordinary sibling started")
        .forget();
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        SPARE_SPECULATION_STARTED.acquire(),
    )
    .await
    .expect("spare slot must start speculation in the same scheduler turn")
    .expect("speculation signal open")
    .forget();

    SPARE_SELECTOR_RELEASE.add_permits(1);
    SPARE_ORDINARY_RELEASE.add_permits(1);
    handle
        .await
        .expect("spare-capacity executor task")
        .expect("spare-capacity plan succeeds");
}

#[tokio::test(flavor = "current_thread")]
async fn speculation_cannot_take_an_ordinary_tasks_only_resource_permit() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let plan = spare_speculation_plan();

    let (_td, mut ctx) = fresh_ctx();
    ctx = ctx.with_resource_limit(Resource::Network, 1);
    ctx.max_in_flight = 3;
    ctx.bypass_cache = true;
    ctx.dag_optimizer = Some(crate::framework::dag_opt::DagOptimizer {
        speculative_execution: true,
        ..crate::framework::dag_opt::DagOptimizer::new()
    });
    let handle = tokio::spawn(ParallelExecutor::execute(plan, ctx));
    SPARE_SELECTOR_STARTED
        .acquire()
        .await
        .expect("selector started")
        .forget();

    tokio::select! {
        ordinary = SPARE_ORDINARY_STARTED.acquire() => {
            ordinary.expect("ordinary signal open").forget();
        }
        speculation = SPARE_SPECULATION_STARTED.acquire() => {
            speculation.expect("speculation signal open").forget();
            panic!("speculation took the only network permit before offered ordinary work");
        }
    }

    assert!(
        SPARE_SPECULATION_STARTED.try_acquire().is_err(),
        "the only permit is not spare while the ordinary sibling holds it"
    );
    SPARE_ORDINARY_RELEASE.add_permits(1);
    SPARE_SELECTOR_RELEASE.add_permits(1);
    handle
        .await
        .expect("ordinary-first executor task")
        .expect("ordinary-first plan succeeds");
    assert!(
        SPARE_SPECULATION_STARTED.try_acquire().is_err(),
        "a capacity decline must fall back to ordinary execution, not retry speculation"
    );
}

/// A load-bearing boolean selector that emits one step so the runtime control
/// watcher can append a disconnected sub-plan before the selector completes.
pub(super) struct ConditionalStepDecision;
#[async_trait]
impl Stage for ConditionalStepDecision {
    const NAME: &'static str = "conditional_step_decision";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = BranchDecision;
    type Args = ConditionalDecisionArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &ConditionalDecisionArgs,
    ) -> Result<BranchDecision, StageError> {
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "loss": 0.5, "step": 1 }),
        });
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        Ok(BranchDecision { value: args.value })
    }
}
impl Compatible<LamuTrainerBackend> for ConditionalStepDecision {}

pub(super) fn conditional_selector(value: bool) -> CompiledPlan {
    Plan::<(), LamuTrainerBackend>::new("selector", serde_json::json!({}))
        .start(ConditionalStepDecision, ConditionalDecisionArgs { value })
        .finish()
        .into_compiled()
}

pub(super) fn conditional_spawn_parent(decision: bool) -> CompiledPlan {
    let data_path = Plan::<(), LamuTrainerBackend>::new("data", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(Increment, EmptyArgs)
        .finish()
        .into_compiled();
    let (plan, offsets) = CompiledPlan::from_components(
        "conditional_spawn_parent".into(),
        serde_json::json!({}),
        vec![conditional_selector(decision), data_path],
    );
    plan.with_condition_gates(vec![CompiledConditionGate {
        condition: offsets[0],
        target: offsets[1] + 1,
        when: true,
    }])
    .expect("selector and data terminal form an acyclic condition gate")
}

pub(super) fn conditional_advisory_parent() -> CompiledPlan {
    let data_path = Plan::<(), LamuTrainerBackend>::new("data", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(AdvisoryGate, EmptyArgs)
        .finish()
        .into_compiled();
    let (plan, offsets) = CompiledPlan::from_components(
        "conditional_advisory_parent".into(),
        serde_json::json!({}),
        vec![conditional_selector(true), data_path],
    );
    plan.with_condition_gates(vec![CompiledConditionGate {
        condition: offsets[0],
        target: offsets[1] + 1,
        when: true,
    }])
    .expect("selector and advisory terminal form an acyclic condition gate")
}

#[tokio::test]
async fn conditional_runtime_spawn_cannot_replace_original_terminal() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());

    for decision in [true, false] {
        MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
        INC_RUN_COUNT.store(0, Ordering::SeqCst);
        SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
        SPAWN_CHILD_RAN.store(0, Ordering::SeqCst);
        let (_td, base) = fresh_ctx();
        let ctx = base.with_control(std::sync::Arc::new(SpawnOnce {
            fired: std::sync::atomic::AtomicBool::new(false),
        }));

        let result = tokio::time::timeout(
            crate::TEST_HANG_GUARD,
            execute_plan(conditional_spawn_parent(decision), ctx),
        )
        .await
        .expect("conditional spawn run must terminate")
        .expect("a disconnected runtime spawn is not a plan failure");

        assert_eq!(
            SPAWN_MARKER_RAN.load(Ordering::SeqCst),
            1,
            "the spawned root must run for decision={decision}"
        );
        assert_eq!(
            SPAWN_CHILD_RAN.load(Ordering::SeqCst),
            1,
            "the spawned child must run for decision={decision}"
        );
        assert_eq!(result.n_stages, 5, "three static plus two spawned nodes");

        if decision {
            let output: Counter = result
                .final_output
                .expect("selected conditional terminal must produce output")
                .into_typed()
                .expect("conditional terminal output remains a Counter");
            assert_eq!(
                output.n, 2,
                "the appended spawn's Counter(7) must not replace the original terminal"
            );
        } else {
            assert!(
                result.final_output.is_none(),
                "a pruned original terminal stays output-less even after a spawn completes"
            );
        }
    }
}

#[tokio::test]
async fn conditional_advisory_failure_falls_back_to_data_ancestor() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, ctx) = fresh_ctx();

    let result = execute_plan(conditional_advisory_parent(), ctx)
        .await
        .expect("a selected advisory terminal remains non-fatal");

    assert_eq!(result.warnings.len(), 1);
    assert_eq!(result.warnings[0].stage, AdvisoryGate::NAME);
    let output: Counter = result
        .final_output
        .expect("advisory failure must preserve the latest data ancestor")
        .into_typed()
        .expect("fallback must not return the selector's BranchDecision");
    assert_eq!(output.n, 1);
}

pub(super) struct SpawnOversizedOnce {
    pub(super) fired: std::sync::atomic::AtomicBool,
}
impl crate::framework::control::ControlPolicy for SpawnOversizedOnce {
    fn on_step(&self, _m: &StepMetrics) -> Control {
        if self.fired.swap(true, Ordering::SeqCst) {
            return Control::Continue;
        }
        let subplan = Plan::<(), LamuTrainerBackend>::new("oversized", serde_json::json!({}))
            .start(OversizedSpawn, EmptyArgs)
            .finish()
            .into_compiled();
        Control::Spawn(Box::new(crate::framework::control::SpawnDelta::new(
            subplan,
            Some("oversized".into()),
        )))
    }
}

#[tokio::test]
async fn spawn_injects_subplan_and_runs_to_completion() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
    SPAWN_CHILD_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(SpawnOnce {
        fired: std::sync::atomic::AtomicBool::new(false),
    }));

    // MakeOne → StepThenSleep (emits a step → policy spawns SpawnMarker →
    // SpawnChild). The injected 2-node sub-plan must run to completion.
    let plan = Plan::<(), LamuTrainerBackend>::new("spawn_main", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(StepThenSleep, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("spawn run must terminate")
        .expect("a spawn is not a failure → Ok");

    assert_eq!(
        SPAWN_MARKER_RAN.load(Ordering::SeqCst),
        1,
        "injected root ran"
    );
    assert_eq!(
        SPAWN_CHILD_RAN.load(Ordering::SeqCst),
        1,
        "injected child ran"
    );
    // 2 base nodes + 2 spawned = 4 accounted (the in-test debug_assert in
    // execute() would have panicked on an accounting imbalance).
    assert_eq!(
        result.n_stages, 4,
        "order grew to include the spawned nodes"
    );
}

#[tokio::test]
async fn spawned_nodes_inherit_partition_cache_identity() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
    SPAWN_CHILD_RAN.store(0, Ordering::SeqCst);
    let td = tempfile::tempdir().unwrap();
    let shared_cache = std::sync::Arc::new(crate::framework::cache::CacheHandle::job_local(
        td.path().join("shared-cache"),
    ));

    for (job, corpus) in [("job-a", "a"), ("job-b", "b")] {
        let mut ctx = ExecCtx::new(td.path().join(job));
        ctx.cache = shared_cache.clone();
        let ctx = ctx.with_control(std::sync::Arc::new(SpawnOnce {
            fired: std::sync::atomic::AtomicBool::new(false),
        }));
        let partition = blut_types::partition::PartitionKey::new(vec![
            blut_types::partition::PartitionValue::new("corpus", corpus),
        ])
        .unwrap();
        let plan = Plan::<(), LamuTrainerBackend>::new("spawn_partitioned", serde_json::json!({}))
            .start(MakeOne, EmptyArgs)
            .then(StepThenSleep, EmptyArgs)
            .finish()
            .into_compiled()
            .with_partition(partition);
        ParallelExecutor::execute(plan, ctx).await.unwrap();
    }

    assert_eq!(
        SPAWN_MARKER_RAN.load(Ordering::SeqCst),
        2,
        "spawn roots from different partitions must not share cache entries"
    );
    assert_eq!(
        SPAWN_CHILD_RAN.load(Ordering::SeqCst),
        2,
        "spawn children from different partitions must not share cache entries"
    );
}

#[tokio::test]
async fn repeated_spawns_stay_bounded_and_terminate() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base.with_control(std::sync::Arc::new(SpawnEveryStep));

    // The emitter fires 4 steps; the policy spawns on each. Spawned nodes
    // emit NO steps, so the graph converges — the run MUST terminate, and
    // the spawn count is bounded by the steps actually observed.
    let plan = Plan::<(), LamuTrainerBackend>::new("spawn_many", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(MultiStepEmitter { steps: 4 }, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("repeated spawns must still terminate (no infinite loop)")
        .expect("spawns are not failures → Ok");

    // At least one spawn ran. (The injected single-node sub-plans share a
    // cache key, so duplicates cache-HIT rather than re-run — exactly once
    // executes its body; the rest are skipped. The point of THIS test is
    // termination + boundedness, not distinct execution — that is covered by
    // `spawn_injects_subplan_and_runs_to_completion`.)
    assert!(
        SPAWN_MARKER_RAN.load(Ordering::SeqCst) >= 1,
        "at least one spawn ran"
    );
    // Bounded: 2 base nodes + at most one injected per observed step (≤ 4).
    // The in-test debug_assert in execute() already proved completed+pruned
    // balanced the (grown) order, so no node leaked.
    assert!(
        (3..=6).contains(&result.n_stages),
        "spawn count bounded, no runaway: n_stages={}",
        result.n_stages
    );
}

#[tokio::test]
async fn runtime_hpo_spawn_larger_than_job_reservation_is_rejected() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    OVERSIZED_SPAWN_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let ctx = base
        .with_memory_budget(4)
        .with_control(std::sync::Arc::new(SpawnOversizedOnce {
            fired: std::sync::atomic::AtomicBool::new(false),
        }));

    let plan = Plan::<(), LamuTrainerBackend>::new("spawn_guard", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(StepThenSleep, EmptyArgs)
        .finish()
        .into_compiled();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, ParallelExecutor::execute(plan, ctx))
        .await
        .expect("guarded spawn run must terminate")
        .expect("an oversized best-effort HPO suggestion is dropped, not fatal");

    assert_eq!(OVERSIZED_SPAWN_RAN.load(Ordering::SeqCst), 0);
    assert_eq!(result.n_stages, 2, "oversized sub-plan was never injected");
}

// --- CompositePolicy integration (B2): safety layered under a spawner ---

#[tokio::test]
async fn composite_kills_nan_under_hpo_spawner() {
    // [KillOnNaN, SpawnEveryStep] — the diverging node emits NaN; KillOnNaN
    // must fire FIRST and short-circuit, so the spawner is never consulted
    // on the kill step (no SpawnMarker injected) and the branch is killed.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    ALWAYS_DIV_ATTEMPTS.store(0, Ordering::SeqCst);
    SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let comp = crate::framework::control::CompositePolicy::new(vec![
        std::sync::Arc::new(crate::framework::control::KillOnNaN),
        std::sync::Arc::new(SpawnEveryStep),
    ]);
    let ctx = base.with_control(std::sync::Arc::new(comp));

    let plan = Plan::<(), LamuTrainerBackend>::new("comp_nan", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(AlwaysDiverge, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("composite kill must keep firing + bounded retry");

    // KillOnNaN wins: the diverging node surfaces a terminal failure.
    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "always_diverge");
            assert!(
                matches!(source, StageError::Diverged { .. }),
                "composite must surface StageError::Diverged, got {source:?}"
            );
        }
        other => panic!("expected StageFailed(Diverged), got {other:?}"),
    }
    // The spawner was short-circuited on every NaN step — no sub-plan ran.
    assert_eq!(
        SPAWN_MARKER_RAN.load(Ordering::SeqCst),
        0,
        "KillOnNaN short-circuited the spawner; no spawn leaked"
    );
}

#[tokio::test]
async fn composite_spawns_when_finite() {
    // [KillOnNaN, SpawnOnce] — finite steps, so KillOnNaN continues and the
    // inner spawner's injection runs to completion (composition does not
    // suppress legitimate spawns).
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    SPAWN_MARKER_RAN.store(0, Ordering::SeqCst);
    SPAWN_CHILD_RAN.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let comp = crate::framework::control::CompositePolicy::new(vec![
        std::sync::Arc::new(crate::framework::control::KillOnNaN),
        std::sync::Arc::new(SpawnOnce {
            fired: std::sync::atomic::AtomicBool::new(false),
        }),
    ]);
    let ctx = base.with_control(std::sync::Arc::new(comp));

    let plan = Plan::<(), LamuTrainerBackend>::new("comp_spawn", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .then(StepThenSleep, EmptyArgs)
        .finish()
        .into_compiled();
    let fut = ParallelExecutor::execute(plan, ctx);
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, fut)
        .await
        .expect("composite spawn run must terminate")
        .expect("a spawn is not a failure → Ok");

    assert_eq!(
        SPAWN_MARKER_RAN.load(Ordering::SeqCst),
        1,
        "injected root ran"
    );
    assert_eq!(
        SPAWN_CHILD_RAN.load(Ordering::SeqCst),
        1,
        "injected child ran"
    );
    assert_eq!(
        result.n_stages, 4,
        "order grew to include the spawned nodes"
    );
}
