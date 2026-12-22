// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::*;
use crate::framework::artifact::ContentHash;
use crate::framework::error::StageError;
use crate::framework::resource::Resource;
use crate::framework::stage::StageContext;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::Path;

// Toy artifacts.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct DataA;
impl Artifact for DataA {
    const KIND: &'static str = "test.data_a";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(b"a")
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DataB;
impl Artifact for DataB {
    const KIND: &'static str = "test.data_b";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(b"b")
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DataC;
impl Artifact for DataC {
    const KIND: &'static str = "test.data_c";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(b"c")
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

// Toy stages: () → A, A → B, B → C.

use crate::backends::LamuTrainerBackend;
use crate::framework::Compatible;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct EmptyArgs;

struct MakeA;
impl Compatible<LamuTrainerBackend> for MakeA {}
impl Compatible<LamuTrainerBackend> for AToB {}
impl Compatible<LamuTrainerBackend> for BToC {}
#[async_trait]
impl Stage for MakeA {
    const NAME: &'static str = "make_a";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = DataA;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<DataA, StageError> {
        Ok(DataA)
    }
}

struct MemoryA;
impl Compatible<LamuTrainerBackend> for MemoryA {}
#[async_trait]
impl Stage for MemoryA {
    const NAME: &'static str = "memory_a";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const MEMORY_GIB: u32 = 7;
    type Input = ();
    type Output = DataA;
    type Args = EmptyArgs;
    fn gpu_request(&self, _args: &EmptyArgs) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: 1,
            min_vram_mib: 4096,
            exclusive: true,
        }
    }
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<DataA, StageError> {
        Ok(DataA)
    }
}

struct AToB;
#[async_trait]
impl Stage for AToB {
    const NAME: &'static str = "a_to_b";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = DataA;
    type Output = DataB;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: DataA,
        _args: &EmptyArgs,
    ) -> Result<DataB, StageError> {
        Ok(DataB)
    }
}

struct BToC;
#[async_trait]
impl Stage for BToC {
    const NAME: &'static str = "b_to_c";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = DataB;
    type Output = DataC;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: DataB,
        _args: &EmptyArgs,
    ) -> Result<DataC, StageError> {
        Ok(DataC)
    }
}

// Extra toy stages exercising the graph (non-linear) paths:
//   MakeB: () -> B   (a second graph source, for a join)
//   JoinAB: (A, B) -> C   (an N-predecessor merge node)
//   AToA: A -> A   (kind-stable, so a cycle passes the kind-check and
//                   reaches topo_order — used to test cycle rejection)
struct MakeB;
impl Compatible<LamuTrainerBackend> for MakeB {}
#[async_trait]
impl Stage for MakeB {
    const NAME: &'static str = "make_b";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = DataB;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<DataB, StageError> {
        Ok(DataB)
    }
}

struct JoinAB;
impl Compatible<LamuTrainerBackend> for JoinAB {}
#[async_trait]
impl Stage for JoinAB {
    const NAME: &'static str = "join_ab";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = (DataA, DataB);
    type Output = DataC;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (DataA, DataB),
        _args: &EmptyArgs,
    ) -> Result<DataC, StageError> {
        Ok(DataC)
    }
}

struct AToA;
impl Compatible<LamuTrainerBackend> for AToA {}
#[async_trait]
impl Stage for AToA {
    const NAME: &'static str = "a_to_a";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = DataA;
    type Output = DataA;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: DataA,
        _args: &EmptyArgs,
    ) -> Result<DataA, StageError> {
        Ok(DataA)
    }
}

// Convenience: an erased node tuple for from_erased_graph tests.
fn erased<S: StageDyn + 'static>(s: S) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (Arc::new(s) as Arc<dyn StageDyn>, serde_json::json!({}))
}

// `CompiledPlan` has no `Debug` (deliberate), so `Result::unwrap_err`
// (which needs the Ok type to be `Debug`) can't be used — pull the error
// out by hand.
fn expect_err(
    r: Result<CompiledPlan, crate::framework::error::PlanError>,
) -> crate::framework::error::PlanError {
    match r {
        Ok(_) => panic!("expected an Err, got Ok(CompiledPlan)"),
        Err(e) => e,
    }
}

#[test]
fn empty_plan_topo_errors() {
    let p = Plan::<(), LamuTrainerBackend>::new("empty", serde_json::json!({})).into_compiled();
    let r = p.topo_order();
    assert!(matches!(r, Err(crate::framework::error::PlanError::Empty)));
}

#[test]
fn declared_footprint_uses_typed_stage_resources_not_recipe_field_names() {
    let plan = Plan::<(), LamuTrainerBackend>::new(
        "resources",
        serde_json::json!({"tier": 999, "warm_fb_cache": true}),
    )
    .start(MemoryA, EmptyArgs)
    .finish()
    .into_compiled();
    let footprint = plan.declared_footprint();
    assert_eq!(footprint.ram_bytes, 7 * crate::broker::footprint::GIB);
    assert_eq!(footprint.vram_mib, 4096);
}

#[test]
fn undeclared_plan_gets_small_generic_compatibility_envelope() {
    let plan = Plan::<(), LamuTrainerBackend>::new(
        "generic",
        serde_json::json!({"tier": 999, "batch_size": 999}),
    )
    .start(MakeA, EmptyArgs)
    .finish()
    .into_compiled();
    let footprint = plan.declared_footprint();
    assert_eq!(footprint.ram_bytes, 2 * crate::broker::footprint::GIB);
    assert_eq!(footprint.vram_mib, 0);
}

#[test]
fn linear_three_stage_plan_compiles_and_orders() {
    let plan = Plan::<(), LamuTrainerBackend>::new("linear", serde_json::json!({}))
        .start(MakeA, EmptyArgs)
        .then(AToB, EmptyArgs)
        .then(BToC, EmptyArgs)
        .finish()
        .into_compiled();
    assert_eq!(plan.n_nodes(), 3);
    assert_eq!(plan.n_edges(), 2);
    let order = plan.topo_order().unwrap();
    assert_eq!(order, vec![0, 1, 2]);
}

#[test]
fn from_components_merges_disjoint_subplans() {
    // Two 2-node components (MakeA -> AToB) → one 4-node plan with ids,
    // edges, and graph-input initials offset, so the executor runs both
    // trials in parallel (the HPO fan-out).
    let mk = |trial: u32| {
        Plan::<(), LamuTrainerBackend>::new("c", serde_json::json!({ "trial": trial }))
            .start(MakeA, EmptyArgs)
            .then(AToB, EmptyArgs)
            .finish()
            .into_compiled()
    };
    let (merged, offsets) = CompiledPlan::from_components(
        "hpo".into(),
        serde_json::json!({ "x": 1 }),
        vec![mk(1), mk(2)],
    );
    assert_eq!(merged.n_nodes(), 4);
    assert_eq!(merged.n_edges(), 2);
    assert_eq!(offsets, vec![0, 2], "first node id per component");
    let ids: Vec<NodeId> = merged.nodes.iter().map(|n| n.id).collect();
    assert_eq!(ids, vec![0, 1, 2, 3], "node ids relabeled contiguously");
    assert!(merged.edges.iter().any(|e| e.from == 0 && e.to == 1));
    assert!(
        merged.edges.iter().any(|e| e.from == 2 && e.to == 3),
        "2nd edge offset"
    );
    assert!(
        merged.initial.contains_key(&0) && merged.initial.contains_key(&2),
        "both graph-input initials offset"
    );
    assert_eq!(
        merged.topo_order().unwrap().len(),
        4,
        "valid DAG, all nodes ordered"
    );
    assert_eq!(merged.recipe_args, serde_json::json!({ "x": 1 }));
    assert_eq!(
        merged.nodes[0]
            .admission_recipe_args
            .as_deref()
            .expect("first component provenance"),
        &serde_json::json!({ "trial": 1 })
    );
    assert_eq!(
        merged.nodes[1]
            .admission_recipe_args
            .as_deref()
            .expect("first component provenance"),
        &serde_json::json!({ "trial": 1 })
    );
    assert_eq!(
        merged.nodes[2]
            .admission_recipe_args
            .as_deref()
            .expect("second component provenance"),
        &serde_json::json!({ "trial": 2 })
    );
    assert_eq!(
        merged.nodes[3]
            .admission_recipe_args
            .as_deref()
            .expect("second component provenance"),
        &serde_json::json!({ "trial": 2 })
    );
    assert_eq!(merged.name(), "hpo");
}

#[test]
fn component_admission_provenance_is_execution_identity_neutral() {
    let mk = |trial: u32| {
        Plan::<(), LamuTrainerBackend>::new("c", serde_json::json!({ "trial": trial }))
            .start(MakeA, EmptyArgs)
            .then(AToB, EmptyArgs)
            .finish()
            .into_compiled()
    };
    let (left, _) =
        CompiledPlan::from_components("hpo".into(), serde_json::json!({ "x": 1 }), vec![mk(1)]);
    let (right, _) =
        CompiledPlan::from_components("hpo".into(), serde_json::json!({ "x": 1 }), vec![mk(2)]);

    assert_eq!(
        left.execution_fingerprint(),
        right.execution_fingerprint(),
        "admission-only provenance must not enter execution/cache identity"
    );
    assert_eq!(left.nodes[0].canon_args, right.nodes[0].canon_args);
}

#[test]
fn nested_component_preserves_most_specific_admission_provenance() {
    let leaf = Plan::<(), LamuTrainerBackend>::new("leaf", serde_json::json!({ "scope": "leaf" }))
        .start(MakeA, EmptyArgs)
        .finish()
        .into_compiled();
    let (nested, _) = CompiledPlan::from_components(
        "nested".into(),
        serde_json::json!({ "scope": "nested" }),
        vec![leaf],
    );
    let (outer, _) = CompiledPlan::from_components(
        "outer".into(),
        serde_json::json!({ "scope": "outer" }),
        vec![nested],
    );

    assert_eq!(
        outer.nodes[0]
            .admission_recipe_args
            .as_deref()
            .expect("leaf admission provenance"),
        &serde_json::json!({ "scope": "leaf" })
    );
}

#[test]
fn first_node_has_unit_initial_input() {
    let plan = Plan::<(), LamuTrainerBackend>::new("with_unit", serde_json::json!({}))
        .start(MakeA, EmptyArgs)
        .finish()
        .into_compiled();
    assert_eq!(plan.initial.len(), 1);
    let unit = plan.initial.get(&0).unwrap();
    assert_eq!(unit.kind, "()");
}

#[test]
fn from_erased_chain_builds_and_kind_checks() {
    let a = serde_json::json!({});
    let stage = |s: Arc<dyn StageDyn>| (s, a.clone());

    // Valid: () → A → B → C builds a 3-node / 2-edge linear plan with the
    // unit initial input on node 0.
    let plan = CompiledPlan::from_erased_chain(
        "decl",
        serde_json::json!({}),
        vec![
            stage(Arc::new(MakeA)),
            stage(Arc::new(AToB)),
            stage(Arc::new(BToC)),
        ],
    )
    .expect("valid kind chain");
    assert_eq!(plan.n_nodes(), 3);
    assert_eq!(plan.n_edges(), 2);
    assert_eq!(plan.topo_order().unwrap(), vec![0, 1, 2]);
    assert_eq!(plan.initial.get(&0).unwrap().kind, "()");

    // First stage not graph-input → rejected (AToB expects test.data_a).
    // (CompiledPlan has no Debug, so match rather than expect_err.)
    match CompiledPlan::from_erased_chain(
        "bad_start",
        serde_json::json!({}),
        vec![stage(Arc::new(AToB)), stage(Arc::new(BToC))],
    ) {
        Err(e) => assert!(format!("{e}").contains("graph-input")),
        Ok(_) => panic!("non-graph-input first stage must be rejected"),
    }

    // Kind-chain break: MakeA outputs test.data_a, BToC expects test.data_b.
    match CompiledPlan::from_erased_chain(
        "broken",
        serde_json::json!({}),
        vec![stage(Arc::new(MakeA)), stage(Arc::new(BToC))],
    ) {
        Err(e) => assert!(format!("{e}").contains("kind-chain")),
        Ok(_) => panic!("kind-chain break must be rejected"),
    }

    // Empty chain → Empty.
    assert!(matches!(
        CompiledPlan::from_erased_chain("empty", serde_json::json!({}), vec![]),
        Err(crate::framework::error::PlanError::Empty)
    ));
}

#[test]
fn topo_order_visits_each_node_once() {
    let plan = Plan::<(), LamuTrainerBackend>::new("p", serde_json::json!({}))
        .start(MakeA, EmptyArgs)
        .then(AToB, EmptyArgs)
        .then(BToC, EmptyArgs)
        .finish()
        .into_compiled();
    let order = plan.topo_order().unwrap();
    assert_eq!(order.len(), plan.n_nodes());
    let mut seen = std::collections::HashSet::new();
    for id in order {
        assert!(seen.insert(id), "duplicate id {id}");
    }
}

#[test]
fn fork_creates_two_branches_from_one_input() {
    // MakeA -> [AToB | AToB] -> tuple<2>
    let plan = Plan::<(), LamuTrainerBackend>::new("forked", serde_json::json!({}))
        .start(MakeA, EmptyArgs)
        .fork(AToB, EmptyArgs, AToB, EmptyArgs)
        .finish()
        .into_compiled();
    assert_eq!(plan.n_nodes(), 3);
    // 2 edges from MakeA → each branch.
    assert_eq!(plan.n_edges(), 2);
    let order = plan.topo_order().unwrap();
    assert_eq!(order[0], 0);
    // Branches are 1 and 2 in some order.
    assert!(order[1..].contains(&1));
    assert!(order[1..].contains(&2));
}

#[test]
fn recipe_args_round_trip_through_finish() {
    let args = serde_json::json!({"output_name": "test", "since": "30d"});
    let plan = Plan::<(), LamuTrainerBackend>::new("named", args.clone())
        .start(MakeA, EmptyArgs)
        .finish()
        .into_compiled();
    assert_eq!(plan.recipe_args(), &args);
    assert_eq!(plan.name(), "named");
}

// Compile-time DAG enforcement is also exercised by the
// doctest on `Plan::then` (in this file's module-level docs).
// A `compile_fail` doctest there is what cargo test --doc
// actually runs; tests in #[cfg(test)] modules don't process
// doctests. The dedicated negative test below is a runtime
// proxy: building a typed chain is checked by the compiler;
// mismatched-tuple Plan<(A, B)>::merge requires a stage with
// Input = (A, B) which forces the compile-time witness.

// ── ADR 0072 A7: DAG cycle-detection soundness (property-based) ────
//
// `topo_order`'s Kahn's-algorithm implementation only reads
// `nodes.len()` + `edges` — it never inspects a node's kind-chain, so a
// `CompiledPlan` can be built directly (bypassing the typed `Plan`
// builder's kind-chain checks) with an arbitrary edge set. That is
// exactly what we want here: the property under test is graph-
// structural (topological-sort soundness), not the typed-stage DSL.

/// Minimal stand-in node — `topo_order` never inspects a node's stage
/// content, only `nodes.len()` and `edges`, so any `Stage` impl works.
fn dummy_node(id: NodeId) -> PlanNode {
    PlanNode {
        id,
        stage: Arc::new(MakeA),
        args: serde_json::json!({}),
        canon_args: Vec::new(),
        admission_recipe_args: None,
        admission_scope_args: None,
        retry: None,
        timeout: None,
        priority: None,
        pure: false,
        partition: None,
        seed: None,
        control: Default::default(),
    }
}

/// Build a bare `CompiledPlan` with `n` nodes (ids `0..n`) and the
/// given `(from, to)` edges — no typed kind-chain checks, no `initial`
/// entries (`topo_order` doesn't read either).
fn make_compiled_plan(n: usize, edges: Vec<(NodeId, NodeId)>) -> CompiledPlan {
    CompiledPlan {
        name: "prop_plan".to_string(),
        nodes: (0..n as NodeId).map(dummy_node).collect(),
        edges: edges
            .into_iter()
            .map(|(from, to)| PlanEdge { from, to })
            .collect(),
        initial: HashMap::new(),
        recipe_args: serde_json::json!({}),
        expansions: Vec::new(),
        fused_subchains: Vec::new(),
        speculation_candidates: Vec::new(),
        condition_gates: Vec::new(),
        seed: None,
    }
}

#[test]
fn condition_gate_participates_in_topology_and_fingerprint() {
    let plain = make_compiled_plan(2, vec![]);
    let plain_fingerprint = plain.execution_fingerprint();
    let gated = make_compiled_plan(2, vec![])
        .with_condition_gates(vec![CompiledConditionGate {
            condition: 1,
            target: 0,
            when: true,
        }])
        .expect("valid control edge");

    assert_eq!(gated.topo_order().unwrap(), vec![1, 0]);
    assert_eq!(
        gated.condition_gates().collect::<Vec<_>>(),
        vec![(1, 0, true)]
    );
    assert!(gated.has_condition_gates());
    assert_ne!(plain_fingerprint, gated.execution_fingerprint());
}

#[test]
fn execution_override_threads_author_purity() {
    let mut plan = make_compiled_plan(1, vec![]);
    let default_fingerprint = plan.execution_fingerprint();
    assert!(!plan.nodes[0].pure);

    plan.apply_execution_overrides(&[ExecutionOverrides {
        pure: true,
        ..ExecutionOverrides::default()
    }]);

    assert!(plan.nodes[0].pure);
    assert_ne!(default_fingerprint, plan.execution_fingerprint());
}

#[test]
fn condition_gate_cycle_is_rejected() {
    let err = make_compiled_plan(2, vec![(0, 1)])
        .with_condition_gates(vec![CompiledConditionGate {
            condition: 1,
            target: 0,
            when: true,
        }])
        .err()
        .expect("data/control cycle must fail");
    assert!(matches!(err, crate::framework::error::PlanError::Cycle(_)));
}

#[test]
fn from_components_remaps_condition_gates() {
    let component = || {
        make_compiled_plan(2, vec![])
            .with_condition_gates(vec![CompiledConditionGate {
                condition: 1,
                target: 0,
                when: false,
            }])
            .unwrap()
    };
    let (merged, offsets) = CompiledPlan::from_components(
        "conditional-components".into(),
        serde_json::Value::Null,
        vec![component(), component()],
    );

    assert_eq!(offsets, vec![0, 2]);
    assert_eq!(
        merged.condition_gates().collect::<Vec<_>>(),
        vec![(1, 0, false), (3, 2, false)]
    );
    assert!(merged.topo_order().is_ok());
}

#[test]
fn conditional_plan_cannot_be_spawn_injected() {
    let gated = make_compiled_plan(2, vec![])
        .with_condition_gates(vec![CompiledConditionGate {
            condition: 0,
            target: 1,
            when: true,
        }])
        .unwrap();

    let err = match gated.into_parts() {
        Err(error) => error,
        Ok(_) => panic!("conditional sub-plan injection must fail closed"),
    };
    assert!(format!("{err}").contains("does not support conditional"));
}

/// Strategy: a random small DAG (5..=10 nodes) with a sparse random
/// subset of the forward-only pairs `(i, j)` for `i < j`. Restricting
/// edges to `i < j` guarantees the generated graph is acyclic by
/// construction (a topological order — the identity permutation —
/// always exists), without needing a separate acyclicity check.
fn arb_acyclic_dag() -> impl proptest::strategy::Strategy<Value = (usize, Vec<(NodeId, NodeId)>)> {
    use proptest::prelude::*;
    (5usize..=10).prop_flat_map(|n| {
        let pairs: Vec<(NodeId, NodeId)> = (0..n)
            .flat_map(|i| ((i + 1)..n).map(move |j| (i as NodeId, j as NodeId)))
            .collect();
        let len = pairs.len();
        prop::collection::vec(any::<bool>(), len).prop_map(move |mask| {
            let edges: Vec<(NodeId, NodeId)> = pairs
                .iter()
                .zip(mask.iter())
                .filter(|&(_, &keep)| keep)
                .map(|(&e, _)| e)
                .collect();
            (n, edges)
        })
    })
}

/// Same generator, plus a deliberately-inserted cycle: a ring edge
/// `i -> (i+1) % n` for every node. The ring alone gives every node an
/// incoming edge, so Kahn's algorithm can never find a 0-indegree node
/// to start from — the whole node set is one cycle, regardless of
/// whatever forward edges are unioned in on top.
fn arb_dag_with_cycle() -> impl proptest::strategy::Strategy<Value = (usize, Vec<(NodeId, NodeId)>)>
{
    use proptest::strategy::Strategy;
    arb_acyclic_dag().prop_map(|(n, mut edges)| {
        for i in 0..n {
            edges.push((i as NodeId, ((i + 1) % n) as NodeId));
        }
        (n, edges)
    })
}

// ---- from_erased_graph (ADR 0078) ----

#[test]
fn from_erased_graph_linear_matches_typed_shape() {
    // () -> A -> B -> C via the graph constructor == the typed builder.
    let plan = CompiledPlan::from_erased_graph(
        "g",
        serde_json::json!({}),
        vec![erased(MakeA), erased(AToB), erased(BToC)],
        vec![(0, 1), (1, 2)],
    )
    .expect("linear graph compiles");
    assert_eq!(plan.n_nodes(), 3);
    assert_eq!(plan.n_edges(), 2);
    assert_eq!(plan.topo_order().unwrap(), vec![0, 1, 2]);
    // The sole root is seeded the unit graph input.
    assert!(plan.initial.contains_key(&0));
    assert_eq!(plan.initial.len(), 1);
}

#[test]
fn from_erased_graph_join_two_sources_into_a_merge() {
    // MakeA, MakeB -> JoinAB((A,B)->C). Edge order (0,2),(1,2) = tuple order.
    let plan = CompiledPlan::from_erased_graph(
        "j",
        serde_json::json!({}),
        vec![erased(MakeA), erased(MakeB), erased(JoinAB)],
        vec![(0, 2), (1, 2)],
    )
    .expect("join graph compiles");
    assert_eq!(plan.n_nodes(), 3);
    assert_eq!(plan.n_edges(), 2);
    // Both sources are graph-input seeded; the merge is not.
    assert!(plan.initial.contains_key(&0));
    assert!(plan.initial.contains_key(&1));
    assert!(!plan.initial.contains_key(&2));
    let order = plan.topo_order().unwrap();
    assert_eq!(*order.last().unwrap(), 2, "merge runs last");
}

#[test]
fn from_erased_graph_rejects_kind_break() {
    // MakeA outputs A; BToC expects B.
    let err = expect_err(CompiledPlan::from_erased_graph(
        "k",
        serde_json::json!({}),
        vec![erased(MakeA), erased(BToC)],
        vec![(0, 1)],
    ));
    match err {
        crate::framework::error::PlanError::KindBreak {
            from_stage,
            out_kind,
            to_stage,
            in_kind,
        } => {
            assert_eq!(from_stage, "make_a");
            assert_eq!(out_kind, "test.data_a");
            assert_eq!(to_stage, "b_to_c");
            assert_eq!(in_kind, "test.data_b");
        }
        other => panic!("expected KindBreak, got {other:?}"),
    }
}

#[test]
fn from_erased_graph_rejects_non_root_source() {
    // AToB expects A but has no predecessor (it is a graph source).
    let err = expect_err(CompiledPlan::from_erased_graph(
        "r",
        serde_json::json!({}),
        vec![erased(AToB)],
        vec![],
    ));
    assert!(matches!(
        err,
        crate::framework::error::PlanError::RootNotGraphInput { .. }
    ));
}

#[test]
fn from_erased_graph_rejects_bad_merge_arity() {
    // AToB expects a single A (arity 1) but is fed two predecessors.
    let err = expect_err(CompiledPlan::from_erased_graph(
        "m",
        serde_json::json!({}),
        vec![erased(MakeA), erased(MakeB), erased(AToB)],
        vec![(0, 2), (1, 2)],
    ));
    match err {
        crate::framework::error::PlanError::BadMergeArity {
            expected_kind, got, ..
        } => {
            // AToB's real input kind is shown, not a misleading "1-tuple".
            assert_eq!(expected_kind, "test.data_a");
            assert_eq!(got, 2);
        }
        other => panic!("expected BadMergeArity, got {other:?}"),
    }
}

#[test]
fn from_erased_graph_rejects_duplicate_edge() {
    // The same (0,1) edge twice would give node 1 two copies of node 0's
    // output instead of distinct inputs — rejected up front.
    let err = expect_err(CompiledPlan::from_erased_graph(
        "d",
        serde_json::json!({}),
        vec![erased(MakeA), erased(AToA)],
        vec![(0, 1), (0, 1)],
    ));
    assert!(matches!(
        err,
        crate::framework::error::PlanError::DuplicateEdge { from: 0, to: 1 }
    ));
}

#[test]
fn from_erased_graph_rejects_out_of_range_edge() {
    let err = expect_err(CompiledPlan::from_erased_graph(
        "e",
        serde_json::json!({}),
        vec![erased(MakeA)],
        vec![(0, 5)],
    ));
    assert!(matches!(
        err,
        crate::framework::error::PlanError::EdgeOutOfRange { .. }
    ));
}

#[test]
fn from_erased_graph_rejects_empty() {
    let err = expect_err(CompiledPlan::from_erased_graph(
        "z",
        serde_json::json!({}),
        vec![],
        vec![],
    ));
    assert!(matches!(err, crate::framework::error::PlanError::Empty));
}

#[test]
fn from_erased_graph_rejects_cycle() {
    // Two A->A nodes wired in a cycle: kinds line up (A==A) so the
    // per-node check passes, and topo_order catches the cycle.
    let err = expect_err(CompiledPlan::from_erased_graph(
        "c",
        serde_json::json!({}),
        vec![erased(AToA), erased(AToA)],
        vec![(0, 1), (1, 0)],
    ));
    assert!(matches!(err, crate::framework::error::PlanError::Cycle(_)));
}

proptest::proptest! {
    // A () -> A -> A -> ... chain (MakeA then AToA×) is always kind-valid,
    // so from_erased_graph must accept it at any length.
    #[test]
    fn from_erased_graph_accepts_any_valid_atoa_chain(n in 1usize..12) {
        let mut nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)> = vec![erased(MakeA)];
        for _ in 1..n { nodes.push(erased(AToA)); }
        let edges: Vec<(NodeId, NodeId)> = (1..n as NodeId).map(|i| (i - 1, i)).collect();
        let plan = CompiledPlan::from_erased_graph("p", serde_json::json!({}), nodes, edges)
            .expect("valid chain must compile");
        proptest::prop_assert_eq!(plan.n_nodes(), n);
    }

    // Arbitrary extra edges on top of a valid chain must always return a
    // Result (Ok or a typed Err) — never panic.
    #[test]
    fn from_erased_graph_never_panics_on_arbitrary_edges(
        n in 1usize..8,
        extra in proptest::collection::vec((0u32..8, 0u32..8), 0..6),
    ) {
        let mut nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)> = vec![erased(MakeA)];
        for _ in 1..n { nodes.push(erased(AToA)); }
        let mut edges: Vec<(NodeId, NodeId)> = (1..n as NodeId).map(|i| (i - 1, i)).collect();
        edges.extend(extra);
        // Just exercise it — the assertion is "does not panic".
        let _ = CompiledPlan::from_erased_graph("p", serde_json::json!({}), nodes, edges);
    }
}

proptest::proptest! {
    #[test]
    fn topo_order_succeeds_on_random_acyclic_dag((n, edges) in arb_acyclic_dag()) {
        let plan = make_compiled_plan(n, edges.clone());
        let order = plan.topo_order().expect("acyclic DAG must topo-sort");
        proptest::prop_assert_eq!(order.len(), n, "must visit exactly N nodes");
        let mut seen = std::collections::HashSet::new();
        for &id in &order {
            proptest::prop_assert!(seen.insert(id), "node {id} visited twice");
        }
        // Every edge's predecessor must precede its successor in the order.
        let pos: std::collections::HashMap<NodeId, usize> =
            order.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        for (from, to) in &edges {
            proptest::prop_assert!(
                pos[from] < pos[to],
                "edge {from}->{to} violated: pos[{from}]={} pos[{to}]={}",
                pos[from],
                pos[to]
            );
        }
    }

    #[test]
    fn topo_order_always_errs_on_dag_with_cycle((n, edges) in arb_dag_with_cycle()) {
        let plan = make_compiled_plan(n, edges);
        match plan.topo_order() {
            Err(crate::framework::error::PlanError::Cycle(_)) => {}
            Err(other) => proptest::prop_assert!(
                false,
                "a graph containing a cycle must report PlanError::Cycle, got {other:?}"
            ),
            Ok(order) => proptest::prop_assert!(
                false,
                "a graph containing a cycle must report PlanError::Cycle, got Ok(len={})",
                order.len()
            ),
        }
    }
}
