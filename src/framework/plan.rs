// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Typed Plan builder.
//!
//! `Plan<Out>` is the typed DAG. The `Out` type parameter is a
//! `PhantomData` witness for the type at the "leading edge" of the
//! plan — what would feed the next stage if you called `then`.
//! Wrong wiring fails at `cargo build` because `Plan<O>::then<S>`
//! requires `S: Stage<Input = O>`. There is no runtime check at the
//! Plan-building API; the runtime check at `StageDyn::run_erased`
//! is defense-in-depth for dynamic recipes.
//!
//! v2 commit 3 ships linear chains (`start` + `then` + `finish`).
//! `fork` / `merge` typed APIs land in commit 6 alongside the
//! parallel executor; until then plans are sequential DAGs.
//!
//! Internal storage:
//!
//! - `nodes: Vec<PlanNode>` — every stage with its erased shadow
//!   and JSON args.
//! - `edges: Vec<PlanEdge>` — `(from, to)` tuples that form the
//!   DAG. The executor topo-sorts these.
//! - `leading: Vec<NodeId>` — the leading-edge node(s) the next
//!   API call will read from. For linear chains this is always a
//!   single node; commit 6 grows it during `fork`/`merge`.
//! - `initial: HashMap<NodeId, ErasedArtifact>` — graph inputs.
//!   Populated when a stage's `Input = ()` (the empty artifact).
//! - PhantomData<fn() -> Out>: covariant type witness. We avoid
//!   `PhantomData<Out>` (invariant) so `Plan<&'a A>` compositions,
//!   if they ever arise, behave the natural way.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::backends::TrainingBackend;
use crate::framework::artifact::Artifact;
use crate::framework::cache::CacheHandle;
use crate::framework::compat::Compatible;
use crate::framework::stage::{ErasedArtifact, Stage, StageDyn};

mod compiled;

pub use compiled::CompiledPlan;
pub(crate) use compiled::{FusedSubchain, MapExpansion, SpeculationCandidate};
// Only tests name the template type from outside `compiled`.
#[cfg(test)]
pub(crate) use compiled::CompiledTemplate;

/// The input kind of a fan-in (merge) stage with `k` predecessors:
/// `tuple<k>`. The graph compilers accept a merge node exactly when its input
/// kind is this for its predecessor count; element kinds are checked when the
/// tuple is decoded.
pub(crate) fn fan_in_kind(k: usize) -> String {
    format!("tuple<{k}>")
}

/// The predecessor count a fan-in input kind asks for (`tuple<k>` → `k`), or
/// `None` when `kind` is not one. The inverse of [`fan_in_kind`]: exactly the
/// strings `fan_in_kind` writes are accepted.
pub(crate) fn fan_in_arity(kind: &str) -> Option<usize> {
    let k: usize = kind
        .strip_prefix("tuple<")?
        .strip_suffix('>')?
        .parse()
        .ok()?;
    (fan_in_kind(k) == kind).then_some(k)
}

/// Whether a stage that consumes `kind` needs no registered producer of that
/// kind: the unit graph input `()`, an `any_upstream` stage, or a fan-in
/// `tuple<k>` (whose elements may be any kinds). These are the cases the graph
/// compilers accept without comparing the kind to a producer's output (a
/// merge has at least two predecessors).
pub(crate) fn kind_needs_no_producer(kind: &str) -> bool {
    kind == <() as Artifact>::KIND
        || kind == crate::framework::upstream::ANY_UPSTREAM_KIND
        || fan_in_arity(kind).is_some_and(|k| k >= 2)
}

/// 0-indexed identifier for nodes inside one plan.
pub type NodeId = u32;

#[derive(Clone)]
pub(crate) struct PlanNode {
    pub id: NodeId,
    pub stage: Arc<dyn StageDyn>,
    /// JSON-encoded `Stage::Args`. Stored canonical-ish (insertion
    /// order; the cache key path canonicalizes again before hashing).
    pub args: serde_json::Value,
    /// Precomputed canonical-JSON bytes of `args`. Filled at plan-
    /// compile time so cache-key derivation per stage doesn't walk
    /// the `Value` tree (opt-5). Kept alongside `args` because
    /// `args` is still used as the JSON payload passed to
    /// `StageDyn::run_erased` and persisted in `args.json`.
    pub canon_args: Vec<u8>,
    /// Defaulted recipe arguments that owned this node before an HPO component
    /// merge. This is admission-only provenance: it supplies launch drivers
    /// (for example cache warmth) that a stage intentionally omits from its
    /// cache-keyed args. Ordinary plans leave it `None` and use the enclosing
    /// plan's `recipe_args`; it is never hashed or persisted in graph identity.
    pub(crate) admission_recipe_args: Option<Arc<serde_json::Value>>,
    /// Outermost component arguments for one launch-admission scope. Unlike
    /// `admission_recipe_args`, a later component merge deliberately replaces
    /// this token on every contained node. HPO uses the shared `Arc` identity
    /// to attribute optimized nodes to the correct outer trial, including when
    /// that trial recipe is itself composed from nested plans. Execution and
    /// cache identity ignore this field.
    pub(crate) admission_scope_args: Option<Arc<serde_json::Value>>,
    /// Per-node retry/timeout overrides (D1/D2). `None` = use the
    /// stage's `RETRY`/`TIMEOUT` const. Set via `Plan::with_retry` /
    /// `Plan::with_timeout`, which apply to the current leading node(s).
    pub retry: Option<crate::framework::retry::RetryPolicy>,
    pub timeout: Option<crate::framework::retry::StageTimeout>,
    /// PlanSpec v1.1 / ADR 0102 pass #4: optional user scheduling priority.
    /// `None` == 0 (neutral). Higher runs earlier among *ready* nodes — it
    /// reorders the ready queue only, never bypassing broker admission, and is
    /// scheduling metadata (NOT part of a node's cache key, like retry/timeout).
    pub priority: Option<i32>,
    /// Author-side speculation request. This remains separate from the stage's
    /// own `Stage::SPECULATION_SAFE` capability: plan compilation requires
    /// both before speculative execution is eligible. Execution metadata only
    /// and therefore never a node cache-key input.
    pub pure: bool,
    /// Optional partition identity. This is data identity, not scheduling
    /// metadata: the executor appends it to the cache key after every legacy
    /// cache-key input. `None` therefore preserves the exact pre-partition key.
    pub partition: Option<blut_types::partition::PartitionKey>,
    /// The seed a seeded stage runs with ([`CompiledPlan::with_seed`]). Set
    /// only on nodes whose stage declares
    /// [`Determinism::Seeded`](blut_types::semantics::Determinism::Seeded).
    /// Data identity, like `partition`: the executor appends it to the cache
    /// key after the partition and hands it to the stage as
    /// `StageContext::seed`. `None` emits no key bytes.
    pub seed: Option<u64>,
    /// General-runner node controls (#138, #143, #144): host needs, launch
    /// placement and cache policy. Execution metadata only: never a cache-key
    /// input and never hashed into the plan identity.
    pub(crate) control: NodeControl,
}

/// Per-node general-runner controls carried from a PlanSpec node (`needs`,
/// `launch`, `cache`) into execution. None of them enters the node's cache
/// key, its canonical args or the plan hash.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct NodeControl {
    /// What the node needs from the host before it may start.
    pub needs: Option<blut_types::admission::ResourceNeeds>,
    /// Where the node may run.
    pub launch: Option<blut_types::admission::NodeLaunch>,
    /// Whether the node's result may be cached.
    pub cache: Option<blut_types::admission::CachePolicy>,
}

/// Per-node execution-control overrides applied after `from_erased_graph`
/// (PlanSpec v1.1 retry/timeout — ADR 0088; priority — ADR 0102). Each `Some`
/// REPLACES the stage's own default; `None` leaves it. Execution-control only:
/// none of these fields is ever a node cache-key input. A named struct (rather
/// than a positional tuple) so later 0102 increments (e.g. a `pure` flag for
/// speculative execution) extend it without churning every call site.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExecutionOverrides {
    pub retry: Option<crate::framework::retry::RetryPolicy>,
    pub timeout: Option<crate::framework::retry::StageTimeout>,
    pub priority: Option<i32>,
    pub pure: bool,
    /// General-runner node controls, copied verbatim into `PlanNode::control`.
    pub control: NodeControl,
}

impl std::fmt::Debug for PlanNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanNode")
            .field("id", &self.id)
            .field("stage_name", &self.stage.name())
            .field("input_kind", &self.stage.input_kind())
            .field("output_kind", &self.stage.output_kind())
            .field("args", &self.args)
            .field("pure", &self.pure)
            .field("partition", &self.partition)
            .field("seed", &self.seed)
            .field("control", &self.control)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlanEdge {
    pub from: NodeId,
    pub to: NodeId,
}

/// A boolean control dependency distinct from the plan's typed data edges.
///
/// `condition` produces a `BranchDecision`; `target` retains its ordinary data
/// predecessors and may run only when the decision equals `when`. Keeping this
/// relation out of `PlanEdge` prevents control flow from changing typed inputs
/// or node cache identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompiledConditionGate {
    pub(crate) condition: NodeId,
    pub(crate) target: NodeId,
    pub(crate) when: bool,
}

/// Typed DAG. `Out` is the type at the leading edge; `B` is the
/// training backend the plan targets. Stages added via
/// `.then()` / `.fork*` / `.merge*` must satisfy
/// `Compatible<B>` — a wrong-backend wire becomes a cargo build
/// error.
///
/// At runtime `B` is pure PhantomData; the executor reads
/// `nodes`/`edges`/`initial` without caring which backend the
/// plan targets. Erasure at the catalog boundary happens via
/// `Plan::<(), B>::into_compiled() → CompiledPlan` (lands as part
/// of BB-3 too).
pub struct Plan<Out, B: TrainingBackend> {
    pub(crate) name: String,
    pub(crate) nodes: Vec<PlanNode>,
    pub(crate) edges: Vec<PlanEdge>,
    pub(crate) leading: Vec<NodeId>,
    pub(crate) initial: HashMap<NodeId, ErasedArtifact>,
    /// Recipe args (or top-level user args) that produced this
    /// plan. Persisted for audit; the cache uses per-stage
    /// `args` only.
    pub(crate) recipe_args: serde_json::Value,
    _phantom: PhantomData<(fn() -> Out, B)>,
}

impl<Out, B: TrainingBackend> std::fmt::Debug for Plan<Out, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Plan")
            .field("name", &self.name)
            .field("n_nodes", &self.nodes.len())
            .field("n_edges", &self.edges.len())
            .field("leading", &self.leading)
            .finish()
    }
}

impl<B: TrainingBackend> Plan<(), B> {
    /// New, empty plan. `start` is the canonical entry point —
    /// it appends the first node and produces a `Plan<S::Output, B>`.
    pub fn new(name: impl Into<String>, recipe_args: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            nodes: Vec::new(),
            edges: Vec::new(),
            leading: Vec::new(),
            initial: HashMap::new(),
            recipe_args,
            _phantom: PhantomData,
        }
    }

    /// Append the first stage. Compiler enforces `Input = ()` AND
    /// `Compatible<B>` — only graph-input stages whose backend
    /// matches the plan's `B` can start.
    pub fn start<S>(mut self, stage: S, args: S::Args) -> Plan<S::Output, B>
    where
        S: Stage<Input = ()> + Compatible<B> + 'static,
    {
        let id = self.nodes.len() as NodeId;
        let args_json = serde_json::to_value(&args)
            .expect("Stage::Args must serialize to JSON; verify the type's Serialize impl");
        let canon_args = CacheHandle::canonical_json_bytes(&args_json);
        self.nodes.push(PlanNode {
            id,
            stage: Arc::new(stage),
            args: args_json,
            canon_args,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        // Graph input: provide () as the input artifact.
        let unit = ErasedArtifact::from_typed(&()).expect("() always serializes");
        self.initial.insert(id, unit);
        self.leading = vec![id];
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }
}

/// Output plan type of a 3-way [`Plan::fork3`]: the three siblings'
/// outputs rejoined into a single `(A, B, C)` tuple artifact.
type Fork3Plan<SA, SB, SC, B> = Plan<
    (
        <SA as Stage>::Output,
        <SB as Stage>::Output,
        <SC as Stage>::Output,
    ),
    B,
>;

impl<O: Artifact, B: TrainingBackend> Plan<O, B> {
    /// Append a stage that consumes the leading edge's output.
    /// Compiler enforces `S::Input = O` AND `S: Compatible<B>`.
    ///
    /// Wrong wiring is a compile error:
    ///
    /// ```compile_fail
    /// // Skipping a step in the middle of a typed chain must fail.
    /// // Stage A: () -> DataA. Stage C: DataB -> DataC. Chaining
    /// // C directly after A skips the required A->B step.
    /// # use blut::framework::*;
    /// # use blut::framework::plan::Plan;
    /// # use async_trait::async_trait;
    /// # use serde::{Serialize, Deserialize};
    /// # use std::path::Path;
    /// # #[derive(Clone, Serialize, Deserialize)] struct A;
    /// # #[derive(Clone, Serialize, Deserialize)] struct B;
    /// # #[derive(Clone, Serialize, Deserialize)] struct C;
    /// # impl Artifact for A { const KIND: &'static str = "a"; const SCHEMA: u32 = 1;
    /// #     fn content_hash(&self) -> ContentHash { ContentHash::of_bytes(&[]) }
    /// #     fn primary_path(&self) -> &Path { Path::new(".") } }
    /// # impl Artifact for B { const KIND: &'static str = "b"; const SCHEMA: u32 = 1;
    /// #     fn content_hash(&self) -> ContentHash { ContentHash::of_bytes(&[]) }
    /// #     fn primary_path(&self) -> &Path { Path::new(".") } }
    /// # impl Artifact for C { const KIND: &'static str = "c"; const SCHEMA: u32 = 1;
    /// #     fn content_hash(&self) -> ContentHash { ContentHash::of_bytes(&[]) }
    /// #     fn primary_path(&self) -> &Path { Path::new(".") } }
    /// # #[derive(Clone, Serialize, Deserialize, schemars::JsonSchema)] struct E;
    /// # struct MakeA; #[async_trait] impl Stage for MakeA {
    /// #   const NAME: &'static str = "a"; const SCHEMA: u32 = 1;
    /// #   const RESOURCES: &'static [Resource] = &[]; type Input = (); type Output = A; type Args = E;
    /// #   async fn run(&self, _: &StageContext, _: (), _: &E) -> Result<A, StageError> { Ok(A) } }
    /// # struct BC; #[async_trait] impl Stage for BC {
    /// #   const NAME: &'static str = "bc"; const SCHEMA: u32 = 1;
    /// #   const RESOURCES: &'static [Resource] = &[]; type Input = B; type Output = C; type Args = E;
    /// #   async fn run(&self, _: &StageContext, _: B, _: &E) -> Result<C, StageError> { Ok(C) } }
    /// let _: Plan<C> = Plan::new("bad", serde_json::json!({}))
    ///     .start(MakeA, E)
    ///     .then(BC, E);  // expected B, got A — compile error
    /// ```
    pub fn then<S>(mut self, stage: S, args: S::Args) -> Plan<S::Output, B>
    where
        S: Stage<Input = O> + Compatible<B> + 'static,
    {
        let id = self.nodes.len() as NodeId;
        let args_json = serde_json::to_value(&args)
            .expect("Stage::Args must serialize to JSON; verify the type's Serialize impl");
        let canon_args = CacheHandle::canonical_json_bytes(&args_json);
        self.nodes.push(PlanNode {
            id,
            stage: Arc::new(stage),
            args: args_json,
            canon_args,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        // Edge from each previous leading node to this one. For
        // linear chains this is always one edge; commit 6's
        // `merge` API exits a fork with multiple edges into one
        // node.
        for &from in &self.leading {
            self.edges.push(PlanEdge { from, to: id });
        }
        self.leading = vec![id];
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }

    /// Terminator: erase the leading-edge type. The executor
    /// consumes `Plan<()>` (via `compile_for_execution`); a recipe's
    /// `compile` returns `Plan<()>`.
    pub fn finish(self) -> Plan<(), B> {
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }

    /// Override the retry policy (D1) for the CURRENT leading node(s) —
    /// the stage(s) just added by `start`/`then`/`fork`/`merge`. Chains
    /// after any of them: `.then(Download, args).with_retry(policy)`.
    pub fn with_retry(mut self, policy: crate::framework::retry::RetryPolicy) -> Self {
        for &id in &self.leading {
            self.nodes[id as usize].retry = Some(policy);
        }
        self
    }

    /// Override the soft/hard timeout (D2) for the current leading
    /// node(s). Chains like `with_retry`.
    pub fn with_timeout(mut self, timeout: crate::framework::retry::StageTimeout) -> Self {
        for &id in &self.leading {
            self.nodes[id as usize].timeout = Some(timeout);
        }
        self
    }

    /// Branch into two siblings consuming `O`. Both stages take
    /// the leading edge as input; their outputs land in a typed
    /// tuple at the new leading edge. Rejoin via `Plan<(L::Output,
    /// R::Output)>::merge<S>` requiring `S::Input = (L::Output,
    /// R::Output)`.
    pub fn fork<L, R>(
        mut self,
        left: L,
        l_args: L::Args,
        right: R,
        r_args: R::Args,
    ) -> Plan<(L::Output, R::Output), B>
    where
        L: Stage<Input = O> + Compatible<B> + 'static,
        R: Stage<Input = O> + Compatible<B> + 'static,
    {
        let l_id = self.nodes.len() as NodeId;
        let l_args_json = serde_json::to_value(&l_args).expect("Stage::Args serialize");
        let l_canon = CacheHandle::canonical_json_bytes(&l_args_json);
        self.nodes.push(PlanNode {
            id: l_id,
            stage: Arc::new(left),
            args: l_args_json,
            canon_args: l_canon,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        let r_id = self.nodes.len() as NodeId;
        let r_args_json = serde_json::to_value(&r_args).expect("Stage::Args serialize");
        let r_canon = CacheHandle::canonical_json_bytes(&r_args_json);
        self.nodes.push(PlanNode {
            id: r_id,
            stage: Arc::new(right),
            args: r_args_json,
            canon_args: r_canon,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        for &from in &self.leading {
            self.edges.push(PlanEdge { from, to: l_id });
            self.edges.push(PlanEdge { from, to: r_id });
        }
        self.leading = vec![l_id, r_id];
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }

    /// 3-way fork. Same shape as `fork` but with three siblings
    /// rejoining via `Plan<(A, B, C)>::merge`.
    pub fn fork3<SA, SB, SC>(
        mut self,
        a: SA,
        a_args: SA::Args,
        b: SB,
        b_args: SB::Args,
        c: SC,
        c_args: SC::Args,
    ) -> Fork3Plan<SA, SB, SC, B>
    where
        SA: Stage<Input = O> + Compatible<B> + 'static,
        SB: Stage<Input = O> + Compatible<B> + 'static,
        SC: Stage<Input = O> + Compatible<B> + 'static,
    {
        let mut new_ids = Vec::with_capacity(3);
        for (stage, args) in [
            (
                Arc::new(a) as Arc<dyn StageDyn>,
                serde_json::to_value(&a_args).expect("a_args"),
            ),
            (
                Arc::new(b) as Arc<dyn StageDyn>,
                serde_json::to_value(&b_args).expect("b_args"),
            ),
            (
                Arc::new(c) as Arc<dyn StageDyn>,
                serde_json::to_value(&c_args).expect("c_args"),
            ),
        ] {
            let id = self.nodes.len() as NodeId;
            let canon_args = CacheHandle::canonical_json_bytes(&args);
            self.nodes.push(PlanNode {
                id,
                stage,
                args,
                canon_args,
                admission_recipe_args: None,
                admission_scope_args: None,
                retry: None,
                timeout: None,
                priority: None,
                pure: false,
                partition: None,
                seed: None,
                control: Default::default(),
            });
            for &from in &self.leading {
                self.edges.push(PlanEdge { from, to: id });
            }
            new_ids.push(id);
        }
        self.leading = new_ids;
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }
}

impl<A1: Artifact, A2: Artifact, B: TrainingBackend> Plan<(A1, A2), B> {
    /// Merge a forked branch via a stage that consumes the tuple.
    pub fn merge<S>(mut self, stage: S, args: S::Args) -> Plan<S::Output, B>
    where
        S: Stage<Input = (A1, A2)> + Compatible<B> + 'static,
    {
        let id = self.nodes.len() as NodeId;
        let args_json = serde_json::to_value(&args).expect("Stage::Args serialize");
        let canon_args = CacheHandle::canonical_json_bytes(&args_json);
        self.nodes.push(PlanNode {
            id,
            stage: Arc::new(stage),
            args: args_json,
            canon_args,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        for &from in &self.leading {
            self.edges.push(PlanEdge { from, to: id });
        }
        self.leading = vec![id];
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }
}

impl<A1: Artifact, A2: Artifact, A3: Artifact, B: TrainingBackend> Plan<(A1, A2, A3), B> {
    /// Merge a 3-way forked branch.
    pub fn merge3<S>(mut self, stage: S, args: S::Args) -> Plan<S::Output, B>
    where
        S: Stage<Input = (A1, A2, A3)> + Compatible<B> + 'static,
    {
        let id = self.nodes.len() as NodeId;
        let args_json = serde_json::to_value(&args).expect("Stage::Args serialize");
        let canon_args = CacheHandle::canonical_json_bytes(&args_json);
        self.nodes.push(PlanNode {
            id,
            stage: Arc::new(stage),
            args: args_json,
            canon_args,
            admission_recipe_args: None,
            admission_scope_args: None,
            retry: None,
            timeout: None,
            priority: None,
            pure: false,
            partition: None,
            seed: None,
            control: Default::default(),
        });
        for &from in &self.leading {
            self.edges.push(PlanEdge { from, to: id });
        }
        self.leading = vec![id];
        Plan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            leading: self.leading,
            initial: self.initial,
            recipe_args: self.recipe_args,
            _phantom: PhantomData,
        }
    }
}

// Inspection methods (name/n_nodes/topo_order/render_ascii) and the
// executor-facing exec_view live on `CompiledPlan` (the erased
// post-finish form). Use `.into_compiled()` on a `Plan<(), B>` to
// reach them. Keeping both copies would diverge over time; one
// source of truth wins.

/// Borrow-only access for the executor. Avoids exposing
/// `nodes` / `edges` / `initial` as `pub` while still letting the
/// executor walk them. `pub(crate)` on the struct + fields keeps
/// the surface fully internal — no accidental external coupling.
pub(crate) struct ExecView<'a> {
    pub nodes: &'a [PlanNode],
    pub edges: &'a [PlanEdge],
    pub condition_gates: &'a [CompiledConditionGate],
    pub initial: &'a HashMap<NodeId, ErasedArtifact>,
    pub recipe_args: &'a serde_json::Value,
}

impl<B: TrainingBackend> Plan<(), B> {
    /// Erase `B` for catalog storage + heterogeneous dispatch.
    /// Recipe `DEF.compile_fn` closures call this so a single
    /// `RecipeDef` slice can hold compile_fns whose typed plans
    /// span different backends. The runtime `CompiledPlan` carries
    /// the same internal structure — `B` was only PhantomData.
    pub fn into_compiled(self) -> CompiledPlan {
        CompiledPlan {
            name: self.name,
            nodes: self.nodes,
            edges: self.edges,
            initial: self.initial,
            recipe_args: self.recipe_args,
            expansions: Vec::new(),
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            seed: None,
        }
    }
}

#[cfg(test)]
mod tests;
