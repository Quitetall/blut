// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `CompiledPlan`: the executable DAG a `Plan` compiles to, with its
//! fusion, speculation and map-expansion metadata.

use super::*;

/// Optimizer-produced execution grouping. Semantic nodes remain individually
/// addressable so their artifacts, cache keys, status events, and lineage do
/// not change; `members` names the maximal linear subchain an executor may run
/// as one atomic task when its runtime admission policy also permits it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FusedSubchain {
    pub members: Vec<NodeId>,
}

/// Optimizer-produced permission to attempt one conditional target before its
/// selector resolves. Runtime policy may decline this candidate, but may never
/// speculate a node absent from this post-DCE witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpeculationCandidate {
    pub target: NodeId,
}

/// Backend-erased plan, ready for execution. Produced from a
/// `Plan<(), B>` via `into_compiled()` at the recipe catalog
/// boundary. Carries every field the executor needs; the only
/// thing dropped is the compile-time backend witness.
pub struct CompiledPlan {
    pub(crate) name: String,
    pub(crate) nodes: Vec<PlanNode>,
    pub(crate) edges: Vec<PlanEdge>,
    pub(crate) initial: HashMap<NodeId, ErasedArtifact>,
    pub(crate) recipe_args: serde_json::Value,
    /// Typed runtime fan-outs (ADR 0078 `map_output`): when node `parent`
    /// completes with a `list` output, the executor spawns one instance of
    /// `template` per element, seeded with that element. Empty for every plan
    /// that has no map (the common case).
    pub(crate) expansions: Vec<MapExpansion>,
    /// ADR 0102 stage-fusion `Plan -> Plan` witness. Empty unless the
    /// flag-gated optimizer pass identified eligible static subchains.
    pub(crate) fused_subchains: Vec<FusedSubchain>,
    /// ADR 0102 speculative-execution `Plan -> Plan` witness. Empty unless the
    /// default-off optimizer pass certified a pure conditional target.
    pub(crate) speculation_candidates: Vec<SpeculationCandidate>,
    /// Boolean control dependencies. They participate in topological ordering
    /// and plan identity, but never in typed input gathering or node cache keys.
    pub(crate) condition_gates: Vec<CompiledConditionGate>,
    /// The seed [`Self::with_seed`] bound this run to; `None` when unbound.
    /// The executor binds a sub-plan the run spawns to it
    /// ([`Self::with_inherited_seed`]), so a seeded node that exists only at
    /// run time is bound as a static or map-template node is.
    pub(crate) seed: Option<u64>,
}

/// One compiled runtime fan-out (ADR 0078). Attached to a [`CompiledPlan`];
/// the executor consults it on the completion seam.
#[derive(Clone)]
pub(crate) struct MapExpansion {
    /// The node whose `list` output drives the fan-out.
    pub parent: NodeId,
    /// The sub-plan instantiated once per list element (its single root is
    /// seeded with the element instead of the unit graph input).
    pub template: Arc<CompiledTemplate>,
    /// Optional display label; spawned instances are labelled `label[i]`.
    pub label: Option<String>,
    /// ADR 0102 optimizer-owned witness for the conservative bounded pipeline
    /// lane. Authoring never sets this bit; every optimizer run clears it
    /// before re-proving eligibility in the current post-DCE plan.
    pub pipeline: bool,
}

/// A kind-checked map template: like a [`CompiledPlan`] but its single root
/// consumes a list ELEMENT (kind `elem_kind`) supplied at runtime, so it
/// carries no `initial` seeding. Cloned per element at expansion time.
#[derive(Clone)]
pub(crate) struct CompiledTemplate {
    /// The sole root node (0 predecessors), which takes the element.
    pub root: NodeId,
    pub nodes: Vec<PlanNode>,
    pub edges: Vec<PlanEdge>,
    /// The element `KIND` the root consumes (== the parent's element kind).
    pub elem_kind: String,
}

impl CompiledTemplate {
    /// Instantiate this template as a standalone [`CompiledPlan`] (cloning its
    /// nodes/edges). The root's input is supplied at injection time via
    /// `SpawnDelta::root_seeds`, so `initial` is empty. Cheap: `PlanNode`
    /// clones are `Arc`-backed.
    pub(crate) fn instantiate(&self, name: String) -> CompiledPlan {
        // A template always has ≥1 node (its root); the caller pairs this with
        // a `root_seeds` entry, so `initial` is intentionally empty.
        debug_assert!(!self.nodes.is_empty(), "map template must have a root node");
        CompiledPlan {
            name,
            nodes: self.nodes.clone(),
            edges: self.edges.clone(),
            initial: HashMap::new(),
            recipe_args: serde_json::Value::Null,
            expansions: Vec::new(),
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            // The template's seeded nodes were bound with the plan that owns
            // it; the executor binds the instance to the run's seed as it
            // binds every spawned sub-plan.
            seed: None,
        }
    }
}

#[cfg(test)]
impl CompiledPlan {
    /// A plan that is never run, for the tests of what a launch judges: one
    /// stand-in node per entry of `node_args`, carrying it, and one map
    /// template under node 0 whose nodes carry `template_args`.
    pub(crate) fn args_only_for_test(
        recipe_args: serde_json::Value,
        node_args: Vec<serde_json::Value>,
        template_args: Vec<serde_json::Value>,
    ) -> Self {
        let node = |id: NodeId, args: serde_json::Value| PlanNode {
            id,
            stage: Arc::new(crate::checks::Assert),
            args,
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
        };
        let nodes = |all: Vec<serde_json::Value>| -> Vec<PlanNode> {
            all.into_iter()
                .enumerate()
                .map(|(i, args)| node(i as NodeId, args))
                .collect()
        };
        let template = CompiledTemplate {
            root: 0,
            nodes: nodes(template_args),
            edges: Vec::new(),
            elem_kind: "test.element".into(),
        };
        Self {
            name: "args_only".into(),
            nodes: nodes(node_args),
            edges: Vec::new(),
            initial: HashMap::new(),
            recipe_args,
            expansions: vec![MapExpansion {
                parent: 0,
                template: Arc::new(template),
                label: None,
                pipeline: false,
            }],
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            seed: None,
        }
    }
}

/// One value a launch gives a stage ([`CompiledPlan::launch_inputs`]): its
/// origin, the value, and the registered stage it is the args of, if any.
pub(crate) type LaunchInput = (crate::custody::Origin, serde_json::Value, Option<String>);

impl CompiledPlan {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }
    pub fn recipe_args(&self) -> &serde_json::Value {
        &self.recipe_args
    }

    /// Every argument a launch of this plan gives its stages, each with
    /// where it came from (docs/EXPORT_BOUNDARY.md §3.1): the recipe args
    /// (`RecipeArgs`); each node's args, then the trial args it was merged
    /// from (HPO: its admission recipe and scope args), under `Node{id}`;
    /// and each node of each map template, which runs only when its
    /// parent's list arrives, under `Template{expansion, node}` (a template
    /// does not nest). What a launch's custody judges. A node's own args
    /// carry the name of the stage they are the args of; nothing else does.
    pub(crate) fn launch_inputs(&self) -> Vec<LaunchInput> {
        use crate::custody::Origin;
        fn of_node(node: &PlanNode, origin: Origin, all: &mut Vec<LaunchInput>) {
            all.push((
                origin.clone(),
                node.args.clone(),
                Some(node.stage.name().to_string()),
            ));
            for merged in [&node.admission_recipe_args, &node.admission_scope_args]
                .into_iter()
                .flatten()
            {
                all.push((origin.clone(), (**merged).clone(), None));
            }
        }
        let mut all = vec![(Origin::RecipeArgs, self.recipe_args.clone(), None)];
        for node in &self.nodes {
            let id = node.id.to_string();
            of_node(node, Origin::Node { id }, &mut all);
        }
        for (expansion, map) in self.expansions.iter().enumerate() {
            for node in &map.template.nodes {
                let origin = Origin::Template {
                    expansion: expansion.to_string(),
                    node: node.id.to_string(),
                };
                of_node(node, origin, &mut all);
            }
        }
        all
    }

    /// Maximal semantic-node subchains selected by the flag-gated ADR 0102
    /// fusion pass. This is an equivalence/audit witness, not a second authoring
    /// surface: cookbook authors still build ordinary typed stages and plans.
    #[doc(hidden)]
    pub fn fused_subchains(&self) -> impl Iterator<Item = &[NodeId]> {
        self.fused_subchains
            .iter()
            .map(|subchain| subchain.members.as_slice())
    }

    /// Pure conditional targets selected by the default-off ADR 0102
    /// speculation pass. This is an optimizer witness, not an authoring API.
    #[doc(hidden)]
    pub fn speculation_candidates(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.speculation_candidates
            .iter()
            .map(|candidate| candidate.target)
    }

    /// Stable identity of the executable graph excluding the logical
    /// partition key itself. Includes build code, stage-provided external-code
    /// fingerprints, node args, topology, and runtime map templates. The
    /// partition status matrix combines this with source/compiled recipe args
    /// so code drift reads stale exactly as the executor's cache would miss.
    pub fn execution_fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        fn add_node(hasher: &mut Sha256, node: &PlanNode) {
            hasher.update(node.id.to_le_bytes());
            hasher.update(node.stage.name().as_bytes());
            hasher.update([0]);
            hasher.update(node.stage.schema().to_le_bytes());
            hasher.update((node.canon_args.len() as u64).to_le_bytes());
            hasher.update(&node.canon_args);
            if let Some(code) = node.stage.code_fingerprint() {
                hasher.update((code.len() as u64).to_le_bytes());
                hasher.update(code);
            } else {
                hasher.update(0u64.to_le_bytes());
            }
            hasher.update([u8::from(node.pure)]);
            // A bound seed changes the seeded node's cache key, so it changes
            // the execution identity too. Unseeded nodes add no bytes.
            if let Some(seed) = node.seed {
                hasher.update(b"seed");
                hasher.update(seed.to_le_bytes());
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(b"blut.plan.execution.v2");
        hasher.update(crate::framework::code_identity::current_digest());
        for node in &self.nodes {
            add_node(&mut hasher, node);
        }
        // The run's seed also binds the sub-plans it spawns, which the nodes
        // above do not show. An unbound plan adds no bytes.
        if let Some(seed) = self.seed {
            hasher.update(b"blut.plan.seed.v1");
            hasher.update(seed.to_le_bytes());
        }
        for edge in &self.edges {
            hasher.update(edge.from.to_le_bytes());
            hasher.update(edge.to.to_le_bytes());
        }
        if !self.condition_gates.is_empty() {
            hasher.update(b"blut.condition-gates.v1");
            hasher.update((self.condition_gates.len() as u64).to_le_bytes());
            for gate in &self.condition_gates {
                hasher.update(gate.condition.to_le_bytes());
                hasher.update(gate.target.to_le_bytes());
                hasher.update([u8::from(gate.when)]);
            }
        }
        for expansion in &self.expansions {
            hasher.update(expansion.parent.to_le_bytes());
            for node in &expansion.template.nodes {
                add_node(&mut hasher, node);
            }
            for edge in &expansion.template.edges {
                hasher.update(edge.from.to_le_bytes());
                hasher.update(edge.to.to_le_bytes());
            }
        }
        faster_hex::hex_string(&hasher.finalize())
    }

    /// Bind this compiled run to one partition cell.
    ///
    /// Partition identity is attached to every node, including nodes inside
    /// runtime map templates, so no stage can reuse an artifact produced for a
    /// different cell. Plans default to `None`, which emits no new cache-key
    /// bytes and preserves the exact pre-partition behavior.
    pub fn with_partition(mut self, partition: blut_types::partition::PartitionKey) -> Self {
        for node in &mut self.nodes {
            node.partition = Some(partition.clone());
        }
        for expansion in &mut self.expansions {
            for node in &mut Arc::make_mut(&mut expansion.template).nodes {
                node.partition = Some(partition.clone());
            }
        }
        self
    }

    /// Bind this compiled run to `seed`.
    ///
    /// Every node whose stage declares
    /// [`Determinism::Seeded`](blut_types::semantics::Determinism::Seeded)
    /// for its args, map templates included, runs with `seed` as
    /// `StageContext::seed`, and `seed` is folded into its cache key after the
    /// partition: two seeds are two cache entries and the same seed hits. Other
    /// nodes are left alone, so their keys do not change with the seed. A plan
    /// never bound keys its seeded nodes with no seed bytes at all.
    ///
    /// A sub-plan the run spawns (a control policy's `Spawn`: HPO, PBT, TPE) is
    /// bound to `seed` too, unless the policy bound it to a seed of its own.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.bind_seeded_nodes(seed, true);
        self.seed = Some(seed);
        self
    }

    /// Bind the seeded nodes this plan has not bound yet, map templates
    /// included, to `seed`; a node already bound keeps its seed. The executor
    /// applies this to a sub-plan a run spawns, with the run's seed, so a
    /// policy that built its sub-plan unbound gets the run's seed and one
    /// that bound its own keeps it.
    pub(crate) fn with_inherited_seed(mut self, seed: u64) -> Self {
        self.bind_seeded_nodes(seed, false);
        self
    }

    fn bind_seeded_nodes(&mut self, seed: u64, rebind: bool) {
        let bind = |node: &mut PlanNode| {
            if (rebind || node.seed.is_none())
                && node
                    .stage
                    .semantics_erased(&node.args)
                    .determinism
                    .is_seeded()
            {
                node.seed = Some(seed);
            }
        };
        self.nodes.iter_mut().for_each(bind);
        for expansion in &mut self.expansions {
            Arc::make_mut(&mut expansion.template)
                .nodes
                .iter_mut()
                .for_each(bind);
        }
    }

    /// The seed each seeded node was bound to by [`Self::with_seed`], as
    /// `(node id, seed)` in node order. Empty when the plan has no seeded node
    /// or was never bound.
    pub fn seeds(&self) -> Vec<(NodeId, u64)> {
        self.nodes
            .iter()
            .filter_map(|node| node.seed.map(|seed| (node.id, seed)))
            .collect()
    }

    /// Range-scoped variant of [`Self::max_declared_envelope`] — the largest
    /// declared envelope among TOP-LEVEL nodes whose id falls in `range`, plus
    /// any map template whose parent does (ADR 0133: per-TRIAL admission for a
    /// merged HPO plan, so a small trial is never billed the biggest trial's
    /// envelope).
    pub(crate) fn max_declared_envelope_in(
        &self,
        range: std::ops::Range<NodeId>,
    ) -> Option<(String, blut_types::envelope::ResourceEnvelope)> {
        let mut best: Option<(String, blut_types::envelope::ResourceEnvelope)> = None;
        let mut consider = |n: &PlanNode| {
            let e = n.stage.resource_envelope(&n.args);
            if e.is_declared() && best.as_ref().is_none_or(|(_, b)| e.ram_bytes > b.ram_bytes) {
                best = Some((n.stage.name().to_string(), e));
            }
        };
        for n in self.nodes.iter().filter(|n| range.contains(&n.id)) {
            consider(n);
        }
        for x in self.expansions.iter().filter(|x| range.contains(&x.parent)) {
            for n in &x.template.nodes {
                consider(n);
            }
        }
        best
    }

    /// The largest-RAM DECLARED envelope in the plan (nodes + map templates),
    /// with its stage name — the seam's input to launch admission (ADR 0133
    /// incr 2b). `None` when no node declares (the JSON fallback applies).
    pub(crate) fn max_declared_envelope(
        &self,
    ) -> Option<(String, blut_types::envelope::ResourceEnvelope)> {
        fn scan(
            nodes: &[PlanNode],
            best: &mut Option<(String, blut_types::envelope::ResourceEnvelope)>,
        ) {
            for n in nodes {
                let e = n.stage.resource_envelope(&n.args);
                if e.is_declared() && best.as_ref().is_none_or(|(_, b)| e.ram_bytes > b.ram_bytes) {
                    *best = Some((n.stage.name().to_string(), e));
                }
            }
        }
        let mut best = None;
        scan(&self.nodes, &mut best);
        for x in &self.expansions {
            scan(&x.template.nodes, &mut best);
        }
        best
    }

    /// Generic pre-launch resource envelope derived from the plan's typed stage
    /// declarations, in whole GiB of the legacy `memory_gib_for` with a 2 GiB
    /// floor. The maximum single-stage ask: used by the runtime-spawn guard (a
    /// sub-plan whose largest declared stage exceeds the whole-job RAM
    /// reservation is rejected, never silently clamped). The engine never
    /// infers domain meaning from recipe JSON keys. Launch admission and
    /// `recipe run --dry-run` bill the byte-granular
    /// [`Self::max_declared_envelope`] instead.
    pub(crate) fn declared_footprint(&self) -> crate::broker::Footprint {
        fn visit(nodes: &[PlanNode], ram_gib: &mut u32, vram_mib: &mut u64) {
            for node in nodes {
                *ram_gib = (*ram_gib).max(node.stage.memory_gib_for(&node.args));
                *vram_mib = (*vram_mib).max(node.stage.gpu_request(&node.args).min_vram_mib);
            }
        }

        let mut ram_gib = 0;
        let mut vram_mib = 0;
        visit(&self.nodes, &mut ram_gib, &mut vram_mib);
        for expansion in &self.expansions {
            visit(&expansion.template.nodes, &mut ram_gib, &mut vram_mib);
        }
        crate::broker::Footprint {
            ram_bytes: u64::from(ram_gib.max(2)).saturating_mul(crate::broker::footprint::GIB),
            vram_mib,
        }
    }

    /// The plan's runtime `map_output` expansions (ADR 0078). Crate-internal
    /// (the executor + tests read it); empty for a plain DAG.
    pub(crate) fn expansions(&self) -> &[MapExpansion] {
        &self.expansions
    }

    /// Boolean control gates in compiled node-id space. This hidden read-only
    /// surface is intended for execution/status tooling, not plan authoring.
    #[doc(hidden)]
    pub fn condition_gates(&self) -> impl Iterator<Item = (NodeId, NodeId, bool)> + '_ {
        self.condition_gates
            .iter()
            .map(|gate| (gate.condition, gate.target, gate.when))
    }

    pub(crate) fn has_condition_gates(&self) -> bool {
        !self.condition_gates.is_empty()
    }

    /// Replace the recipe-args provenance blob (audit-only; the executor uses
    /// each node's own args, never this). Used by the CLI to stamp richer
    /// provenance — e.g. a `.star` script's path + fingerprint — onto a plan
    /// compiled from a `PlanSpec`.
    pub fn override_recipe_args(mut self, recipe_args: serde_json::Value) -> Self {
        self.recipe_args = recipe_args;
        self
    }

    pub fn render_ascii(&self) -> Result<String, crate::framework::error::PlanError> {
        let order = self.topo_order()?;
        let mut out = String::new();
        out.push_str(&format!(
            "plan: {} ({} nodes, {} edges)\n",
            self.name,
            self.nodes.len(),
            self.edges.len()
        ));
        for (idx, &node_id) in order.iter().enumerate() {
            let stage = &self.nodes[node_id as usize].stage;
            let preds: Vec<u32> = self
                .edges
                .iter()
                .filter(|e| e.to == node_id)
                .map(|e| e.from)
                .collect();
            let preds_str = if preds.is_empty() {
                String::from("─")
            } else {
                preds
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            out.push_str(&format!(
                "  [{idx:>2}] {:<24} <- {preds_str}\n",
                stage.name()
            ));
        }
        Ok(out)
    }

    pub fn topo_order(&self) -> Result<Vec<NodeId>, crate::framework::error::PlanError> {
        let n = self.nodes.len();
        if n == 0 {
            return Err(crate::framework::error::PlanError::Empty);
        }
        let mut indeg: Vec<u32> = vec![0; n];
        for e in &self.edges {
            indeg[e.to as usize] += 1;
        }
        for gate in &self.condition_gates {
            indeg[gate.target as usize] += 1;
        }
        let mut adj: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        for e in &self.edges {
            adj[e.from as usize].push(e.to);
        }
        for gate in &self.condition_gates {
            adj[gate.condition as usize].push(gate.target);
        }
        let mut ready: std::collections::VecDeque<NodeId> = (0..n as NodeId)
            .filter(|&i| indeg[i as usize] == 0)
            .collect();
        let mut order = Vec::with_capacity(n);
        while let Some(id) = ready.pop_front() {
            order.push(id);
            for &next in &adj[id as usize] {
                let d = &mut indeg[next as usize];
                *d -= 1;
                if *d == 0 {
                    ready.push_back(next);
                }
            }
        }
        if order.len() != n {
            let offender = (0..n as NodeId)
                .find(|&i| indeg[i as usize] > 0)
                .unwrap_or(0);
            return Err(crate::framework::error::PlanError::Cycle(offender));
        }
        Ok(order)
    }

    pub(crate) fn exec_view(&self) -> ExecView<'_> {
        ExecView {
            nodes: &self.nodes,
            edges: &self.edges,
            condition_gates: &self.condition_gates,
            initial: &self.initial,
            recipe_args: &self.recipe_args,
        }
    }

    /// Move the structural pieces out for a runtime `Spawn` injection — the
    /// executor relabels these into the running graph. (`recipe_args`/`name` are
    /// dropped; a spawned sub-plan's args live in its own nodes.)
    #[allow(clippy::type_complexity)]
    pub(crate) fn into_parts(
        self,
    ) -> Result<
        (
            Vec<PlanNode>,
            Vec<PlanEdge>,
            HashMap<NodeId, ErasedArtifact>,
        ),
        crate::framework::error::PlanError,
    > {
        if !self.condition_gates.is_empty() {
            return Err(crate::framework::error::PlanError::Other(
                "runtime Spawn injection does not support conditional sub-plans".into(),
            ));
        }
        Ok((self.nodes, self.edges, self.initial))
    }

    /// Serializable plan STRUCTURE for the DAG backend (v0.20): nodes laid out
    /// in topological order so each node's `idx` equals the `node_idx` the
    /// executor stamps on its `StageEvent`s, and edges remapped to those topo
    /// indices. Persisted at launch as `<job_dir>/plan.json`; the live status is
    /// joined in by [`crate::framework::graph::graph_snapshot`]. Errors only on a
    /// cyclic/empty plan (which would also fail execution).
    pub fn graph_structure(
        &self,
    ) -> Result<crate::framework::graph::PlanGraph, crate::framework::error::PlanError> {
        use crate::framework::graph::{
            PlanGraph, PlanGraphConditionGate, PlanGraphEdge, PlanGraphNode,
        };
        let order = self.topo_order()?;
        // NodeId → topo position (the inverse of `order`).
        let mut pos = vec![0usize; self.nodes.len()];
        for (p, &nid) in order.iter().enumerate() {
            pos[nid as usize] = p;
        }
        let nodes = order
            .iter()
            .enumerate()
            .map(|(p, &nid)| {
                let node = &self.nodes[nid as usize];
                PlanGraphNode {
                    idx: p,
                    stage_name: node.stage.name().to_string(),
                    args_summary: crate::framework::graph::summarize_args(&node.args),
                    label: node.stage.node_label_erased(&node.args),
                    needs: node.control.needs.clone(),
                }
            })
            .collect();
        let edges = self
            .edges
            .iter()
            .map(|e| PlanGraphEdge {
                from: pos[e.from as usize],
                to: pos[e.to as usize],
            })
            .collect();
        let condition_gates = self
            .condition_gates
            .iter()
            .map(|gate| PlanGraphConditionGate {
                condition: pos[gate.condition as usize],
                target: pos[gate.target as usize],
                when: gate.when,
            })
            .collect();
        Ok(PlanGraph {
            name: self.name.clone(),
            nodes,
            edges,
            condition_gates,
        })
    }

    /// Merge N independent compiled plans into one (HPO fan-out, v0.20). Each
    /// component becomes a disjoint connected sub-graph with its node ids offset
    /// by the running total, so the executor runs all N in parallel (up to the
    /// concurrency cap), gated by the GPU semaphore + memory-admission admission
    /// exactly as today. The merged `recipe_args` is the supplied `base_args`
    /// for job provenance, while each component's defaulted recipe args are
    /// retained privately on its nodes for admission-only launch drivers that
    /// the stage intentionally omits from cache-keyed args. Returns `(merged,
    /// node_offsets)` where `node_offsets[i]` is the first global node id of
    /// component `i` — the caller maps trial → node range with it. Empty
    /// `components` yields an empty plan (the caller guards against launching
    /// it).
    pub fn from_components(
        name: String,
        base_args: serde_json::Value,
        components: Vec<CompiledPlan>,
    ) -> (CompiledPlan, Vec<NodeId>) {
        // Components bound to one seed make a run bound to it. Components
        // bound to different seeds (or some to none) have no one seed to hand
        // a spawned sub-plan; each component's nodes keep their own.
        let seed = components
            .first()
            .and_then(|first| first.seed)
            .filter(|seed| components.iter().all(|comp| comp.seed == Some(*seed)));
        let mut nodes: Vec<PlanNode> = Vec::new();
        let mut edges: Vec<PlanEdge> = Vec::new();
        let mut condition_gates: Vec<CompiledConditionGate> = Vec::new();
        let mut initial: HashMap<NodeId, ErasedArtifact> = HashMap::new();
        let mut node_offsets: Vec<NodeId> = Vec::with_capacity(components.len());
        let mut offset: NodeId = 0;
        for comp in components {
            node_offsets.push(offset);
            let admission_recipe_args = Arc::new(comp.recipe_args.clone());
            let admission_scope_args = Arc::clone(&admission_recipe_args);
            let comp_nodes = comp.nodes;
            let n = comp_nodes.len() as NodeId;
            for mut node in comp_nodes {
                node.id += offset;
                if node.admission_recipe_args.is_none() {
                    node.admission_recipe_args = Some(Arc::clone(&admission_recipe_args));
                }
                node.admission_scope_args = Some(Arc::clone(&admission_scope_args));
                nodes.push(node);
            }
            for e in comp.edges {
                edges.push(PlanEdge {
                    from: e.from + offset,
                    to: e.to + offset,
                });
            }
            for gate in comp.condition_gates {
                condition_gates.push(CompiledConditionGate {
                    condition: gate.condition + offset,
                    target: gate.target + offset,
                    when: gate.when,
                });
            }
            for (id, art) in comp.initial {
                initial.insert(id + offset, art);
            }
            offset += n;
        }
        (
            CompiledPlan {
                name,
                nodes,
                edges,
                initial,
                recipe_args: base_args,
                // Merged components (HPO fan-out) carry no map expansions.
                expansions: Vec::new(),
                // Optimization runs after component assembly; never preserve
                // component-local ids as if they were global fusion groups.
                fused_subchains: Vec::new(),
                speculation_candidates: Vec::new(),
                condition_gates,
                seed,
            },
            node_offsets,
        )
    }

    /// Build a LINEAR erased plan from a chain of `(stage, args)` — the
    /// DECLARATIVE (`.toml`) path (Phase G / C3). The typed [`Plan`] builder
    /// proves stage wiring at COMPILE time; a `.toml` recipe is loaded at
    /// RUNTIME with a dynamic stage list, so this checks the same contract at
    /// runtime via `StageDyn::input_kind()`/`output_kind()`:
    ///
    ///   * the FIRST stage must be graph-input (`input_kind() == "()"`), and
    ///   * each stage's `output_kind()` must equal the next's `input_kind()`.
    ///
    /// A break is a clear [`crate::framework::error::PlanError::Other`]. Edges
    /// form the linear chain
    /// `0→1→…→n-1`; node 0 receives the unit graph-input artifact, exactly as
    /// [`Plan::start`] does. The produced [`CompiledPlan`] runs through the
    /// SAME executor as a compiled recipe (the executor only ever sees erased
    /// `Arc<dyn StageDyn>` nodes).
    pub fn from_erased_chain(
        name: impl Into<String>,
        recipe_args: serde_json::Value,
        chain: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
    ) -> Result<CompiledPlan, crate::framework::error::PlanError> {
        use crate::framework::error::PlanError;
        let name = name.into();
        if chain.is_empty() {
            return Err(PlanError::Empty);
        }
        // The first stage must take the unit graph input. (Errors name the
        // STAGES/kinds only — the caller adds recipe context.)
        let first_in = chain[0].0.input_kind();
        // An any_upstream stage accepts any predecessor set, the empty one
        // included (docs/GENERAL_RUNNER.md, any_upstream fan-in).
        if first_in != <() as Artifact>::KIND
            && first_in != crate::framework::upstream::ANY_UPSTREAM_KIND
        {
            return Err(PlanError::Other(format!(
                "first stage '{}' must be graph-input (input_kind \"()\"), but it \
                 expects '{first_in}'",
                chain[0].0.name()
            )));
        }
        // Consecutive kind contract: out(i) == in(i+1).
        for pair in chain.windows(2) {
            let out = pair[0].0.output_kind();
            let inp = pair[1].0.input_kind();
            if inp != crate::framework::upstream::ANY_UPSTREAM_KIND && out != inp {
                return Err(PlanError::Other(format!(
                    "kind-chain break — stage '{}' outputs '{out}' but the next stage \
                     '{}' expects '{inp}'",
                    pair[0].0.name(),
                    pair[1].0.name()
                )));
            }
        }
        // Args are checked now, not when each node is reached: a bad argument
        // to the last stage used to surface only after every earlier stage
        // had run.
        for (i, (stage, args)) in chain.iter().enumerate() {
            stage.check_args(args).map_err(|e| {
                PlanError::Other(format!("stage '{}' (node {i}): {e}", stage.name()))
            })?;
        }
        let mut nodes: Vec<PlanNode> = Vec::with_capacity(chain.len());
        let mut edges: Vec<PlanEdge> = Vec::new();
        for (i, (stage, args)) in chain.into_iter().enumerate() {
            let id = i as NodeId;
            let canon_args = CacheHandle::canonical_json_bytes(&args);
            nodes.push(PlanNode {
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
            if i > 0 {
                edges.push(PlanEdge {
                    from: (i - 1) as NodeId,
                    to: id,
                });
            }
        }
        let mut initial: HashMap<NodeId, ErasedArtifact> = HashMap::new();
        let unit = ErasedArtifact::from_typed(&())
            .map_err(|e| PlanError::Other(format!("encode unit graph input: {e}")))?;
        initial.insert(0, unit);
        Ok(CompiledPlan {
            name,
            nodes,
            edges,
            initial,
            recipe_args,
            expansions: Vec::new(),
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            seed: None,
        })
    }

    /// Apply PlanSpec v1.1 per-node execution overrides (ADR 0088). `overrides`
    /// aligns with `nodes` by index; a `Some` retry/timeout REPLACES the stage's
    /// own default, a `None` leaves it. Execution-control only — node cache keys
    /// are untouched (they are over stage code + args + input, never retry/timeout).
    pub(crate) fn apply_execution_overrides(&mut self, overrides: &[ExecutionOverrides]) {
        debug_assert_eq!(
            overrides.len(),
            self.nodes.len(),
            "execution overrides must align 1:1 with nodes"
        );
        for (node, ov) in self.nodes.iter_mut().zip(overrides) {
            if ov.retry.is_some() {
                node.retry = ov.retry;
            }
            if ov.timeout.is_some() {
                node.timeout = ov.timeout;
            }
            if ov.priority.is_some() {
                node.priority = ov.priority;
            }
            node.pure = ov.pure;
            node.control = ov.control.clone();
        }
        // `pure` is an input to optimizer-owned speculation eligibility. A
        // caller mutating overrides after optimization must not retain a stale
        // witness for the old declaration.
        self.speculation_candidates.clear();
    }

    /// Give every node that declares no host needs the launch-wide default
    /// (`--needs`). Nodes with their own `needs` keep them. Execution metadata
    /// only: cache keys and the plan hash are unchanged.
    pub(crate) fn apply_default_needs(&mut self, needs: &blut_types::admission::ResourceNeeds) {
        for node in &mut self.nodes {
            if node.control.needs.is_none() {
                node.control.needs = Some(needs.clone());
            }
        }
    }

    /// Build an ARBITRARY-topology erased plan from `nodes` + `edges` — the
    /// typed dynamic-DAG path (ADR 0078). This is `from_erased_chain`
    /// generalized from a linear chain to a full DAG: it extends the same
    /// runtime kind-check guarantee to fork/merge/map topologies so a
    /// `PlanSpec` authored by a Starlark script or raw JSON is checked before
    /// it runs. Nodes get dense ids `0..n` in slice order; `edges` are
    /// `(producer_index, consumer_index)` and their **insertion order is the
    /// tuple element order** the executor's `gather_input` will assemble for a
    /// merge node.
    ///
    /// Per-node kind contract (checked before any execution):
    ///   * a node with 0 predecessors (a graph source) must be graph-input
    ///     (`input_kind() == "()"`) and is seeded the unit artifact;
    ///   * a node with 1 predecessor must have `input_kind()` equal to that
    ///     predecessor's `output_kind()`;
    ///   * a node with N ≥ 2 predecessors must take `tuple<N>` (element kinds
    ///     are re-verified at `decode_erased`, exactly as the typed `merge`
    ///     path relies on — this checks arity here).
    ///
    /// A break is a precise [`crate::framework::error::PlanError`] naming the
    /// offending stage(s)/kinds; a cycle or empty plan is rejected too (reusing
    /// [`Self::topo_order`]). Never
    /// panics on bad input — every malformed graph is a typed `Err`.
    /// `from_erased_chain` is left untouched (the declarative TOML path keeps
    /// its own byte-equal test surface).
    pub fn from_erased_graph(
        name: impl Into<String>,
        recipe_args: serde_json::Value,
        nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
        edges: Vec<(NodeId, NodeId)>,
    ) -> Result<CompiledPlan, crate::framework::error::PlanError> {
        use crate::framework::error::PlanError;
        let name = name.into();
        let n = nodes.len();
        if n == 0 {
            return Err(PlanError::Empty);
        }
        // Edge endpoints must be in range (a dangling index is caught here,
        // not by a later panic on `nodes[idx]`), and no edge may repeat (a
        // duplicate would give a merge two copies of one producer instead of
        // distinct tuple elements).
        let mut seen_edges = std::collections::HashSet::new();
        for &(from, to) in &edges {
            if from as usize >= n || to as usize >= n {
                return Err(PlanError::EdgeOutOfRange {
                    from,
                    to,
                    n_nodes: n,
                });
            }
            if !seen_edges.insert((from, to)) {
                return Err(PlanError::DuplicateEdge { from, to });
            }
        }
        // Predecessors per node, in EDGE-INSERTION order (= tuple element
        // order the executor assembles — keep this in lockstep with
        // `gather_input`).
        let mut preds: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        for &(from, to) in &edges {
            preds[to as usize].push(from);
        }
        // Kind-check every node against its predecessor set.
        for (id, (stage, _)) in nodes.iter().enumerate() {
            let in_kind = stage.input_kind();
            // An any_upstream stage accepts any predecessor set (zero to N, of
            // any kinds); every other stage keeps the checks below.
            if in_kind == crate::framework::upstream::ANY_UPSTREAM_KIND {
                continue;
            }
            match preds[id].as_slice() {
                [] => {
                    if in_kind != <() as Artifact>::KIND {
                        return Err(PlanError::RootNotGraphInput {
                            stage: stage.name().to_string(),
                            got: in_kind.to_string(),
                        });
                    }
                }
                [only] => {
                    let out_kind = nodes[*only as usize].0.output_kind();
                    if out_kind != in_kind {
                        return Err(PlanError::KindBreak {
                            from_stage: nodes[*only as usize].0.name().to_string(),
                            out_kind: out_kind.to_string(),
                            to_stage: stage.name().to_string(),
                            in_kind: in_kind.to_string(),
                        });
                    }
                }
                many => {
                    let k = many.len();
                    if in_kind != fan_in_kind(k) {
                        return Err(PlanError::BadMergeArity {
                            stage: stage.name().to_string(),
                            expected_kind: in_kind.to_string(),
                            got: k,
                        });
                    }
                }
            }
        }
        // Materialize. Ids are dense `0..n` by slice position; each source is
        // seeded the unit graph input exactly as `from_erased_chain` seeds
        // node 0.
        let mut plan_nodes: Vec<PlanNode> = Vec::with_capacity(n);
        let mut initial: HashMap<NodeId, ErasedArtifact> = HashMap::new();
        for (i, (stage, args)) in nodes.into_iter().enumerate() {
            let id = i as NodeId;
            let canon_args = CacheHandle::canonical_json_bytes(&args);
            if preds[i].is_empty() {
                let unit = ErasedArtifact::from_typed(&())
                    .map_err(|e| PlanError::Other(format!("encode unit graph input: {e}")))?;
                initial.insert(id, unit);
            }
            plan_nodes.push(PlanNode {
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
        }
        let plan_edges: Vec<PlanEdge> = edges
            .into_iter()
            .map(|(from, to)| PlanEdge { from, to })
            .collect();
        let plan = CompiledPlan {
            name,
            nodes: plan_nodes,
            edges: plan_edges,
            initial,
            recipe_args,
            expansions: Vec::new(),
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            seed: None,
        };
        // Reject cycles (reuses the Kahn walk + `PlanError::Cycle`).
        plan.topo_order()?;
        Ok(plan)
    }

    /// Attach runtime `map_output` expansions (ADR 0078). Builder used by
    /// `PlanSpec::compile` after `from_erased_graph`; every other path leaves
    /// `expansions` empty.
    pub(crate) fn with_expansions(mut self, expansions: Vec<MapExpansion>) -> Self {
        self.fused_subchains.clear();
        self.speculation_candidates.clear();
        self.expansions = expansions;
        self
    }

    /// Attach already kind-checked boolean control gates and validate the
    /// resulting combined data/control graph before it can reach execution.
    pub(crate) fn with_condition_gates(
        mut self,
        condition_gates: Vec<CompiledConditionGate>,
    ) -> Result<Self, crate::framework::error::PlanError> {
        let n = self.nodes.len();
        for gate in &condition_gates {
            if gate.condition as usize >= n || gate.target as usize >= n {
                return Err(crate::framework::error::PlanError::EdgeOutOfRange {
                    from: gate.condition,
                    to: gate.target,
                    n_nodes: n,
                });
            }
        }
        self.fused_subchains.clear();
        self.speculation_candidates.clear();
        self.condition_gates = condition_gates;
        self.topo_order()?;
        Ok(self)
    }

    /// Compile a map TEMPLATE (ADR 0078): an arbitrary-topology sub-plan whose
    /// SINGLE root consumes a list element of kind `elem_kind` (supplied at
    /// runtime, so no `initial` seeding). Kind-checks exactly like
    /// `from_erased_graph` except the root takes `elem_kind` instead of the
    /// unit graph input, and there must be exactly one root (the element
    /// consumer). Returns a [`CompiledTemplate`] the executor clones per list
    /// element.
    pub(crate) fn from_erased_template(
        elem_kind: &str,
        nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
        edges: Vec<(NodeId, NodeId)>,
    ) -> Result<CompiledTemplate, crate::framework::error::PlanError> {
        use crate::framework::error::PlanError;
        let n = nodes.len();
        if n == 0 {
            return Err(PlanError::Empty);
        }
        let mut seen_edges = std::collections::HashSet::new();
        for &(from, to) in &edges {
            if from as usize >= n || to as usize >= n {
                return Err(PlanError::EdgeOutOfRange {
                    from,
                    to,
                    n_nodes: n,
                });
            }
            if !seen_edges.insert((from, to)) {
                return Err(PlanError::DuplicateEdge { from, to });
            }
        }
        let mut preds: Vec<Vec<NodeId>> = vec![Vec::new(); n];
        for &(from, to) in &edges {
            preds[to as usize].push(from);
        }
        // Kind-check; collect the root(s).
        let mut roots: Vec<NodeId> = Vec::new();
        for (id, (stage, _)) in nodes.iter().enumerate() {
            let in_kind = stage.input_kind();
            // An any_upstream stage accepts any predecessor set; as a root it
            // receives the element as its single member.
            if in_kind == crate::framework::upstream::ANY_UPSTREAM_KIND {
                if preds[id].is_empty() {
                    roots.push(id as NodeId);
                }
                continue;
            }
            match preds[id].as_slice() {
                [] => {
                    // A template root consumes the ELEMENT, not `()`.
                    if in_kind != elem_kind {
                        return Err(PlanError::KindBreak {
                            from_stage: format!("<list element '{elem_kind}'>"),
                            out_kind: elem_kind.to_string(),
                            to_stage: stage.name().to_string(),
                            in_kind: in_kind.to_string(),
                        });
                    }
                    roots.push(id as NodeId);
                }
                [only] => {
                    let out_kind = nodes[*only as usize].0.output_kind();
                    if out_kind != in_kind {
                        return Err(PlanError::KindBreak {
                            from_stage: nodes[*only as usize].0.name().to_string(),
                            out_kind: out_kind.to_string(),
                            to_stage: stage.name().to_string(),
                            in_kind: in_kind.to_string(),
                        });
                    }
                }
                many => {
                    let k = many.len();
                    if in_kind != fan_in_kind(k) {
                        return Err(PlanError::BadMergeArity {
                            stage: stage.name().to_string(),
                            expected_kind: in_kind.to_string(),
                            got: k,
                        });
                    }
                }
            }
        }
        // Exactly one root — the element feeds a single consumer.
        if roots.len() != 1 {
            return Err(PlanError::Other(format!(
                "a map template must have exactly one root (the element consumer), found {}",
                roots.len()
            )));
        }
        let root = roots[0];
        let plan_nodes: Vec<PlanNode> = nodes
            .into_iter()
            .enumerate()
            .map(|(i, (stage, args))| PlanNode {
                id: i as NodeId,
                canon_args: CacheHandle::canonical_json_bytes(&args),
                stage,
                args,
                admission_recipe_args: None,
                admission_scope_args: None,
                retry: None,
                timeout: None,
                priority: None,
                pure: false,
                partition: None,
                seed: None,
                control: Default::default(),
            })
            .collect();
        let plan_edges: Vec<PlanEdge> = edges
            .into_iter()
            .map(|(from, to)| PlanEdge { from, to })
            .collect();
        // Acyclicity: reuse the CompiledPlan Kahn walk on a throwaway.
        let probe = CompiledPlan {
            name: String::new(),
            nodes: plan_nodes.clone(),
            edges: plan_edges.clone(),
            initial: HashMap::new(),
            recipe_args: serde_json::Value::Null,
            expansions: Vec::new(),
            fused_subchains: Vec::new(),
            speculation_candidates: Vec::new(),
            condition_gates: Vec::new(),
            seed: None,
        };
        probe.topo_order()?;
        Ok(CompiledTemplate {
            root,
            nodes: plan_nodes,
            edges: plan_edges,
            elem_kind: elem_kind.to_string(),
        })
    }
}
