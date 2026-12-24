// SPDX-License-Identifier: AGPL-3.0-or-later
//! The compiler: graph validation, kernel selection and the global search over
//! physical plans.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::ToString;
use alloc::vec::Vec;

use super::contracts::{
    GraphContract, descriptor_layouts_compatible, invocation_contract_satisfies,
    port_contract_satisfies,
};
use super::error::CompileError;
use super::feedback::{align_feedback_layouts, feedback_physical_compatible, lower_feedback};
use super::fusion::{FusionScope, fused_alternatives};
use super::identity::{hash_graph, hash_plan};
use super::lower::{PhysicalLowering, PhysicalSearchLimits, SearchSpent, lower_physical_plan};
use super::passes::{propagate_contracts, topological_order};
use super::ports::PortIndex;
use super::registry::KernelRegistry;
use super::subgraph::{SubgraphBudget, validate_subgraph_lowering, validate_subgraph_path};
use crate::model::{
    AuthorizedPlan, BufferPlan, CompiledNode, CompiledPlan, ExecutionRealm, Graph, GraphId,
    KernelDescriptor, KernelId, NodeDescriptor, NodeId, PlanId, StateScope, Target,
};

pub struct Compiler<'a> {
    registry: &'a KernelRegistry,
    realm: ExecutionRealm,
    max_peak_bytes: u64,
    fuse: bool,
    limits: CompileLimits,
}

/// Bounds on one compilation. Every search budget here is spent across the
/// whole `compile` call, never reset per kernel assignment or per candidate, so
/// a graph cannot multiply its way past one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileLimits {
    /// Kernel assignments times fusion-partition candidates per assignment.
    pub max_search_states: usize,
    /// Layout-conversion search states, summed over every route of every
    /// candidate lowering.
    pub max_conversion_states: usize,
    /// Region states charged, summed over every candidate lowering. Each
    /// candidate costs one per semantic step it would have. Every candidate
    /// after the compile's first also costs one per port the graph's nodes
    /// declare and one per edge, feedback edge and invocation input of the
    /// graph: what lowering it walks. Its regions copy their node types'
    /// ports, at most every port of the graph's nodes; it binds every edge
    /// and invocation input, each to a port found through an index built once
    /// per compile; and its kernel assignment aligns every feedback edge. The
    /// first candidate's walk is not charged: like checking the graph's edges
    /// before the search, it is done once per compile, and `max_semantic_nodes`
    /// and the ports of the registry's node types bound it (each input port
    /// is bound at most once). A compile with no search (one kernel per node,
    /// nothing to fuse) is charged its regions alone, at most one per node, so
    /// any graph within `max_semantic_nodes` fits a budget at least as large.
    ///
    /// Lowering a candidate takes time linear in its regions and its walk, up
    /// to a logarithmic factor, which for every candidate after the first is
    /// what it is charged. A region stands for at most as many nodes as the
    /// longest registered fused kernel implements, and copies only what the
    /// registry declares for its kernel and node types (names, port
    /// contracts, the lowering), never an instance's configuration, which
    /// only the selected plan receives. The fused kernels that may start a
    /// region at each node are found once per compile, among the registered
    /// fused kernels whose first node type is that node's. So this bounds the
    /// search's work by what it charges, with the registry's declarations
    /// (how many nodes its fused kernels implement, its node types' port
    /// contracts) as the only other factor.
    pub max_region_states: usize,
    pub max_semantic_nodes: usize,
    /// Labels in the graph's own contract: its `required_proofs` and `policy`
    /// entries, counted together. The semantic pass holds a set of labels at
    /// every node's input and output, one bit per distinct label, and solves
    /// a feedback cycle one proof label at a time, so this bounds both.
    pub max_contract_labels: usize,
    /// Bytes of those labels, summed. Each label is stored once, whatever the
    /// graph's size.
    pub max_contract_bytes: usize,
    pub max_steps: usize,
    pub max_buffers: usize,
    pub max_subgraph_depth: usize,
    pub max_subgraph_entries: usize,
    pub max_feedback_edges: usize,
    pub max_persistent_state_bytes: u64,
}

pub(super) type LoweredCandidate = (
    u64,
    usize,
    Vec<KernelId>,
    Vec<CompiledNode>,
    Vec<BufferPlan>,
);

impl CompileLimits {
    const DEFAULT: Self = Self {
        max_search_states: 65_536,
        max_conversion_states: 1 << 20,
        max_region_states: 1 << 20,
        max_semantic_nodes: 65_536,
        max_contract_labels: 1024,
        max_contract_bytes: 64 * 1024,
        max_steps: 65_536,
        max_buffers: 262_144,
        max_subgraph_depth: 16,
        max_subgraph_entries: 65_536,
        max_feedback_edges: 65_536,
        max_persistent_state_bytes: 64 * 1024 * 1024,
    };
}

impl Default for CompileLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl<'a> Compiler<'a> {
    pub const fn new(registry: &'a KernelRegistry, realm: ExecutionRealm) -> Self {
        Self {
            registry,
            realm,
            max_peak_bytes: u64::MAX,
            fuse: true,
            limits: CompileLimits::DEFAULT,
        }
    }

    pub const fn with_memory_limit(mut self, bytes: u64) -> Self {
        self.max_peak_bytes = bytes;
        self
    }

    pub const fn with_fusion(mut self, enabled: bool) -> Self {
        self.fuse = enabled;
        self
    }

    pub const fn with_limits(mut self, limits: CompileLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn compile(&self, graph: &Graph) -> Result<AuthorizedPlan, CompileError> {
        self.compile_spending(graph, &mut SearchSpent::default())
    }

    /// [`Self::compile`], recording in `spent` what the compile spent. `spent`
    /// starts empty; tests read it.
    pub(super) fn compile_spending(
        &self,
        graph: &Graph,
        spent: &mut SearchSpent,
    ) -> Result<AuthorizedPlan, CompileError> {
        if graph.version != 3 {
            return Err(CompileError::UnsupportedGraphVersion(graph.version));
        }
        if graph.nodes.is_empty() {
            return Err(CompileError::EmptyGraph);
        }
        if graph
            .required_proofs
            .iter()
            .chain(&graph.policy)
            .any(|name| name.is_empty())
            || graph
                .required_capabilities
                .iter()
                .any(|capability| capability.0.is_empty())
        {
            return Err(CompileError::InvalidGraphContract);
        }
        // Checked before any work that grows with the feedback edges or the
        // graph's contract: the assignment search aligns every feedback edge
        // for every kernel assignment it lowers, and the semantic pass holds a
        // set of the contract's labels at every node.
        let contract_labels = graph
            .required_proofs
            .len()
            .saturating_add(graph.policy.len());
        let contract_bytes = graph
            .required_proofs
            .iter()
            .chain(&graph.policy)
            .fold(0usize, |bytes, label| bytes.saturating_add(label.len()));
        if graph.nodes.len() > self.limits.max_semantic_nodes
            || graph.feedback.len() > self.limits.max_feedback_edges
            || contract_labels > self.limits.max_contract_labels
            || contract_bytes > self.limits.max_contract_bytes
        {
            return Err(CompileError::CompileLimitExceeded);
        }

        let mut normalized_graph = graph.clone();
        let mut seen_nodes = BTreeSet::new();
        for node in &normalized_graph.nodes {
            if !seen_nodes.insert(node.id) {
                return Err(CompileError::DuplicateNode(node.id));
            }
        }

        let mut descriptors = BTreeMap::new();
        let target = self.realm.target();
        let required_caps: BTreeSet<_> = graph.required_capabilities.iter().collect();
        // Every subgraph walk in this compile spends from one budget, and a
        // lowering is validated once, however many instances use it.
        let mut subgraph_budget = SubgraphBudget::new(
            self.limits.max_subgraph_depth,
            self.limits.max_subgraph_entries,
        );
        let mut validated_lowerings = BTreeSet::new();
        for node in &normalized_graph.nodes {
            let key = (node.descriptor.clone(), node.descriptor_version);
            let descriptor = self
                .registry
                .descriptors
                .get(&key)
                .ok_or_else(|| CompileError::UnknownDescriptor(key.0.clone(), key.1))?;
            if !descriptor.targets.contains(&target) {
                return Err(CompileError::TargetUnsupported(node.id, target));
            }
            if descriptor.retry_limit > 0
                && matches!(descriptor.effect, crate::model::Effect::AtMostOnce)
            {
                return Err(CompileError::UnsafeRetry(node.id));
            }
            if matches!(
                descriptor.state.scope,
                StateScope::Session | StateScope::Durable
            ) && normalized_graph.session.is_none()
            {
                return Err(CompileError::InvalidState(node.id));
            }
            if let Some(lowering) = &descriptor.subgraph
                && validated_lowerings.insert((descriptor.type_name.as_str(), descriptor.version))
            {
                validate_subgraph_path(
                    &self.registry.subgraphs,
                    lowering.subgraph,
                    &mut subgraph_budget,
                )?;
                validate_subgraph_lowering(
                    descriptor,
                    lowering,
                    &self.registry.subgraphs,
                    &self.registry.descriptors,
                )?;
            }
            for capability in &descriptor.capabilities {
                if !required_caps.contains(capability) {
                    return Err(CompileError::CapabilityMissing(capability.0.clone()));
                }
            }
            descriptors.insert(node.id, descriptor);
        }
        for node in &mut normalized_graph.nodes {
            node.config = descriptors[&node.id]
                .config
                .canonicalize(&node.config)
                .map_err(|error| CompileError::InvalidConfig(node.id, error))?;
        }
        if normalized_graph.session.as_ref().is_some_and(|session| {
            session.namespace.is_empty()
                || session.max_concurrent_sessions == 0
                || session.max_idle_millis == 0
        }) {
            return Err(CompileError::InvalidSession);
        }
        if !normalized_graph.feedback.is_empty() && normalized_graph.session.is_none() {
            return Err(CompileError::InvalidSession);
        }
        let mut nodes = BTreeMap::new();
        for node in &normalized_graph.nodes {
            nodes.insert(node.id, node);
        }
        let supplied_caps: BTreeSet<_> = descriptors
            .values()
            .flat_map(|descriptor| descriptor.capabilities.iter())
            .collect();
        if let Some(extra) = required_caps.difference(&supplied_caps).next() {
            return Err(CompileError::CapabilityUnsupported(extra.0.clone()));
        }

        // Every port an edge, feedback edge or invocation input names is found
        // through this index, built once.
        let ports = PortIndex::new(&descriptors);
        let invocation_ports = self.verify_edges(&normalized_graph, &descriptors, &ports)?;
        let order = topological_order(&normalized_graph)?;
        let (proofs, policy, fidelity) =
            propagate_contracts(&normalized_graph, &order, &descriptors, &mut spent.work)?;
        let (mut compiled_nodes, buffers, peak_bytes) = self.select_and_lower(
            &normalized_graph,
            &order,
            &nodes,
            &descriptors,
            &ports,
            spent,
        )?;
        // The search builds its candidates without configuration, which is
        // as large as each schema allows; the selected plan's steps get their
        // nodes' configurations here, once.
        for step in &mut compiled_nodes {
            step.semantic_configs = step
                .semantic_nodes
                .iter()
                .map(|id| nodes[id].config.clone())
                .collect();
        }
        let (feedback, feedback_bytes) = lower_feedback(
            &normalized_graph,
            &ports,
            &mut compiled_nodes,
            self.limits.max_feedback_edges,
            &mut spent.work,
        )?;
        let node_state_bytes = compiled_nodes
            .iter()
            .filter(|node| matches!(node.state.scope, StateScope::Session | StateScope::Durable))
            .try_fold(0u64, |total, node| {
                total
                    .checked_add(node.state.max_bytes)
                    .ok_or(CompileError::ResourceOverflow)
            })?;
        let persistent_state_bytes = node_state_bytes
            .checked_add(feedback_bytes)
            .ok_or(CompileError::ResourceOverflow)?;
        if persistent_state_bytes > self.limits.max_persistent_state_bytes {
            return Err(CompileError::ResourceOverflow);
        }
        let graph_id = GraphId(hash_graph(&normalized_graph, &descriptors));
        let mut plan = CompiledPlan {
            schema_version: 3,
            graph_id,
            plan_id: PlanId([0; 32]),
            realm: self.realm,
            order,
            nodes: compiled_nodes,
            buffers,
            feedback,
            invocation_ports,
            propagated_proofs: proofs,
            propagated_policy: policy,
            resulting_fidelity: fidelity,
            peak_bytes,
            persistent_state_bytes,
            session: normalized_graph.session.clone(),
        };
        plan.plan_id = PlanId(hash_plan(&plan));
        Ok(AuthorizedPlan::new(plan))
    }

    fn verify_edges(
        &self,
        graph: &Graph,
        descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
        ports: &PortIndex<'_>,
    ) -> Result<Vec<crate::model::PortRef>, CompileError> {
        // What a value no node produced carries, its labels sorted once.
        let graph_contract = GraphContract::new(graph);
        let mut bound = BTreeSet::new();
        for edge in &graph.edges {
            let (_, output) = ports.output(edge.from.node, &edge.from.port)?;
            let (_, input) = ports.input(edge.to.node, &edge.to.port)?;
            if output.max_bytes == 0 {
                return Err(CompileError::InvalidPortSize(
                    edge.from.node,
                    edge.from.port.clone(),
                ));
            }
            if output.semantic_type != input.semantic_type {
                return Err(CompileError::TypeMismatch(
                    output.semantic_type.clone(),
                    input.semantic_type.clone(),
                ));
            }
            if !port_contract_satisfies(output, input) {
                return Err(CompileError::PortContractMismatch(
                    edge.from.node,
                    edge.from.port.clone(),
                    edge.to.node,
                    edge.to.port.clone(),
                ));
            }
            if !bound.insert(edge.to.clone()) {
                return Err(CompileError::DuplicateInput(
                    edge.to.node,
                    edge.to.port.clone(),
                ));
            }
        }
        for feedback in &graph.feedback {
            let (_, output) = ports.output(feedback.from.node, &feedback.from.port)?;
            let (_, input) = ports.input(feedback.to.node, &feedback.to.port)?;
            // Until the delay fills, the port receives the edge's initial
            // value (zeroed, or a blob named by content id), which no node
            // produced. Like a value bound at invocation it carries only the
            // graph's contract, and is judged by the same predicate.
            let initial_value = !matches!(&feedback.delay.initial, crate::DelayInitial::Absent);
            if feedback.delay.invocations == 0
                || (!initial_value && !input.optional)
                || (initial_value && !invocation_contract_satisfies(&graph_contract, input))
                || !port_contract_satisfies(output, input)
                || output.max_bytes > input.max_bytes
                || !bound.insert(feedback.to.clone())
            {
                return Err(CompileError::InvalidFeedback(
                    feedback.to.node,
                    feedback.to.port.clone(),
                ));
            }
        }
        let mut invocation_ports = graph.invocation_inputs.clone();
        invocation_ports.sort_unstable();
        for pair in invocation_ports.windows(2) {
            if pair[0] == pair[1] {
                return Err(CompileError::DuplicateInvocation(
                    pair[0].node,
                    pair[0].port.clone(),
                ));
            }
        }
        for invocation in &invocation_ports {
            let (_, input) = ports.input(invocation.node, &invocation.port)?;
            if bound.contains(invocation) {
                return Err(CompileError::DuplicateInput(
                    invocation.node,
                    invocation.port.clone(),
                ));
            }
            // A value bound at invocation comes from outside the graph and
            // carries only what the graph's contract says. The port's proof,
            // policy and fidelity requirements are judged against that, by the
            // same predicate an edge's producer is judged by.
            if !invocation_contract_satisfies(&graph_contract, input) {
                return Err(CompileError::InvocationContractMismatch(
                    invocation.node,
                    invocation.port.clone(),
                ));
            }
        }
        let invocation_set: BTreeSet<_> = invocation_ports.iter().cloned().collect();
        for (node_id, descriptor) in descriptors {
            for input in descriptor.inputs.iter().filter(|port| !port.optional) {
                let port_ref = crate::model::PortRef {
                    node: *node_id,
                    port: input.name.clone(),
                };
                if !bound.contains(&port_ref) && !invocation_set.contains(&port_ref) {
                    return Err(CompileError::MissingInput(*node_id, input.name.clone()));
                }
            }
        }
        Ok(invocation_ports)
    }

    fn kernel_candidates(
        &self,
        order: &[NodeId],
        nodes: &BTreeMap<NodeId, &crate::model::NodeInstance>,
        target: Target,
    ) -> Result<BTreeMap<NodeId, Vec<&KernelDescriptor>>, CompileError> {
        // The registry's single-node kernels for the target, by the node type
        // they implement: each node examines its own type's kernels, not
        // every registered kernel.
        let mut by_type: BTreeMap<(&str, u32), Vec<&KernelDescriptor>> = BTreeMap::new();
        for kernel in self.registry.kernels.values() {
            if let [implemented] = kernel.implements.as_slice()
                && kernel.target == target
            {
                by_type
                    .entry((implemented.type_name.as_str(), implemented.version))
                    .or_default()
                    .push(kernel);
            }
        }
        let mut candidates = BTreeMap::new();
        for node_id in order {
            let node = nodes[node_id];
            let descriptor = self
                .registry
                .descriptors
                .get(&(node.descriptor.clone(), node.descriptor_version))
                .expect("descriptor was verified");
            let mut node_candidates: Vec<_> = by_type
                .get(&(node.descriptor.as_str(), node.descriptor_version))
                .into_iter()
                .flatten()
                .copied()
                .filter(|kernel| {
                    kernel.determinism <= descriptor.determinism
                        && descriptor_layouts_compatible(descriptor, kernel)
                })
                .collect();
            node_candidates.sort_by_key(|kernel| {
                (
                    kernel.resources.peak_bytes,
                    kernel.resources.scratch_bytes,
                    kernel.implementation_id,
                    kernel.id,
                )
            });
            if node_candidates.is_empty() {
                return Err(CompileError::KernelUnavailable(*node_id, target));
            }
            candidates.insert(*node_id, node_candidates);
        }
        Ok(candidates)
    }

    fn select_and_lower(
        &self,
        graph: &Graph,
        order: &[NodeId],
        instances: &BTreeMap<NodeId, &crate::model::NodeInstance>,
        descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
        ports: &PortIndex<'_>,
        spent: &mut SearchSpent,
    ) -> Result<(Vec<CompiledNode>, Vec<BufferPlan>, u64), CompileError> {
        let target = self.realm.target();
        let candidates = self.kernel_candidates(order, instances, target)?;
        // Which fused kernels may start a region at each node depends on the
        // graph and the registry, not on the kernel assignment: found once.
        let alternatives = if self.fuse {
            fused_alternatives(
                &FusionScope {
                    graph,
                    order,
                    descriptors,
                    registry: self.registry,
                    target,
                },
                &mut spent.work,
            )
        } else {
            alloc::vec![Vec::new(); order.len()]
        };
        // What lowering a candidate walks besides its regions, charged with
        // the regions of every candidate after the first
        // (`CompileLimits::max_region_states`): its regions copy their node
        // types' ports, which are at most every port of the graph's nodes,
        // and it binds every edge and invocation input; the assignment it
        // belongs to then aligns every feedback edge. A sum too large to
        // count exceeds any budget.
        let walked = order
            .iter()
            .map(|node| {
                descriptors[node]
                    .inputs
                    .len()
                    .saturating_add(descriptors[node].outputs.len())
            })
            .fold(
                graph
                    .edges
                    .len()
                    .saturating_add(graph.feedback.len())
                    .saturating_add(graph.invocation_inputs.len()),
                usize::saturating_add,
            );
        let assignment_count = order.iter().try_fold(1usize, |count, node| {
            let count = count
                .checked_mul(candidates[node].len())
                .ok_or(CompileError::SearchLimitExceeded)?;
            if count > self.limits.max_search_states {
                return Err(CompileError::SearchLimitExceeded);
            }
            Ok(count)
        })?;
        let region_limit = self
            .limits
            .max_search_states
            .checked_div(assignment_count)
            .filter(|limit| *limit > 0)
            .ok_or(CompileError::SearchLimitExceeded)?;

        let mut best: Option<LoweredCandidate> = None;
        let mut saw_layout_failure = false;
        let mut saw_feedback_failure = false;
        let mut saw_resource_failure = false;
        // One budget for the whole search (`spent`, created by the compile):
        // every assignment's lowering spends from it, so the limits bound the
        // compile, not each call.
        for ordinal in 0..assignment_count {
            let mut remainder = ordinal;
            let mut selected = alloc::vec![0usize; order.len()];
            for (index, node) in order.iter().enumerate().rev() {
                selected[index] = remainder % candidates[node].len();
                remainder /= candidates[node].len();
            }
            let assignment: BTreeMap<_, _> = order
                .iter()
                .enumerate()
                .map(|(index, node)| (*node, candidates[node][selected[index]]))
                .collect();
            match lower_physical_plan(
                PhysicalLowering {
                    graph,
                    order,
                    descriptors,
                    ports,
                    walked,
                    alternatives: &alternatives,
                    kernels: &assignment,
                    registry: self.registry,
                    target,
                },
                PhysicalSearchLimits {
                    region_candidates: region_limit,
                    max_region_states: self.limits.max_region_states,
                    max_conversion_states: self.limits.max_conversion_states,
                    max_peak_bytes: self.max_peak_bytes,
                    max_steps: self.limits.max_steps,
                    max_buffers: self.limits.max_buffers,
                },
                spent,
            ) {
                Ok((mut nodes, buffers, peak))
                    if peak <= self.max_peak_bytes
                        && nodes.len() <= self.limits.max_steps
                        && buffers.len() <= self.limits.max_buffers =>
                {
                    if !align_feedback_layouts(
                        graph,
                        ports,
                        self.registry,
                        &mut nodes,
                        &mut spent.work,
                    )? {
                        saw_feedback_failure = true;
                        continue;
                    }
                    if !feedback_physical_compatible(graph, ports, &nodes, &mut spent.work)? {
                        saw_feedback_failure = true;
                        continue;
                    }
                    let implementation_order = nodes.iter().map(|node| node.kernel).collect();
                    let score = (peak, nodes.len(), implementation_order);
                    if best
                        .as_ref()
                        .is_none_or(|current| score < (current.0, current.1, current.2.clone()))
                    {
                        best = Some((score.0, score.1, score.2, nodes, buffers));
                    }
                }
                Ok((nodes, buffers, _))
                    if nodes.len() > self.limits.max_steps
                        || buffers.len() > self.limits.max_buffers =>
                {
                    return Err(CompileError::CompileLimitExceeded);
                }
                Ok(_) | Err(CompileError::ResourceOverflow) => saw_resource_failure = true,
                Err(CompileError::LayoutUnavailable(..)) => saw_layout_failure = true,
                Err(error) => return Err(error),
            }
        }
        match best {
            Some((peak, _, _, nodes, buffers)) => Ok((nodes, buffers, peak)),
            None if saw_feedback_failure => {
                let feedback = graph.feedback.first().expect("failure requires feedback");
                Err(CompileError::InvalidFeedback(
                    feedback.to.node,
                    feedback.to.port.clone(),
                ))
            }
            None if saw_resource_failure => Err(CompileError::ResourceOverflow),
            None if saw_layout_failure => Err(CompileError::LayoutUnavailable(
                *order.first().expect("non-empty graph"),
                "physical-lowering".to_string(),
            )),
            None => Err(CompileError::KernelUnavailable(
                *order.first().expect("non-empty graph"),
                target,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::string::{String, ToString};
    use alloc::vec;

    use super::{CompileLimits, Compiler};
    use crate::compile::CompileError;
    use crate::compile::test_support::{NoTransactions, SemanticKernels, fixture};
    use crate::model::{
        Capability, Determinism, ExecutionRealm, ImplementationId, KernelDescriptor, KernelId,
        Layout, NodeId, NodeTypeRef, PortDescriptor, PortRef, ResourceEnvelope, Target,
    };

    #[test]
    fn semantic_graph_rejects_empty_proof_and_policy_names() {
        let (registry, mut graph) = fixture(false);
        graph.required_proofs.push(String::new());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::InvalidGraphContract)
        );

        graph.required_proofs.clear();
        graph.policy.push(String::new());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::InvalidGraphContract)
        );

        graph.policy.clear();
        graph.required_capabilities.push(Capability(String::new()));
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::InvalidGraphContract)
        );
    }

    #[test]
    fn graph_contract_size_is_limited_before_the_semantic_pass() {
        let (registry, mut graph) = fixture(false);
        // Three labels of five bytes each.
        graph.required_proofs = vec!["proof".to_string()];
        graph.policy = vec!["label".to_string(), "other".to_string()];
        let compile = |graph: &crate::Graph, max_contract_labels, max_contract_bytes| {
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_contract_labels,
                    max_contract_bytes,
                    ..CompileLimits::default()
                })
                .compile(graph)
        };
        assert!(compile(&graph, 3, 15).is_ok());
        assert_eq!(
            compile(&graph, 2, 15),
            Err(CompileError::CompileLimitExceeded)
        );
        assert_eq!(
            compile(&graph, 3, 14),
            Err(CompileError::CompileLimitExceeded)
        );

        // The defaults refuse one label longer than 64 KiB.
        graph.required_proofs.clear();
        graph.policy = vec!["x".repeat(64 * 1024 + 1)];
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::CompileLimitExceeded)
        );
        graph.policy[0].pop();
        assert!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .is_ok()
        );
    }

    #[test]
    fn instance_configuration_reaches_the_selected_physical_step() {
        let (registry, mut graph) = fixture(false);
        graph.nodes[1].config.insert(
            "gain".to_string(),
            crate::ConfigValue::Text("2".to_string()),
        );
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes[0].semantic_nodes, vec![NodeId(0), NodeId(1)]);
        assert_eq!(
            plan.nodes[0].semantic_configs[1]["gain"],
            crate::ConfigValue::Text("2".into())
        );
    }

    #[test]
    fn weaker_kernel_determinism_cannot_satisfy_a_bit_exact_node() {
        let (mut registry, graph) = fixture(false);
        registry.kernels.get_mut(&KernelId(0)).unwrap().determinism =
            Determinism::NumericallyEquivalent;
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::KernelUnavailable(NodeId(0), Target::Host))
        );
    }

    #[test]
    fn invocation_values_bind_only_declared_typed_ports() {
        let (mut registry, mut graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .inputs = vec![PortDescriptor {
            name: "seed".to_string(),
            semantic_type: "sample.block".to_string(),
            optional: false,
            layouts: vec![Layout::Canonical],
            max_bytes: 64,
            ..PortDescriptor::opaque("seed", "sample.block", 64)
        }];
        let seed = PortRef {
            node: NodeId(0),
            port: "seed".to_string(),
        };
        graph.invocation_inputs = vec![seed.clone()];
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.invocation_ports, vec![seed.clone()]);
        assert_eq!(plan.nodes[0].input_ports, vec!["seed"]);
        assert_eq!(
            plan.nodes[0].input_bindings,
            vec![crate::InputBinding::Invocation(0)]
        );

        let mut kernels = SemanticKernels;
        let mut transactions = NoTransactions;
        let mut values = BTreeMap::new();
        values.insert(seed, 5);
        let result = crate::PlanExecutor::new(&mut kernels, &mut transactions)
            .execute(&plan, [4; 32], values)
            .unwrap();
        assert_eq!(result.terminal_values[&NodeId(2)], vec![27]);
    }

    /// A source whose `seed` input is bound at invocation.
    fn invocation_seeded(
        configure: impl FnOnce(&mut PortDescriptor),
    ) -> (crate::compile::KernelRegistry, crate::Graph) {
        let (mut registry, mut graph) = fixture(false);
        let mut seed = PortDescriptor::opaque("seed", "sample.block", 64);
        configure(&mut seed);
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .inputs = vec![seed];
        graph.invocation_inputs = vec![PortRef {
            node: NodeId(0),
            port: "seed".to_string(),
        }];
        (registry, graph)
    }

    #[test]
    fn invocation_port_proof_requirement_is_checked_against_the_graph_contract() {
        let (registry, mut graph) =
            invocation_seeded(|seed| seed.proof.requires = vec!["signed".to_string()]);
        for realm in [ExecutionRealm::HostStream, ExecutionRealm::BlutDurable] {
            assert_eq!(
                Compiler::new(&registry, realm).compile(&graph),
                Err(CompileError::InvocationContractMismatch(
                    NodeId(0),
                    "seed".to_string()
                ))
            );
        }
        graph.required_proofs = vec!["signed".to_string()];
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.invocation_ports.len(), 1);
    }

    #[test]
    fn invocation_port_policy_requirement_is_checked_against_the_graph_contract() {
        let (registry, mut graph) =
            invocation_seeded(|seed| seed.policy.requires = vec!["phi-cleared".to_string()]);
        for realm in [ExecutionRealm::HostStream, ExecutionRealm::BlutDurable] {
            assert_eq!(
                Compiler::new(&registry, realm).compile(&graph),
                Err(CompileError::InvocationContractMismatch(
                    NodeId(0),
                    "seed".to_string()
                ))
            );
        }
        graph.policy = vec!["phi-cleared".to_string()];
        assert!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .is_ok()
        );
    }

    #[test]
    fn edge_bound_port_with_the_same_requirement_is_refused_the_same_way() {
        for require in [
            (|port: &mut PortDescriptor| port.proof.requires = vec!["signed".to_string()])
                as fn(&mut PortDescriptor),
            |port: &mut PortDescriptor| port.policy.requires = vec!["phi-cleared".to_string()],
        ] {
            let (mut registry, mut graph) = fixture(false);
            require(
                &mut registry
                    .descriptors
                    .get_mut(&("process".to_string(), 1))
                    .unwrap()
                    .inputs[0],
            );
            // The graph contract does not stand in for a producer on an edge.
            graph.required_proofs = vec!["signed".to_string()];
            graph.policy = vec!["phi-cleared".to_string()];
            assert_eq!(
                Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
                Err(CompileError::PortContractMismatch(
                    NodeId(0),
                    "out".to_string(),
                    NodeId(1),
                    "in".to_string()
                ))
            );
        }
    }

    #[test]
    fn hard_step_limit_is_applied_during_global_plan_search() {
        let (mut registry, graph) = fixture(false);
        registry.kernels.get_mut(&KernelId(100)).unwrap().resources =
            ResourceEnvelope::bounded(1024, 0, 1);
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_limits(CompileLimits {
                max_steps: 2,
                ..CompileLimits::default()
            })
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes.len(), 2);
        assert_eq!(plan.nodes[0].kernel, KernelId(100));
    }

    #[test]
    fn connected_zero_sized_output_is_rejected() {
        let (mut registry, graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .outputs[0]
            .max_bytes = 0;
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::InvalidPortSize(NodeId(0), _))
        ));
    }

    #[test]
    fn physical_search_chooses_a_feasible_non_greedy_kernel_assignment() {
        let (mut registry, graph) = fixture(false);
        let source_descriptor = registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap();
        source_descriptor.outputs[0].layouts = vec![Layout::Canonical, Layout::TimeMajor];
        let process_descriptor = registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap();
        process_descriptor.inputs[0].layouts = vec![Layout::Canonical, Layout::TimeMajor];
        registry
            .kernels
            .get_mut(&KernelId(0))
            .unwrap()
            .output_layouts = vec![Layout::Canonical];
        registry
            .kernels
            .get_mut(&KernelId(3))
            .unwrap()
            .input_layouts = vec![Layout::TimeMajor];
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(200),
                implements: vec![NodeTypeRef {
                    type_name: "source".to_string(),
                    version: 1,
                }],
                implementation_id: ImplementationId([200; 32]),
                conversion: None,
                target: Target::Host,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::TimeMajor],
                resources: ResourceEnvelope::bounded(65, 0, 1),
                determinism: Determinism::BitExact,
                lowering: "feasible-source".to_string(),
            })
            .unwrap();

        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_fusion(false)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes[0].kernel, KernelId(200));
        assert_eq!(plan.buffers[0].layout, Layout::TimeMajor);
    }

    #[test]
    fn physical_search_limit_fails_closed() {
        let (registry, graph) = fixture(false);
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_search_states: 1,
                    ..CompileLimits::default()
                })
                .compile(&graph),
            Err(CompileError::SearchLimitExceeded)
        );
    }

    #[test]
    fn per_port_domain_contract_mismatch_fails_before_kernel_selection() {
        let (mut registry, graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .inputs[0]
            .domain
            .root = crate::DomainToken::new("recording");
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::PortContractMismatch(
                NodeId(0),
                _,
                NodeId(1),
                _
            ))
        ));
    }
}
