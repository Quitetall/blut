// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fusion: enumeration of semantic regions, and the conditions under which a
//! fused kernel preserves semantics.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use super::contracts::{
    compiled_port_contract, failure_domain_union, fused_layouts_compatible, select_layout,
};
use super::error::CompileError;
use super::lower::{PhysicalLowering, spend};
use super::registry::KernelRegistry;
use crate::model::{
    CompiledNode, Edge, Graph, KernelDescriptor, NodeDescriptor, NodeId, NodeTypeRef,
    OutputBinding, StateContract, StateScope, StepId, Target,
};

/// The compile-wide budget of semantic regions, and what has been spent of it.
pub(super) struct RegionBudget<'a> {
    pub(super) spent: &'a mut usize,
    /// Candidates charged so far in the compile.
    pub(super) candidates: &'a mut usize,
    pub(super) max_regions: usize,
}

/// Enumerate every partition of `order` into single-node regions and
/// registered fused regions, and hand each candidate to `visit` as soon as it
/// is built. `context.alternatives[position]` lists the fused kernels that may
/// start a region at `position` ([`fused_alternatives`]).
///
/// The enumeration is a depth-first backtracking walk over one path of fused
/// choices, so memory is linear in the graph, not in the number of candidates.
/// Before a candidate is built, its regions are charged to `budget`, and, for
/// every candidate after the compile's first, what lowering it walks besides
/// them ([`PhysicalLowering::walked`]). The first walks the graph once, as
/// checking its edges does, bounded by the node limit and the ports of the
/// registry's node types; a compile that lowers one candidate, with no
/// search, is charged its regions alone, at most one per node. More than
/// `max_candidates` candidates, or a total above the budget, fails with
/// `SearchLimitExceeded`. At each position the unfused continuation is tried
/// first and the fused alternatives after it, in their sorted order.
pub(super) fn for_each_semantic_region_candidate(
    context: &PhysicalLowering<'_>,
    max_candidates: usize,
    budget: RegionBudget<'_>,
    mut visit: impl FnMut(Vec<CompiledNode>) -> Result<(), CompileError>,
) -> Result<(), CompileError> {
    struct Frame {
        position: usize,
        /// Next option to try: 0 is the unfused continuation, `n` is the
        /// `n - 1`th fused alternative at this position.
        next: usize,
        /// Whether the option being explored below this frame pushed a fused
        /// choice that must be popped on return.
        fused_active: bool,
    }

    let graph = context.graph;
    let order = context.order;
    let descriptors = context.descriptors;
    let kernels = context.kernels;
    let alternatives = context.alternatives;
    let instances: BTreeMap<_, _> = graph.nodes.iter().map(|node| (node.id, node)).collect();

    let mut emitted = 0usize;
    let mut fused_choices = Vec::<(usize, &KernelDescriptor)>::new();
    let mut stack = alloc::vec![Frame {
        position: 0,
        next: 0,
        fused_active: false,
    }];
    while let Some(frame) = stack.last_mut() {
        if frame.fused_active {
            fused_choices.pop();
            frame.fused_active = false;
        }
        if frame.position == order.len() {
            stack.pop();
            emitted += 1;
            if emitted > max_candidates {
                return Err(CompileError::SearchLimitExceeded);
            }
            let fused_away = fused_choices
                .iter()
                .map(|(_, kernel)| kernel.implements.len() - 1)
                .sum::<usize>();
            let walked = if *budget.candidates == 0 {
                0
            } else {
                context.walked
            };
            *budget.candidates += 1;
            *budget.spent = budget
                .spent
                .checked_add(order.len() - fused_away)
                .and_then(|spent| spent.checked_add(walked))
                .ok_or(CompileError::SearchLimitExceeded)?;
            if *budget.spent > budget.max_regions {
                return Err(CompileError::SearchLimitExceeded);
            }
            let mut regions = Vec::with_capacity(order.len() - fused_away);
            let mut cursor = 0usize;
            let mut choice = 0usize;
            while cursor < order.len() {
                if fused_choices
                    .get(choice)
                    .is_some_and(|(start, _)| *start == cursor)
                {
                    let (_, kernel) = fused_choices[choice];
                    let end = cursor + kernel.implements.len();
                    regions.push(semantic_region(
                        &order[cursor..end],
                        kernel,
                        descriptors,
                        &instances,
                    ));
                    cursor = end;
                    choice += 1;
                } else {
                    let id = order[cursor];
                    regions.push(semantic_region(
                        &order[cursor..cursor + 1],
                        kernels[&id],
                        descriptors,
                        &instances,
                    ));
                    cursor += 1;
                }
            }
            visit(regions)?;
            continue;
        }
        let position = frame.position;
        let option = frame.next;
        let Some(next_position) = (match option {
            0 => Some(position + 1),
            _ => alternatives[position].get(option - 1).map(|kernel| {
                fused_choices.push((position, *kernel));
                frame.fused_active = true;
                position + kernel.implements.len()
            }),
        }) else {
            stack.pop();
            continue;
        };
        frame.next += 1;
        stack.push(Frame {
            position: next_position,
            next: 0,
            fused_active: false,
        });
    }
    Ok(())
}

/// The graph's edges indexed by node, built once per lowering so that judging
/// a fusion window costs the same however large the graph is.
struct FusionIndex<'a> {
    instances: BTreeMap<NodeId, &'a crate::model::NodeInstance>,
    /// The edges leaving each node.
    outgoing: BTreeMap<NodeId, Vec<&'a Edge>>,
    /// The edges entering each node.
    incoming: BTreeMap<NodeId, Vec<&'a Edge>>,
    /// The nodes at either end of a feedback edge.
    feedback: BTreeSet<NodeId>,
}

impl<'a> FusionIndex<'a> {
    fn new(graph: &'a Graph, work: &mut usize) -> Self {
        let mut index = Self {
            instances: graph.nodes.iter().map(|node| (node.id, node)).collect(),
            outgoing: BTreeMap::new(),
            incoming: BTreeMap::new(),
            feedback: BTreeSet::new(),
        };
        for edge in &graph.edges {
            spend(work, 1);
            index.outgoing.entry(edge.from.node).or_default().push(edge);
            index.incoming.entry(edge.to.node).or_default().push(edge);
        }
        for edge in &graph.feedback {
            spend(work, 1);
            index.feedback.insert(edge.from.node);
            index.feedback.insert(edge.to.node);
        }
        index
    }

    fn outgoing(&self, node: NodeId) -> &[&'a Edge] {
        self.outgoing.get(&node).map_or(&[][..], Vec::as_slice)
    }

    fn incoming(&self, node: NodeId) -> &[&'a Edge] {
        self.incoming.get(&node).map_or(&[][..], Vec::as_slice)
    }
}

/// What [`fused_alternatives`] judges: a graph, its nodes' order and
/// descriptors, and the registry and target it is compiled for.
pub(super) struct FusionScope<'a, 'g> {
    pub(super) graph: &'g Graph,
    pub(super) order: &'g [NodeId],
    pub(super) descriptors: &'g BTreeMap<NodeId, &'a NodeDescriptor>,
    pub(super) registry: &'a KernelRegistry,
    pub(super) target: Target,
}

/// For each position of `order`, the registered fused kernels that may start
/// a region there, in the order the search tries them.
///
/// They depend on the graph and the registry, not on a kernel assignment, so
/// a compile finds them once, before its search. Each position examines only
/// the fused kernels for the target whose first implemented node type is its
/// node's, found through an index of the registry's fused kernels built here:
/// examining every registered kernel at every position made the registry's
/// size, unrelated kernels included, a factor of the compile's time.
pub(super) fn fused_alternatives<'a>(
    scope: &FusionScope<'a, '_>,
    work: &mut usize,
) -> Vec<Vec<&'a KernelDescriptor>> {
    let mut starting: BTreeMap<(&str, u32), Vec<&'a KernelDescriptor>> = BTreeMap::new();
    for kernel in scope.registry.kernels.values() {
        if kernel.target == scope.target && kernel.implements.len() >= 2 {
            let first = &kernel.implements[0];
            starting
                .entry((first.type_name.as_str(), first.version))
                .or_default()
                .push(kernel);
        }
    }
    let index = FusionIndex::new(scope.graph, work);
    (0..scope.order.len())
        .map(|position| fused_alternatives_at(scope, &index, &starting, position, work))
        .collect()
}

/// The registered fused kernels that may start a region at `position`, in the
/// order the search tries them. `starting` holds the fused kernels for the
/// target by their first implemented node type.
fn fused_alternatives_at<'a>(
    scope: &FusionScope<'a, '_>,
    index: &FusionIndex<'_>,
    starting: &BTreeMap<(&str, u32), Vec<&'a KernelDescriptor>>,
    position: usize,
    work: &mut usize,
) -> Vec<&'a KernelDescriptor> {
    let order = scope.order;
    let descriptors = scope.descriptors;
    let instances = &index.instances;
    let first = instances[&order[position]];
    let Some(kernels) = starting.get(&(first.descriptor.as_str(), first.descriptor_version)) else {
        return Vec::new();
    };
    let mut alternatives: Vec<_> = kernels
        .iter()
        .copied()
        .filter(|kernel| position + kernel.implements.len() <= order.len())
        .filter(|kernel| {
            let ids = &order[position..position + kernel.implements.len()];
            kernel
                .implements
                .iter()
                .zip(ids)
                .all(|(implemented, node)| {
                    implemented.type_name == instances[node].descriptor
                        && implemented.version == instances[node].descriptor_version
                })
                && ids
                    .iter()
                    .all(|node| kernel.determinism <= descriptors[node].determinism)
                && fused_layouts_compatible(
                    descriptors[&ids[0]],
                    descriptors[ids.last().expect("non-empty")],
                    kernel,
                )
                && linear_fusion_is_safe(index, ids, descriptors, work)
        })
        .collect();
    alternatives.sort_by_key(|kernel| {
        (
            core::cmp::Reverse(kernel.implements.len()),
            kernel.resources.peak_bytes,
            kernel.resources.scratch_bytes,
            kernel.implementation_id,
            kernel.id,
        )
    });
    alternatives
}

fn semantic_region(
    ids: &[NodeId],
    kernel: &KernelDescriptor,
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    instances: &BTreeMap<NodeId, &crate::model::NodeInstance>,
) -> CompiledNode {
    let first = descriptors[&ids[0]];
    let last = descriptors[ids.last().expect("semantic region is non-empty")];
    let fused = ids.len() > 1;
    CompiledNode {
        id: StepId(0),
        semantic_nodes: ids.to_vec(),
        semantic_types: ids
            .iter()
            .map(|id| NodeTypeRef {
                type_name: instances[id].descriptor.clone(),
                version: instances[id].descriptor_version,
            })
            .collect(),
        // Filled in for the selected plan only (`Compiler::compile`): an
        // instance's configuration is as large as its schema allows, and the
        // search builds many candidate regions per node.
        semantic_configs: Vec::new(),
        kernel: kernel.id,
        implementation_id: kernel.implementation_id,
        resources: kernel.resources.clone(),
        determinism: kernel.determinism,
        lowering: kernel.lowering.clone(),
        conversion: None,
        input_ports: first.inputs.iter().map(|port| port.name.clone()).collect(),
        output_ports: last.outputs.iter().map(|port| port.name.clone()).collect(),
        input_contracts: first
            .inputs
            .iter()
            .map(|port| compiled_port_contract(port, select_layout(port, &kernel.input_layouts)))
            .collect(),
        output_contracts: last
            .outputs
            .iter()
            .map(|port| compiled_port_contract(port, select_layout(port, &kernel.output_layouts)))
            .collect(),
        input_bindings: alloc::vec![crate::model::InputBinding::Absent; first.inputs.len()],
        output_bindings: alloc::vec![OutputBinding::Terminal; last.outputs.len()],
        partiality: if fused {
            crate::model::Partiality::Atomic
        } else {
            first.partiality
        },
        failure: if fused {
            crate::model::FailureContract {
                domains: failure_domain_union(ids.iter().map(|id| descriptors[id])),
            }
        } else {
            first.failure.clone()
        },
        effect: if fused {
            crate::model::Effect::Pure
        } else {
            first.effect
        },
        retry_limit: if fused { 0 } else { first.retry_limit },
        state: if fused {
            StateContract::stateless()
        } else {
            first.state.clone()
        },
        subgraph_path: ids
            .iter()
            .filter_map(|id| descriptors[id].subgraph.as_ref().map(|item| item.subgraph))
            .collect(),
    }
}

fn linear_fusion_is_safe(
    index: &FusionIndex<'_>,
    ids: &[NodeId],
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    work: &mut usize,
) -> bool {
    spend(work, ids.len());
    if ids.iter().any(|id| index.feedback.contains(id)) {
        return false;
    }
    if ids.iter().any(|id| {
        let descriptor = descriptors[id];
        descriptor.effect != crate::model::Effect::Pure
            || descriptor.partiality != crate::model::Partiality::Atomic
            || descriptor.state.scope != StateScope::Stateless
            || descriptor.retry_limit != 0
            || descriptor.state.checkpointable()
            || descriptor.subgraph.is_some()
    }) {
        return false;
    }
    ids.windows(2).all(|pair| {
        let from = pair[0];
        let to = pair[1];
        let outgoing = index.outgoing(from);
        let incoming = index.incoming(to);
        descriptors[&from].outputs.len() == 1
            && descriptors[&to].inputs.len() == 1
            && outgoing.len() == 1
            && incoming.len() == 1
            && outgoing[0] == incoming[0]
            && outgoing[0].from.port == descriptors[&from].outputs[0].name
            && incoming[0].to.port == descriptors[&to].inputs[0].name
    })
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::string::ToString;
    use alloc::vec;

    use crate::compile::test_support::{NoTransactions, SemanticKernels, fixture};
    use crate::compile::{CompileError, CompileLimits, Compiler, KernelRegistry};
    use crate::model::{
        BufferId, Determinism, Edge, ExecutionRealm, Graph, ImplementationId, KernelDescriptor,
        KernelId, Layout, NodeId, NodeInstance, NodeTypeRef, OutputBinding, PortDescriptor,
        PortRef, ResourceEnvelope, Target,
    };

    /// `count` independent source -> process pairs. Each pair is fused or not,
    /// so there are `2^count` partitions; a partition with `k` fused pairs has
    /// `2 * count - k` regions, `3 * count * 2^(count - 1)` in all.
    fn independent_pairs(count: u32) -> (KernelRegistry, Graph) {
        let (registry, mut graph) = fixture(false);
        graph.nodes = (0..count)
            .flat_map(|pair| {
                [("source", 2 * pair), ("process", 2 * pair + 1)].map(|(name, id)| NodeInstance {
                    id: NodeId(id),
                    descriptor: name.to_string(),
                    descriptor_version: 1,
                    config: BTreeMap::new(),
                })
            })
            .collect();
        graph.edges = (0..count)
            .map(|pair| Edge {
                from: PortRef {
                    node: NodeId(2 * pair),
                    port: "out".to_string(),
                },
                to: PortRef {
                    node: NodeId(2 * pair + 1),
                    port: "in".to_string(),
                },
            })
            .collect();
        (registry, graph)
    }

    #[test]
    fn region_budget_is_spent_across_the_whole_search() {
        let (mut registry, graph) = independent_pairs(3);
        let compile = |registry: &KernelRegistry, max_region_states| {
            Compiler::new(registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_region_states,
                    ..CompileLimits::default()
                })
                .compile(&graph)
        };
        // 8 partitions, 36 regions between them. Each partition after the
        // first is also charged what lowering it walks: the nodes' 9 ports (a
        // source's output, a process's input and output) and the 3 edges.
        let walked = 9 + 3;
        let charged = 36 + 7 * walked;
        assert_eq!(
            compile(&registry, charged - 1),
            Err(CompileError::SearchLimitExceeded)
        );
        let plan = compile(&registry, charged).unwrap();
        assert_eq!(plan.nodes.len(), 3);

        // A second process kernel makes 2^3 kernel assignments, each searching
        // the same 8 partitions. The budget does not reset between them, and
        // only the compile's first partition is not charged its walk.
        let mut second_process = registry.kernels[&KernelId(3)].clone();
        second_process.id = KernelId(300);
        second_process.implementation_id = ImplementationId([30; 32]);
        registry.register_kernel(second_process).unwrap();
        let charged = 8 * 36 + (8 * 8 - 1) * walked;
        assert_eq!(
            compile(&registry, charged - 1),
            Err(CompileError::SearchLimitExceeded)
        );
        assert!(compile(&registry, charged).is_ok());
    }

    #[test]
    fn candidate_limit_still_counts_partitions() {
        let (registry, graph) = independent_pairs(3);
        let compile = |max_search_states| {
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_search_states,
                    ..CompileLimits::default()
                })
                .compile(&graph)
        };
        assert_eq!(compile(7), Err(CompileError::SearchLimitExceeded));
        assert!(compile(8).is_ok());
    }

    #[test]
    fn fusion_preserves_semantic_identity() {
        let (registry, graph) = fixture(false);
        let fused = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let plain = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_fusion(false)
            .compile(&graph)
            .unwrap();
        assert_eq!(fused.graph_id, plain.graph_id);
        assert_ne!(fused.plan_id, plain.plan_id);
        assert_eq!(fused.order, plain.order);
        assert_eq!(fused.nodes[0].kernel, KernelId(100));

        let mut fused_kernels = SemanticKernels;
        let mut fused_transactions = NoTransactions;
        let roots = BTreeMap::new();
        let fused_result = crate::PlanExecutor::new(&mut fused_kernels, &mut fused_transactions)
            .execute(&fused, [1; 32], roots.clone())
            .unwrap();
        let mut plain_kernels = SemanticKernels;
        let mut plain_transactions = NoTransactions;
        let plain_result = crate::PlanExecutor::new(&mut plain_kernels, &mut plain_transactions)
            .execute(&plain, [1; 32], roots)
            .unwrap();
        assert_eq!(fused_result.terminal_values, plain_result.terminal_values);
        assert_eq!(
            fused_result.receipt.completed_nodes,
            plain_result.receipt.completed_nodes
        );
    }

    #[test]
    fn arbitrary_length_registered_fusion_is_selected_globally() {
        let (mut registry, graph) = fixture(false);
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(150),
                implements: ["source", "process", "sink"]
                    .into_iter()
                    .map(|type_name| NodeTypeRef {
                        type_name: type_name.to_string(),
                        version: 1,
                    })
                    .collect(),
                implementation_id: ImplementationId([150; 32]),
                conversion: None,
                target: Target::Host,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::Canonical],
                resources: ResourceEnvelope::bounded(1, 0, 1),
                determinism: Determinism::BitExact,
                lowering: "test.fused.all".to_string(),
            })
            .unwrap();
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes.len(), 1);
        assert_eq!(
            plan.nodes[0].semantic_nodes,
            vec![NodeId(0), NodeId(1), NodeId(2)]
        );
        assert_eq!(plan.nodes[0].kernel, KernelId(150));
    }

    #[test]
    fn infeasible_cheapest_fused_kernel_does_not_mask_feasible_alternative() {
        let (mut registry, _graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap()
            .outputs[0]
            .layouts = vec![Layout::Canonical, Layout::TimeMajor];
        registry
            .kernels
            .get_mut(&KernelId(100))
            .unwrap()
            .output_layouts = vec![Layout::TimeMajor];
        registry.kernels.get_mut(&KernelId(100)).unwrap().resources =
            ResourceEnvelope::bounded(1, 0, 1);
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(110),
                implements: vec![
                    NodeTypeRef {
                        type_name: "source".to_string(),
                        version: 1,
                    },
                    NodeTypeRef {
                        type_name: "process".to_string(),
                        version: 1,
                    },
                ],
                implementation_id: ImplementationId([110; 32]),
                conversion: None,
                target: Target::Host,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::Canonical],
                resources: ResourceEnvelope::bounded(2, 0, 1),
                determinism: Determinism::BitExact,
                lowering: "test.fused.feasible".to_string(),
            })
            .unwrap();
        let graph = fixture(false).1;
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes[0].kernel, KernelId(110));
    }

    #[test]
    fn infeasible_fused_implementation_falls_back_to_unfused_steps() {
        let (mut registry, graph) = fixture(false);
        registry.kernels.get_mut(&KernelId(100)).unwrap().resources =
            ResourceEnvelope::bounded(1024, 0, 1);
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_memory_limit(192)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes.len(), 3);
        assert!(plan.nodes.iter().all(|node| node.kernel != KernelId(100)));
        assert_eq!(plan.peak_bytes, 192);
    }

    #[test]
    fn fusion_never_erases_an_unconnected_observable_output() {
        let (mut registry, graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .outputs
            .push(PortDescriptor {
                name: "audit".to_string(),
                semantic_type: "sample.block".to_string(),
                optional: false,
                layouts: vec![Layout::Canonical],
                max_bytes: 64,
                ..PortDescriptor::opaque("audit", "sample.block", 64)
            });
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes.len(), 3);
        assert_eq!(
            plan.nodes[0].output_bindings,
            vec![OutputBinding::Buffer(BufferId(0)), OutputBinding::Terminal]
        );
    }
}
