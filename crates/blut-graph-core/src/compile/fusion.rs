// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fusion: enumeration of semantic regions, and the conditions under which a
//! fused kernel preserves semantics.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::contracts::{
    compiled_port_contract, failure_domain_union, fused_layouts_compatible, select_layout,
};
use super::error::CompileError;
use super::lower::PhysicalLowering;
use crate::model::{
    CompiledNode, Graph, KernelDescriptor, NodeDescriptor, NodeId, NodeTypeRef, OutputBinding,
    StateContract, StateScope, StepId,
};

pub(super) fn build_semantic_region_candidates(
    context: &PhysicalLowering<'_>,
    fuse: bool,
    max_candidates: usize,
) -> Result<Vec<Vec<CompiledNode>>, CompileError> {
    let graph = context.graph;
    let order = context.order;
    let descriptors = context.descriptors;
    let kernels = context.kernels;
    let registry = context.registry;
    let target = context.target;
    let instances: BTreeMap<_, _> = graph.nodes.iter().map(|node| (node.id, node)).collect();
    let mut pending = alloc::vec![(0usize, Vec::<(usize, &KernelDescriptor)>::new())];
    let mut complete = Vec::new();
    while let Some((position, fused_choices)) = pending.pop() {
        if position == order.len() {
            let mut regions = Vec::with_capacity(order.len());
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
            complete.push(regions);
            if complete.len() > max_candidates {
                return Err(CompileError::SearchLimitExceeded);
            }
            continue;
        }

        let mut alternatives = Vec::new();
        if fuse {
            for kernel in registry.kernels.values().filter(|kernel| {
                kernel.target == target
                    && kernel.implements.len() >= 2
                    && position + kernel.implements.len() <= order.len()
            }) {
                let ids = &order[position..position + kernel.implements.len()];
                if kernel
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
                    && linear_fusion_is_safe(graph, ids, descriptors)
                {
                    alternatives.push(kernel);
                }
            }
        }
        alternatives.sort_by_key(|kernel| {
            (
                core::cmp::Reverse(kernel.implements.len()),
                kernel.resources.peak_bytes,
                kernel.resources.scratch_bytes,
                kernel.implementation_id,
                kernel.id,
            )
        });
        for kernel in alternatives.into_iter().rev() {
            let mut next = fused_choices.clone();
            next.push((position, kernel));
            pending.push((position + kernel.implements.len(), next));
            if pending.len().saturating_add(complete.len()) > max_candidates {
                return Err(CompileError::SearchLimitExceeded);
            }
        }
        pending.push((position + 1, fused_choices));
        if pending.len().saturating_add(complete.len()) > max_candidates {
            return Err(CompileError::SearchLimitExceeded);
        }
    }
    Ok(complete)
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
        semantic_configs: ids.iter().map(|id| instances[id].config.clone()).collect(),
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
    graph: &Graph,
    ids: &[NodeId],
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
) -> bool {
    if graph
        .feedback
        .iter()
        .any(|edge| ids.contains(&edge.from.node) || ids.contains(&edge.to.node))
    {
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
        let outgoing: Vec<_> = graph
            .edges
            .iter()
            .filter(|edge| edge.from.node == from)
            .collect();
        let incoming: Vec<_> = graph
            .edges
            .iter()
            .filter(|edge| edge.to.node == to)
            .collect();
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

    use crate::compile::Compiler;
    use crate::compile::test_support::{NoTransactions, SemanticKernels, fixture};
    use crate::model::{
        BufferId, Determinism, ExecutionRealm, ImplementationId, KernelDescriptor, KernelId,
        Layout, NodeId, NodeTypeRef, OutputBinding, PortDescriptor, ResourceEnvelope, Target,
    };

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
