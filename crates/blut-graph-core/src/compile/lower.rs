// SPDX-License-Identifier: AGPL-3.0-or-later
//! Physical lowering of one kernel assignment: semantic regions, conversion
//! routes and buffers.

use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::vec::Vec;

use super::buffers::{
    assign_aliases, canonicalize_buffers, push_buffer, set_input, set_invocation, set_output,
    synchronize_port_layouts,
};
use super::compiler::LoweredCandidate;
use super::contracts::conversion_port_contract;
use super::conversion::{ConversionBudget, ConversionRequest, conversion_path};
use super::error::CompileError;
use super::fusion::{RegionBudget, for_each_semantic_region_candidate};
use super::registry::KernelRegistry;
use crate::model::{
    BufferPlan, CompiledNode, Edge, Graph, KernelDescriptor, Layout, NodeDescriptor, NodeId,
    OutputBinding, PortDescriptor, StateContract, StateScope, StepId, Target,
};

pub(super) struct PhysicalLowering<'a> {
    pub(super) graph: &'a Graph,
    pub(super) order: &'a [NodeId],
    pub(super) descriptors: &'a BTreeMap<NodeId, &'a NodeDescriptor>,
    pub(super) kernels: &'a BTreeMap<NodeId, &'a KernelDescriptor>,
    pub(super) registry: &'a KernelRegistry,
    pub(super) target: Target,
}

#[derive(Clone, Copy)]
pub(super) struct PhysicalSearchLimits {
    /// Fusion-partition candidates for this one kernel assignment.
    pub(super) region_candidates: usize,
    /// Compile-wide budget for [`SearchSpent::regions`].
    pub(super) max_region_states: usize,
    /// Compile-wide budget for [`SearchSpent::conversion_states`].
    pub(super) max_conversion_states: usize,
    pub(super) max_peak_bytes: u64,
    pub(super) max_steps: usize,
    pub(super) max_buffers: usize,
}

/// What the physical search has spent so far in one `compile` call. It is
/// created once per compile and passed down by `&mut`, so a budget cannot be
/// renewed by spreading the work over more kernel assignments or candidates.
#[derive(Default)]
pub(super) struct SearchSpent {
    /// Semantic regions built for candidate partitions.
    pub(super) regions: usize,
    /// Layout-conversion search states.
    pub(super) conversion_states: usize,
}

#[derive(Clone)]
struct Route<'a> {
    consumer_region: usize,
    input_index: usize,
    path: Vec<&'a KernelDescriptor>,
}

struct PortGroup<'a> {
    producer_region: usize,
    output_index: usize,
    layout: Layout,
    capacity_bytes: u64,
    contract: PortDescriptor,
    routes: Vec<Route<'a>>,
}

/// Lower one kernel assignment: try every fusion partition and keep the best
/// feasible one. Candidates are built and lowered one at a time, so memory
/// holds the candidate under test and the best so far, never the whole
/// candidate set. Exhausting a compile-wide budget fails the whole search
/// (`SearchLimitExceeded`) rather than returning the best of a partial one.
pub(super) fn lower_physical_plan(
    context: PhysicalLowering<'_>,
    fuse: bool,
    limits: PhysicalSearchLimits,
    spent: &mut SearchSpent,
) -> Result<(Vec<CompiledNode>, Vec<BufferPlan>, u64), CompileError> {
    let mut best: Option<LoweredCandidate> = None;
    let mut first_error = None;
    let mut saw_resource_limit = false;
    let mut saw_compile_limit = false;
    let SearchSpent {
        regions,
        conversion_states,
    } = spent;
    let mut conversion_budget = ConversionBudget {
        searched: conversion_states,
        max_states: limits.max_conversion_states,
    };
    for_each_semantic_region_candidate(
        &context,
        fuse,
        limits.region_candidates,
        RegionBudget {
            spent: regions,
            max_regions: limits.max_region_states,
        },
        |semantic_regions| {
            match lower_semantic_regions(&context, semantic_regions, &mut conversion_budget) {
                Ok((nodes, buffers, _))
                    if nodes.len() > limits.max_steps || buffers.len() > limits.max_buffers =>
                {
                    saw_compile_limit = true;
                }
                Ok((_, _, peak)) if peak > limits.max_peak_bytes => {
                    saw_resource_limit = true;
                }
                Ok((nodes, buffers, peak)) => {
                    let kernels = nodes.iter().map(|node| node.kernel).collect::<Vec<_>>();
                    let score = (peak, nodes.len(), kernels);
                    if best
                        .as_ref()
                        .is_none_or(|current| score < (current.0, current.1, current.2.clone()))
                    {
                        best = Some((score.0, score.1, score.2, nodes, buffers));
                    }
                }
                Err(CompileError::SearchLimitExceeded) => {
                    return Err(CompileError::SearchLimitExceeded);
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
            Ok(())
        },
    )?;
    best.map(|(peak, _, _, nodes, buffers)| (nodes, buffers, peak))
        .ok_or_else(|| {
            if saw_resource_limit {
                CompileError::ResourceOverflow
            } else if saw_compile_limit {
                CompileError::CompileLimitExceeded
            } else {
                first_error.unwrap_or(CompileError::ResourceOverflow)
            }
        })
}

fn lower_semantic_regions(
    context: &PhysicalLowering<'_>,
    semantic_regions: Vec<CompiledNode>,
    conversion_budget: &mut ConversionBudget<'_>,
) -> Result<(Vec<CompiledNode>, Vec<BufferPlan>, u64), CompileError> {
    let graph = context.graph;
    let descriptors = context.descriptors;
    let registry = context.registry;
    let target = context.target;
    let owner: BTreeMap<_, _> = semantic_regions
        .iter()
        .enumerate()
        .flat_map(|(index, node)| node.semantic_nodes.iter().map(move |id| (*id, index)))
        .collect();
    let mut grouped: BTreeMap<crate::model::PortRef, Vec<&Edge>> = BTreeMap::new();
    for edge in &graph.edges {
        if owner[&edge.from.node] != owner[&edge.to.node] {
            grouped.entry(edge.from.clone()).or_default().push(edge);
        }
    }
    let mut groups = Vec::new();
    for (source, mut edges) in grouped {
        edges.sort_by_key(|edge| edge.to.clone());
        let producer_descriptor = descriptors[&source.node];
        let output_index = producer_descriptor
            .outputs
            .iter()
            .position(|port| port.name == source.port)
            .ok_or_else(|| CompileError::UnknownPort(source.node, source.port.clone()))?;
        let output = &producer_descriptor.outputs[output_index];
        if output.max_bytes == 0 {
            return Err(CompileError::InvalidPortSize(source.node, source.port));
        }
        let producer_region = owner[&source.node];
        let producer_kernel = registry
            .kernels
            .get(&semantic_regions[producer_region].kernel)
            .expect("compiled kernel is registered");
        let mut source_layouts: Vec<_> = output
            .layouts
            .iter()
            .filter(|layout| producer_kernel.output_layouts.contains(layout))
            .copied()
            .collect();
        source_layouts.sort_unstable();
        source_layouts.dedup();

        let mut best: Option<(usize, u64, Layout, Vec<Route<'_>>)> = None;
        for source_layout in source_layouts {
            let mut routes = Vec::new();
            let mut conversion_count = 0usize;
            let mut conversion_workspace = 0u64;
            let mut valid = true;
            for edge in &edges {
                let consumer_descriptor = descriptors[&edge.to.node];
                let input_index = consumer_descriptor
                    .inputs
                    .iter()
                    .position(|port| port.name == edge.to.port)
                    .ok_or_else(|| CompileError::UnknownPort(edge.to.node, edge.to.port.clone()))?;
                let input = &consumer_descriptor.inputs[input_index];
                let consumer_region = owner[&edge.to.node];
                let consumer_kernel = registry
                    .kernels
                    .get(&semantic_regions[consumer_region].kernel)
                    .expect("compiled kernel is registered");
                let mut targets: Vec<_> = input
                    .layouts
                    .iter()
                    .filter(|layout| consumer_kernel.input_layouts.contains(layout))
                    .copied()
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                let path =
                    if targets.contains(&source_layout) && output.max_bytes <= input.max_bytes {
                        Some(Vec::new())
                    } else {
                        conversion_path(
                            registry,
                            ConversionRequest {
                                target,
                                semantic_type: &output.semantic_type,
                                max_bytes: output.max_bytes,
                                from: source_layout,
                                targets: &targets,
                                target_max_bytes: input.max_bytes,
                            },
                            conversion_budget,
                        )?
                    };
                let Some(path) = path else {
                    valid = false;
                    break;
                };
                conversion_count = conversion_count
                    .checked_add(path.len())
                    .ok_or(CompileError::SearchLimitExceeded)?;
                for kernel in &path {
                    conversion_workspace = conversion_workspace.max(
                        kernel
                            .resources
                            .peak_bytes
                            .checked_add(kernel.resources.scratch_bytes)
                            .ok_or(CompileError::ResourceOverflow)?,
                    );
                }
                routes.push(Route {
                    consumer_region,
                    input_index,
                    path,
                });
            }
            if valid {
                let score = (conversion_count, conversion_workspace, source_layout);
                if best
                    .as_ref()
                    .is_none_or(|current| score < (current.0, current.1, current.2))
                {
                    best = Some((score.0, score.1, score.2, routes));
                }
            }
        }
        let Some((_, _, layout, routes)) = best else {
            return Err(CompileError::LayoutUnavailable(source.node, source.port));
        };
        groups.push(PortGroup {
            producer_region,
            output_index,
            layout,
            capacity_bytes: output.max_bytes,
            contract: output.clone(),
            routes,
        });
    }

    let mut nodes = Vec::new();
    let mut semantic_steps = alloc::vec![StepId(0); semantic_regions.len()];
    let mut conversion_steps: BTreeMap<(usize, usize), Vec<StepId>> = BTreeMap::new();
    for region_index in 0..semantic_regions.len() {
        for (group_index, group) in groups.iter().enumerate() {
            for (route_index, route) in group.routes.iter().enumerate() {
                if route.consumer_region != region_index {
                    continue;
                }
                let mut steps = Vec::new();
                for (path_index, kernel) in route.path.iter().enumerate() {
                    let conversion = kernel
                        .conversion
                        .clone()
                        .expect("conversion path contains conversion kernels");
                    let id = StepId(nodes.len() as u32);
                    steps.push(id);
                    nodes.push(CompiledNode {
                        id,
                        semantic_nodes: Vec::new(),
                        semantic_types: Vec::new(),
                        semantic_configs: Vec::new(),
                        kernel: kernel.id,
                        implementation_id: kernel.implementation_id,
                        resources: kernel.resources.clone(),
                        determinism: kernel.determinism,
                        lowering: kernel.lowering.clone(),
                        conversion: Some(conversion.clone()),
                        input_ports: alloc::vec!["input".to_string()],
                        output_ports: alloc::vec!["output".to_string()],
                        input_contracts: alloc::vec![conversion_port_contract(
                            &group.contract,
                            conversion.from,
                            "input",
                            if path_index == 0 {
                                group.capacity_bytes
                            } else {
                                route.path[path_index - 1]
                                    .conversion
                                    .as_ref()
                                    .expect("conversion path")
                                    .max_output_bytes
                            },
                        )],
                        output_contracts: alloc::vec![conversion_port_contract(
                            &group.contract,
                            conversion.to,
                            "output",
                            conversion.max_output_bytes,
                        )],
                        input_bindings: alloc::vec![crate::model::InputBinding::Absent],
                        output_bindings: alloc::vec![OutputBinding::Terminal],
                        partiality: crate::model::Partiality::Atomic,
                        failure: crate::model::FailureContract {
                            domains: Vec::new(),
                        },
                        effect: crate::model::Effect::Pure,
                        retry_limit: 0,
                        state: StateContract::stateless(),
                        subgraph_path: Vec::new(),
                    });
                }
                conversion_steps.insert((group_index, route_index), steps);
            }
        }
        let mut semantic = semantic_regions[region_index].clone();
        semantic.id = StepId(nodes.len() as u32);
        semantic_steps[region_index] = semantic.id;
        nodes.push(semantic);
    }

    let mut invocation_ports = graph.invocation_inputs.clone();
    invocation_ports.sort_unstable();
    invocation_ports.dedup();
    for (invocation_index, invocation) in invocation_ports.iter().enumerate() {
        let region = owner[&invocation.node];
        let semantic = &semantic_regions[region];
        if semantic.semantic_nodes.first() != Some(&invocation.node) {
            return Err(CompileError::DuplicateInput(
                invocation.node,
                invocation.port.clone(),
            ));
        }
        let input_index = descriptors[&invocation.node]
            .inputs
            .iter()
            .position(|port| port.name == invocation.port)
            .ok_or_else(|| CompileError::UnknownPort(invocation.node, invocation.port.clone()))?;
        set_invocation(
            &mut nodes,
            semantic_steps[region],
            input_index,
            invocation_index as u32,
        )?;
    }

    let mut buffers = Vec::new();
    for (group_index, group) in groups.iter().enumerate() {
        let producer = semantic_steps[group.producer_region];
        let mut consumers = Vec::new();
        for (route_index, route) in group.routes.iter().enumerate() {
            let path = &conversion_steps[&(group_index, route_index)];
            consumers.push(
                path.first()
                    .copied()
                    .unwrap_or(semantic_steps[route.consumer_region]),
            );
        }
        consumers.sort_unstable();
        consumers.dedup();
        let source_buffer = push_buffer(
            &mut buffers,
            group.layout,
            group.capacity_bytes,
            producer,
            consumers,
        );
        set_output(&mut nodes, producer, group.output_index, source_buffer)?;
        for (route_index, route) in group.routes.iter().enumerate() {
            let path = &conversion_steps[&(group_index, route_index)];
            if path.is_empty() {
                set_input(
                    &mut nodes,
                    semantic_steps[route.consumer_region],
                    route.input_index,
                    source_buffer,
                )?;
                continue;
            }
            set_input(&mut nodes, path[0], 0, source_buffer)?;
            for (index, step) in path.iter().copied().enumerate() {
                let next = path
                    .get(index + 1)
                    .copied()
                    .unwrap_or(semantic_steps[route.consumer_region]);
                let conversion = nodes[step.0 as usize]
                    .conversion
                    .as_ref()
                    .expect("conversion step");
                let output = push_buffer(
                    &mut buffers,
                    conversion.to,
                    conversion.max_output_bytes,
                    step,
                    alloc::vec![next],
                );
                set_output(&mut nodes, step, 0, output)?;
                if index + 1 < path.len() {
                    set_input(&mut nodes, next, 0, output)?;
                } else {
                    set_input(&mut nodes, next, route.input_index, output)?;
                }
            }
        }
    }
    canonicalize_buffers(&mut nodes, &mut buffers);
    synchronize_port_layouts(&mut nodes, &buffers);
    assign_aliases(&mut buffers);
    let arena_bytes = buffers
        .iter()
        .filter(|buffer| buffer.aliases.is_none())
        .try_fold(0u64, |sum, buffer| {
            sum.checked_add(buffer.capacity_bytes)
                .ok_or(CompileError::ResourceOverflow)
        })?;
    let workspace = nodes.iter().try_fold(0u64, |peak, node| {
        let mut bytes = node
            .resources
            .peak_bytes
            .checked_add(node.resources.scratch_bytes)
            .ok_or(CompileError::ResourceOverflow)?;
        if node.state.scope == StateScope::Invocation {
            bytes = bytes
                .checked_add(node.state.max_bytes)
                .ok_or(CompileError::ResourceOverflow)?;
        }
        Ok::<_, CompileError>(peak.max(bytes))
    })?;
    let peak = arena_bytes
        .checked_add(workspace)
        .ok_or(CompileError::ResourceOverflow)?;
    Ok((nodes, buffers, peak))
}

#[cfg(test)]
mod tests {
    use crate::compile::test_support::fixture;
    use crate::compile::{CompileError, Compiler};
    use crate::model::{ExecutionRealm, Layout};

    #[test]
    fn physical_lowering_is_independent_of_layout_declaration_order() {
        let (mut registry_a, graph) = fixture(false);
        for descriptor in registry_a.descriptors.values_mut() {
            for port in descriptor.inputs.iter_mut().chain(&mut descriptor.outputs) {
                port.layouts.push(Layout::TimeMajor);
            }
        }
        for kernel in registry_a.kernels.values_mut() {
            kernel.input_layouts.push(Layout::TimeMajor);
            kernel.output_layouts.push(Layout::TimeMajor);
        }
        let mut registry_b = registry_a.clone();
        for kernel in registry_b.kernels.values_mut() {
            kernel.input_layouts.reverse();
            kernel.output_layouts.reverse();
        }

        let a = Compiler::new(&registry_a, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let b = Compiler::new(&registry_b, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(a.plan_id, b.plan_id);
        assert!(
            a.buffers
                .iter()
                .all(|buffer| buffer.layout == Layout::Canonical)
        );
    }

    #[test]
    fn kernel_resources_are_included_in_peak_memory_admission() {
        let (registry, graph) = fixture(false);
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_memory_limit(128)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.peak_bytes, 128);
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_memory_limit(127)
                .compile(&graph),
            Err(CompileError::ResourceOverflow)
        );
    }
}
