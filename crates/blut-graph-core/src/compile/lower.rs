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
use super::fusion::{RegionBudget, for_each_semantic_region_candidate, fused_alternatives};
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
    /// Steps of the compile's loops over a graph's routes, buffers, edges and
    /// feedback edges: routes placed, alias slots examined, edges examined
    /// for fusion, feedback edges and steps examined to find their ports.
    /// Not a budget: each candidate is charged by its regions, which is sound
    /// only while the lowering's work grows linearly with them. Tests hold it
    /// there by what no loop can leave out of the count: the identifier
    /// comparisons a compile makes, and, in an optimized build, its time.
    pub(super) work: usize,
}

/// Count `steps` steps of work.
pub(super) fn spend(work: &mut usize, steps: usize) {
    *work = work.saturating_add(steps);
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
        work,
    } = spent;
    let mut conversion_budget = ConversionBudget {
        searched: conversion_states,
        max_states: limits.max_conversion_states,
    };
    let alternatives = fused_alternatives(&context, fuse, work);
    for_each_semantic_region_candidate(
        &context,
        &alternatives,
        limits.region_candidates,
        RegionBudget {
            spent: regions,
            max_regions: limits.max_region_states,
        },
        |semantic_regions| {
            match lower_semantic_regions(&context, semantic_regions, &mut conversion_budget, work) {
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
    work: &mut usize,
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

    // Each region's routes, in group then route order: a region's conversion
    // steps run just before it. Bucketed once, so placing the steps visits
    // each route once rather than once per region.
    let mut routes_into: Vec<Vec<(usize, usize)>> = alloc::vec![Vec::new(); semantic_regions.len()];
    for (group_index, group) in groups.iter().enumerate() {
        for (route_index, route) in group.routes.iter().enumerate() {
            routes_into[route.consumer_region].push((group_index, route_index));
        }
    }
    let mut nodes = Vec::new();
    let mut semantic_steps = alloc::vec![StepId(0); semantic_regions.len()];
    let mut conversion_steps: BTreeMap<(usize, usize), Vec<StepId>> = BTreeMap::new();
    // Each region moves into the plan; nothing it holds is copied.
    for ((region_index, routes), mut semantic) in
        routes_into.iter().enumerate().zip(semantic_regions)
    {
        for &(group_index, route_index) in routes {
            spend(work, 1);
            let group = &groups[group_index];
            let route = &group.routes[route_index];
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
        semantic.id = StepId(nodes.len() as u32);
        semantic_steps[region_index] = semantic.id;
        nodes.push(semantic);
    }

    let mut invocation_ports = graph.invocation_inputs.clone();
    invocation_ports.sort_unstable();
    invocation_ports.dedup();
    for (invocation_index, invocation) in invocation_ports.iter().enumerate() {
        let region = owner[&invocation.node];
        let semantic = &nodes[semantic_steps[region].0 as usize];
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
    assign_aliases(&mut buffers, work);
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
    use alloc::collections::BTreeMap;
    use alloc::string::ToString;
    use alloc::vec;

    use super::SearchSpent;
    use crate::compile::test_support::fixture;
    use crate::compile::{CompileError, Compiler, KernelRegistry};
    use crate::model::{
        Determinism, Edge, ExecutionRealm, Graph, ImplementationId, KernelDescriptor, KernelId,
        Layout, NodeId, NodeInstance, NodeTypeRef, PortDescriptor, PortRef, ResourceEnvelope,
        Target,
    };

    /// `source -> p1 -> ... -> pN`, each `pi` also feeding sink `si`, and each
    /// `si` feeding its own optional `history` input back. The sinks run after
    /// every process, so all `N` process buffers are live at once; every
    /// adjacent pair of processes matches a registered fused kernel but fans
    /// out, so it is examined and refused; and every sink is a feedback
    /// cycle of its own.
    fn fan_out_chain(count: u32) -> (KernelRegistry, Graph) {
        let (mut registry, mut graph) = fixture(false);
        let mut history = PortDescriptor::opaque("history", "sample.block", 64);
        history.optional = true;
        registry
            .descriptors
            .get_mut(&("sink".to_string(), 1))
            .unwrap()
            .inputs
            .push(history);
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(500),
                implements: vec![
                    NodeTypeRef {
                        type_name: "process".to_string(),
                        version: 1,
                    },
                    NodeTypeRef {
                        type_name: "process".to_string(),
                        version: 1,
                    },
                ],
                implementation_id: ImplementationId([50; 32]),
                conversion: None,
                target: Target::Host,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::Canonical],
                resources: ResourceEnvelope::bounded(64, 0, 1),
                determinism: Determinism::BitExact,
                lowering: "test.fused.process-process".to_string(),
            })
            .unwrap();
        let node = |id: u32, descriptor: &str| NodeInstance {
            id: NodeId(id),
            descriptor: descriptor.to_string(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        };
        let port = |node: u32, port: &str| PortRef {
            node: NodeId(node),
            port: port.to_string(),
        };
        graph.nodes = core::iter::once(node(0, "source"))
            .chain((1..=count).map(|id| node(id, "process")))
            .chain((1..=count).map(|id| node(count + id, "sink")))
            .collect();
        graph.edges = (1..=count)
            .flat_map(|id| {
                [
                    Edge {
                        from: port(id - 1, "out"),
                        to: port(id, "in"),
                    },
                    Edge {
                        from: port(id, "out"),
                        to: port(count + id, "in"),
                    },
                ]
            })
            .collect();
        graph.feedback = (1..=count)
            .map(|id| crate::FeedbackEdge {
                from: port(count + id, "out"),
                to: port(count + id, "history"),
                delay: crate::DelayContract {
                    invocations: 1,
                    initial: crate::DelayInitial::Absent,
                },
            })
            .collect();
        graph.session = Some(crate::SessionContract {
            namespace: "work".into(),
            max_concurrent_sessions: 1,
            max_idle_millis: 1_000,
            reset_on_plan_change: true,
        });
        (registry, graph)
    }

    /// The region budget stands for the lowering's work only while that work
    /// is linear in the graph. Placing conversion steps, aliasing buffers,
    /// judging fusion windows and finding feedback ports each scanned the
    /// whole graph once per region, buffer, window or edge, which is
    /// quadratic in a graph like this one.
    ///
    /// What is counted is every comparison of a node, step, buffer, kernel or
    /// feedback identifier (`crate::probe`), which a scan makes however it is
    /// written, not the steps the loops report for themselves (`work`): an
    /// index lookup costs a logarithmic number of comparisons, a scan one per
    /// element. A graph 64 times larger costs more comparisons per element,
    /// by the growth of the logarithm; each of the old scans cost over four
    /// times as many per element at this size, and more beyond it.
    #[test]
    fn compile_work_is_linear_in_the_graph() {
        let measure = |count| {
            let (registry, graph) = fan_out_chain(count);
            let mut spent = SearchSpent::default();
            let (plan, compared) = crate::probe::comparisons(|| {
                Compiler::new(&registry, ExecutionRealm::HostStream)
                    .compile_spending(&graph, &mut spent)
                    .unwrap()
            });
            assert_eq!(plan.feedback.len(), count as usize);
            let size = graph.nodes.len() + graph.edges.len() + graph.feedback.len();
            assert!(
                spent.work <= 8 * size,
                "{} steps of work for a graph of {size}",
                spent.work
            );
            (compared, size as u64)
        };
        let (small, small_size) = measure(128);
        let (large, large_size) = measure(8192);
        std::eprintln!("comparisons {small} for {small_size}, {large} for {large_size}");
        // Per element, the larger graph may cost at most three times as many
        // comparisons.
        assert!(
            large * small_size <= 3 * small * large_size,
            "{large} comparisons for a graph of {large_size}, {small} for {small_size}"
        );
    }

    /// Wall time is the one measure no scan can skip, the loop that places
    /// conversion steps included: it compares region numbers, not
    /// identifiers. An unoptimized build's timings are dominated by overhead
    /// the optimizer removes, so this runs under `cargo test --release`.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "times an optimized build; run with cargo test --release"
    )]
    fn compile_time_is_linear_in_the_graph() {
        let nanos_per_element = |count| {
            let (registry, graph) = fan_out_chain(count);
            let size = graph.nodes.len() + graph.edges.len() + graph.feedback.len();
            let compiler = Compiler::new(&registry, ExecutionRealm::HostStream);
            let fastest = (0..3)
                .map(|_| {
                    let start = std::time::Instant::now();
                    compiler.compile(&graph).unwrap();
                    start.elapsed()
                })
                .min()
                .expect("three runs");
            fastest.as_nanos() / size as u128
        };
        let small = nanos_per_element(1024);
        let large = nanos_per_element(16_384);
        std::eprintln!("ns per element {small} at 1024, {large} at 16384");
        assert!(
            large <= 3 * small,
            "{large} ns per element at 16384, {small} ns at 1024"
        );
    }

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
