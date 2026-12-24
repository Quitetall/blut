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
use super::ports::PortIndex;
use super::registry::KernelRegistry;
use crate::model::{
    BufferPlan, CompiledNode, Edge, Graph, KernelDescriptor, Layout, NodeDescriptor, NodeId,
    OutputBinding, PortDescriptor, StateContract, StateScope, StepId, Target,
};
use region::Region;

pub(super) struct PhysicalLowering<'a> {
    pub(super) graph: &'a Graph,
    pub(super) order: &'a [NodeId],
    pub(super) descriptors: &'a BTreeMap<NodeId, &'a NodeDescriptor>,
    pub(super) ports: &'a PortIndex<'a>,
    /// What lowering any candidate walks besides its regions: the ports of the
    /// graph's nodes, which its regions copy, and the graph's edges, feedback
    /// edges and invocation inputs, which it binds. Charged to the region
    /// budget with the regions of every candidate after the compile's first.
    pub(super) walked: usize,
    /// For each position of `order`, the fused kernels that may start a
    /// region there (`fusion::fused_alternatives`), found once per compile:
    /// they depend on the graph and the registry, not on the kernel
    /// assignment.
    pub(super) alternatives: &'a [Vec<&'a KernelDescriptor>],
    pub(super) kernels: &'a BTreeMap<NodeId, &'a KernelDescriptor>,
    pub(super) registry: &'a KernelRegistry,
    pub(super) target: Target,
}

mod region {
    /// A semantic region's position in a candidate. Unit tests count each
    /// comparison and each use of one (`crate::probe`), as they count the
    /// model's identifiers' comparisons: matching routes to regions by
    /// comparing region numbers, once per region per route, was quadratic
    /// and, with the plain `usize` this replaced, invisible to that count.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Region(usize);

    impl Region {
        pub(super) const fn new(position: usize) -> Self {
            Self(position)
        }

        /// The position, to index the candidate's per-region tables.
        pub(super) fn index(self) -> usize {
            #[cfg(test)]
            crate::probe::compared();
            self.0
        }
    }

    impl PartialEq for Region {
        fn eq(&self, other: &Self) -> bool {
            #[cfg(test)]
            crate::probe::compared();
            self.0 == other.0
        }
    }

    impl Eq for Region {}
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
    /// Region states charged for candidate partitions: each candidate's
    /// semantic regions, and, for every candidate after the first, what its
    /// lowering walks besides them ([`PhysicalLowering::walked`]).
    pub(super) regions: usize,
    /// Candidates charged so far. The first walks the graph once, as checking
    /// its edges does, and is charged only its regions; a compile with no
    /// search lowers that one alone.
    pub(super) candidates: usize,
    /// Layout-conversion search states.
    pub(super) conversion_states: usize,
    /// Steps of the compile's loops over a graph's routes, buffers, edges and
    /// feedback edges: routes placed, alias slots examined, edges examined
    /// for fusion, feedback edges and steps examined to find their ports.
    /// Not a budget: each candidate is charged by its regions and what it
    /// walks, which is sound only while the lowering's work grows linearly
    /// with them. Tests hold it there by what no loop can leave out of the
    /// count: the identifier and region comparisons a compile makes
    /// (`crate::probe`), and its time. Port names are strings, which the probe
    /// cannot count; a test holds every binding of an edge, feedback edge or
    /// invocation input to one lookup in the port index (`PortIndex`), and
    /// times a node type of 65,536 ports, where a scan of its ports shows in
    /// any build.
    pub(super) work: usize,
}

/// Count `steps` steps of work.
pub(super) fn spend(work: &mut usize, steps: usize) {
    *work = work.saturating_add(steps);
}

#[derive(Clone)]
struct Route<'a> {
    consumer_region: Region,
    input_index: usize,
    path: Vec<&'a KernelDescriptor>,
}

struct PortGroup<'a> {
    producer_region: Region,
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
    limits: PhysicalSearchLimits,
    spent: &mut SearchSpent,
) -> Result<(Vec<CompiledNode>, Vec<BufferPlan>, u64), CompileError> {
    let mut best: Option<LoweredCandidate> = None;
    let mut first_error = None;
    let mut saw_resource_limit = false;
    let mut saw_compile_limit = false;
    let SearchSpent {
        regions,
        candidates,
        conversion_states,
        work,
    } = spent;
    let mut conversion_budget = ConversionBudget {
        searched: conversion_states,
        max_states: limits.max_conversion_states,
    };
    for_each_semantic_region_candidate(
        &context,
        limits.region_candidates,
        RegionBudget {
            spent: regions,
            candidates,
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
    let ports = context.ports;
    let registry = context.registry;
    let target = context.target;
    let owner: BTreeMap<_, _> = semantic_regions
        .iter()
        .enumerate()
        .flat_map(|(index, node)| {
            node.semantic_nodes
                .iter()
                .map(move |id| (*id, Region::new(index)))
        })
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
        let (output_index, output) = ports.output(source.node, &source.port)?;
        if output.max_bytes == 0 {
            return Err(CompileError::InvalidPortSize(source.node, source.port));
        }
        let producer_region = owner[&source.node];
        let producer_kernel = registry
            .kernels
            .get(&semantic_regions[producer_region.index()].kernel)
            .expect("compiled kernel is registered");
        let mut source_layouts: Vec<_> = output
            .layouts
            .iter()
            .filter(|layout| producer_kernel.output_layouts.contains(layout))
            .copied()
            .collect();
        source_layouts.sort_unstable();
        source_layouts.dedup();
        // Each consumer's port, region and accepted layouts, found once
        // rather than once per source layout.
        let mut consumers = Vec::with_capacity(edges.len());
        for edge in &edges {
            let (input_index, input) = ports.input(edge.to.node, &edge.to.port)?;
            let consumer_region = owner[&edge.to.node];
            let consumer_kernel = registry
                .kernels
                .get(&semantic_regions[consumer_region.index()].kernel)
                .expect("compiled kernel is registered");
            let mut targets: Vec<_> = input
                .layouts
                .iter()
                .filter(|layout| consumer_kernel.input_layouts.contains(layout))
                .copied()
                .collect();
            targets.sort_unstable();
            targets.dedup();
            consumers.push((input_index, input, consumer_region, targets));
        }

        let mut best: Option<(usize, u64, Layout, Vec<Route<'_>>)> = None;
        for source_layout in source_layouts {
            let mut routes = Vec::new();
            let mut conversion_count = 0usize;
            let mut conversion_workspace = 0u64;
            let mut valid = true;
            for (input_index, input, consumer_region, targets) in &consumers {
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
                                targets,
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
                    consumer_region: *consumer_region,
                    input_index: *input_index,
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
            routes_into[route.consumer_region.index()].push((group_index, route_index));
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
        let step = semantic_steps[owner[&invocation.node].index()];
        let semantic = &nodes[step.0 as usize];
        if semantic.semantic_nodes.first() != Some(&invocation.node) {
            return Err(CompileError::DuplicateInput(
                invocation.node,
                invocation.port.clone(),
            ));
        }
        let (input_index, _) = ports.input(invocation.node, &invocation.port)?;
        set_invocation(&mut nodes, step, input_index, invocation_index as u32)?;
    }

    let mut buffers = Vec::new();
    for (group_index, group) in groups.iter().enumerate() {
        let producer = semantic_steps[group.producer_region.index()];
        let mut consumers = Vec::new();
        for (route_index, route) in group.routes.iter().enumerate() {
            let path = &conversion_steps[&(group_index, route_index)];
            consumers.push(
                path.first()
                    .copied()
                    .unwrap_or(semantic_steps[route.consumer_region.index()]),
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
                    semantic_steps[route.consumer_region.index()],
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
                    .unwrap_or(semantic_steps[route.consumer_region.index()]);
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

    use alloc::vec::Vec;

    use super::SearchSpent;
    use crate::compile::test_support::fixture;
    use crate::compile::{CompileError, CompileLimits, Compiler, KernelRegistry};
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

    /// `count` nodes of a type `wide` with `width` optional inputs and `width`
    /// outputs, each node's outputs feeding the next node's inputs port by
    /// port, and two kernels for the type: `2^count` kernel assignments, each
    /// lowered as one candidate (nothing fuses).
    fn wide_chain(count: u32, width: usize) -> (KernelRegistry, Graph) {
        let (mut registry, mut graph) = fixture(false);
        let ports = |prefix: &str, optional: bool| {
            (0..width)
                .map(|index| {
                    let mut port = PortDescriptor::opaque(
                        alloc::format!("{prefix}{index}"),
                        "sample.block",
                        64,
                    );
                    port.optional = optional;
                    port
                })
                .collect::<Vec<_>>()
        };
        let mut wide = registry.descriptors[&("process".to_string(), 1)].clone();
        wide.type_name = "wide".to_string();
        wide.inputs = ports("in", true);
        wide.outputs = ports("out", false);
        registry.register_descriptor(wide).unwrap();
        for id in [60u8, 61] {
            registry
                .register_kernel(KernelDescriptor {
                    id: KernelId(u32::from(id)),
                    implements: vec![NodeTypeRef {
                        type_name: "wide".to_string(),
                        version: 1,
                    }],
                    implementation_id: ImplementationId([id; 32]),
                    conversion: None,
                    target: Target::Host,
                    input_layouts: vec![Layout::Canonical],
                    output_layouts: vec![Layout::Canonical],
                    resources: ResourceEnvelope::bounded(64, 0, 1),
                    determinism: Determinism::BitExact,
                    lowering: alloc::format!("test.wide.{id}"),
                })
                .unwrap();
        }
        graph.nodes = (0..count)
            .map(|id| NodeInstance {
                id: NodeId(id),
                descriptor: "wide".to_string(),
                descriptor_version: 1,
                config: BTreeMap::new(),
            })
            .collect();
        graph.edges = (1..count)
            .flat_map(|id| {
                (0..width).map(move |port| Edge {
                    from: PortRef {
                        node: NodeId(id - 1),
                        port: alloc::format!("out{port}"),
                    },
                    to: PortRef {
                        node: NodeId(id),
                        port: alloc::format!("in{port}"),
                    },
                })
            })
            .collect();
        (registry, graph)
    }

    /// `source` with `width` outputs, each read by its own input of `sink`.
    fn wide_fan_in(width: usize) -> (KernelRegistry, Graph) {
        let (mut registry, mut graph) = fixture(false);
        let ports = |prefix: &str| {
            (0..width)
                .map(|index| {
                    PortDescriptor::opaque(alloc::format!("{prefix}{index}"), "sample.block", 64)
                })
                .collect::<Vec<_>>()
        };
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .outputs = ports("out");
        registry
            .descriptors
            .get_mut(&("sink".to_string(), 1))
            .unwrap()
            .inputs = ports("in");
        graph.nodes.retain(|node| node.id != NodeId(1));
        graph.edges = (0..width)
            .map(|index| Edge {
                from: PortRef {
                    node: NodeId(0),
                    port: alloc::format!("out{index}"),
                },
                to: PortRef {
                    node: NodeId(2),
                    port: alloc::format!("in{index}"),
                },
            })
            .collect();
        (registry, graph)
    }

    /// Compile `graph` with `max_region_states`, and say what was charged and
    /// how many candidates.
    fn compile_charged(
        registry: &KernelRegistry,
        graph: &Graph,
        max_region_states: usize,
    ) -> (Result<crate::AuthorizedPlan, CompileError>, usize, usize) {
        let mut spent = SearchSpent::default();
        let plan = Compiler::new(registry, ExecutionRealm::HostStream)
            .with_limits(CompileLimits {
                max_region_states,
                ..CompileLimits::default()
            })
            .compile_spending(graph, &mut spent);
        (plan, spent.regions, spent.candidates)
    }

    /// A search's candidates are charged for what lowering them walks, not
    /// only for their regions: every port of the graph's nodes, which their
    /// regions copy, and every edge, which they bind. Charged one per region,
    /// a search over node types of many ports bound by many edges did far
    /// more work than it was charged for: 16 nodes of 256 inputs and 256
    /// outputs with two kernels each passed every default limit. The first
    /// candidate's walk is the compile's own, and is not charged.
    #[test]
    fn each_candidate_is_charged_for_the_ports_and_edges_it_walks() {
        let (count, width) = (4u32, 64usize);
        let (registry, graph) = wide_chain(count, width);
        let candidates = 1usize << count;
        let walked = count as usize * 2 * width + graph.edges.len();
        let charged = candidates * count as usize + (candidates - 1) * walked;
        let (plan, spent, lowered) = compile_charged(&registry, &graph, charged);
        assert_eq!(plan.unwrap().nodes.len(), count as usize);
        assert_eq!(lowered, candidates);
        assert_eq!(spent, charged, "{candidates} candidates of {count} regions");
        assert_eq!(
            compile_charged(&registry, &graph, charged - 1).0,
            Err(CompileError::SearchLimitExceeded)
        );
    }

    /// A compile with nothing to search, one kernel per node and nothing to
    /// fuse, lowers one candidate and is charged its regions alone, so a
    /// graph within `max_semantic_nodes` always fits the default budget.
    /// Charged its walk too, 4,096 nodes of 128 inputs and 128 outputs, one
    /// edge between each pair, were refused with `SearchLimitExceeded` under
    /// the default limits, though nothing was searched.
    #[test]
    fn a_compile_with_one_candidate_is_charged_its_regions_alone() {
        let (count, width) = (8u32, 128usize);
        let (mut registry, mut graph) = wide_chain(count, width);
        registry.kernels.remove(&KernelId(61));
        graph.edges.retain(|edge| edge.to.port == "in0");
        let walked = count as usize * 2 * width + graph.edges.len();
        assert!(walked > 16 * count as usize);
        let (plan, spent, lowered) = compile_charged(&registry, &graph, count as usize);
        assert_eq!(plan.unwrap().nodes.len(), count as usize);
        assert_eq!((spent, lowered), (count as usize, 1));
        assert_eq!(
            compile_charged(&registry, &graph, count as usize - 1).0,
            Err(CompileError::SearchLimitExceeded)
        );
    }

    /// The region budget stands for the lowering's work only while that work
    /// is linear in the graph. Placing conversion steps, aliasing buffers,
    /// judging fusion windows and finding feedback ports each scanned the
    /// whole graph once per region, buffer, window or edge, which is
    /// quadratic in a graph like this one.
    ///
    /// What is counted is every comparison of a node, step, buffer, kernel or
    /// feedback identifier, and every comparison or use of a candidate's
    /// region number (`crate::probe`), which a scan makes however it is
    /// written, not the steps the loops report for themselves (`work`): an
    /// index lookup costs a logarithmic number of comparisons, a scan one per
    /// element. Matching each route to its region by comparing region
    /// numbers, once per region per route, is such a scan. A graph 64 times
    /// larger costs more comparisons per element, by the growth of the
    /// logarithm; each of the old scans cost over four times as many per
    /// element at this size, and more beyond it.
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

    /// Wall time is the one measure no scan can skip, a scan of what the
    /// probe does not count (port names, layouts, labels) included. At these
    /// sizes an unoptimized build's timings are dominated by overhead the
    /// optimizer removes, so this runs under `cargo test --release`.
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

    /// How many distinct ports `ports` names.
    fn distinct<'p>(ports: impl Iterator<Item = &'p PortRef>) -> u64 {
        ports.collect::<alloc::collections::BTreeSet<_>>().len() as u64
    }

    /// Every edge, feedback edge and invocation input the compile binds finds
    /// its port through the port index, once per binding: checking the
    /// graph's edges, lowering each candidate, aligning and checking the
    /// feedback edges of each kernel assignment, and lowering the selected
    /// plan's feedback. A port name is a string, whose comparisons the probe
    /// cannot count, so a binding that finds its port by scanning its node
    /// type's ports, quadratic for a type with many ports bound by many
    /// edges, would not show in `compile_work_is_linear_in_the_graph`; it
    /// shows here, missing from the count of lookups.
    #[test]
    fn every_port_binding_goes_through_the_port_index() {
        let count = 16u32;
        let (registry, mut graph) = fan_out_chain(count);
        // The first process's input is bound at invocation, not by an edge.
        graph.nodes.retain(|node| node.id != NodeId(0));
        graph.edges.retain(|edge| edge.from.node != NodeId(0));
        graph.invocation_inputs = vec![PortRef {
            node: NodeId(1),
            port: "in".to_string(),
        }];
        let edges = graph.edges.len() as u64;
        let edge_sources = distinct(graph.edges.iter().map(|edge| &edge.from));
        let feedback = graph.feedback.len() as u64;
        let feedback_sources = distinct(graph.feedback.iter().map(|edge| &edge.from));
        let invocations = graph.invocation_inputs.len() as u64;
        // Without fusion every edge joins two regions, and there is one
        // kernel assignment of one candidate.
        let mut spent = SearchSpent::default();
        let (plan, lookups) = crate::probe::port_lookups(|| {
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_fusion(false)
                .compile_spending(&graph, &mut spent)
        });
        assert_eq!(plan.unwrap().feedback.len(), count as usize);
        assert_eq!(spent.candidates, 1);
        let checked = 2 * edges + 2 * feedback + invocations;
        let lowered = edge_sources + edges + invocations;
        let aligned = feedback_sources + feedback;
        let compatible = 2 * feedback;
        let feedback_lowered = 2 * feedback;
        assert_eq!(
            lookups,
            checked + lowered + aligned + compatible + feedback_lowered,
            "ports found through the index: {checked} expected checking edges, \
             {lowered} lowering, {aligned} aligning feedback, {compatible} \
             checking it, {feedback_lowered} lowering it"
        );
    }

    /// The fused kernels that may start a region at each node are found once
    /// per compile, among those whose first node type is the node's. Found
    /// for every kernel assignment, by examining every registered kernel at
    /// every node, they made the registry's size a factor of the time per
    /// region state charged: with 4,000 kernels for a node type this graph
    /// does not use, half of them fused, its 1,024 assignments took about 14
    /// times as long in an unoptimized build. Timed in any build: the scan
    /// outweighs the overhead an optimizer removes.
    #[test]
    fn compile_time_does_not_grow_with_unrelated_kernels() {
        let (registry, graph) = wide_chain(10, 1);
        let mut crowded = registry.clone();
        for index in 0..4_000u32 {
            let length = if index % 2 == 0 { 1 } else { 2 };
            crowded
                .register_kernel(KernelDescriptor {
                    id: KernelId(10_000 + index),
                    implements: vec![
                        NodeTypeRef {
                            type_name: "process".to_string(),
                            version: 1,
                        };
                        length
                    ],
                    implementation_id: ImplementationId([200; 32]),
                    conversion: None,
                    target: Target::Host,
                    input_layouts: vec![Layout::Canonical],
                    output_layouts: vec![Layout::Canonical],
                    resources: ResourceEnvelope::bounded(64, 0, 1),
                    determinism: Determinism::BitExact,
                    lowering: "test.unrelated".to_string(),
                })
                .unwrap();
        }
        let nanos = |registry: &KernelRegistry| {
            let compiler = Compiler::new(registry, ExecutionRealm::HostStream);
            fastest(|| compiler.compile(&graph).unwrap())
        };
        let base = nanos(&registry);
        let with_unrelated = nanos(&crowded);
        std::eprintln!("ns per compile {base}, {with_unrelated} with 4,000 unrelated kernels");
        assert!(
            with_unrelated <= 3 * base,
            "{with_unrelated} ns with 4,000 unrelated kernels, {base} ns without"
        );
    }

    /// The fastest of three runs of `run`, in nanoseconds.
    fn fastest<T>(mut run: impl FnMut() -> T) -> u128 {
        (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                run();
                start.elapsed().as_nanos()
            })
            .min()
            .expect("three runs")
    }

    /// A port is found by name through an index of its node type's ports,
    /// not a scan of them: binding each of `width` edges to its ports by scan
    /// cost `width` comparisons each, in `verify_edges` and in every
    /// candidate's lowering. Port names are strings, which `crate::probe`
    /// does not count, so besides the count of index lookups
    /// (`every_port_binding_goes_through_the_port_index`), which a scan
    /// added beside a lookup would not change, this is timed. It runs in any
    /// build: at 65,536 ports one scan, wherever it is, outweighs what an
    /// optimizer removes. Unoptimized, a scan per edge in the lowering and in
    /// `verify_edges` cost 75 and 590 microseconds per port at 4,096 and
    /// 65,536 ports; through the index, 20 to 36 at either width.
    #[test]
    fn compile_time_is_linear_in_a_node_types_ports() {
        let nanos_per_port = |width: usize| {
            let (registry, graph) = wide_fan_in(width);
            let compiler = Compiler::new(&registry, ExecutionRealm::HostStream);
            fastest(|| compiler.compile(&graph).unwrap()) / width as u128
        };
        let small = nanos_per_port(4096);
        let large = nanos_per_port(65_536);
        std::eprintln!("ns per port {small} at 4096, {large} at 65536");
        assert!(
            large <= 3 * small,
            "{large} ns per port at 65536, {small} ns at 4096"
        );
    }

    /// What the region budget charges is what lowering costs, however many
    /// ports the node types declare: time per region state charged is about
    /// the same for ten nodes of 256 inputs and 256 outputs, two kernels each,
    /// as for a long chain of nodes of one or two ports. Charged one per
    /// region, the ten wide nodes cost hundreds of times as much per state,
    /// and compiled in seconds where the default budget now refuses them.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "times an optimized build; run with cargo test --release"
    )]
    fn compile_time_per_region_state_does_not_grow_with_ports() {
        let nanos_per_state = |(registry, graph): (KernelRegistry, Graph), refused: bool| {
            let compiler = Compiler::new(&registry, ExecutionRealm::HostStream);
            let mut charged = 0;
            let nanos = fastest(|| {
                let mut spent = SearchSpent::default();
                let plan = compiler.compile_spending(&graph, &mut spent);
                assert_eq!(
                    plan.as_ref().err(),
                    refused.then_some(&CompileError::SearchLimitExceeded)
                );
                charged = spent.regions;
            });
            nanos / charged as u128
        };
        let narrow = nanos_per_state(fan_out_chain(1024), false);
        let wide = nanos_per_state(wide_chain(10, 256), true);
        std::eprintln!("ns per region state {narrow} narrow, {wide} wide");
        assert!(
            wide <= 10 * narrow.max(1),
            "{wide} ns per region state for wide node types, {narrow} for narrow"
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
