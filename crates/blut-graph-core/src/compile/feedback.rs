// SPDX-License-Identifier: AGPL-3.0-or-later
//! Feedback edges: layout alignment, physical compatibility and lowering to
//! bounded delay state.

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::contracts::compiled_port_contract_satisfies;
use super::error::CompileError;
use super::lower::spend;
use super::registry::KernelRegistry;
use crate::model::{CompiledNode, Graph, NodeDescriptor, NodeId, OutputBinding};

/// The index of the step that runs each semantic node: the first step that
/// lists it, which a scan from the front would find. Built once per pass, so
/// finding a feedback edge's steps does not scan every step per edge.
fn step_of_node(nodes: &[CompiledNode], work: &mut usize) -> BTreeMap<NodeId, usize> {
    let mut steps = BTreeMap::new();
    for (index, node) in nodes.iter().enumerate() {
        spend(work, node.semantic_nodes.len());
        for id in &node.semantic_nodes {
            steps.entry(*id).or_insert(index);
        }
    }
    steps
}

fn step_index(steps: &BTreeMap<NodeId, usize>, node: NodeId) -> Result<usize, CompileError> {
    steps
        .get(&node)
        .copied()
        .ok_or(CompileError::UnknownNode(node))
}

pub(super) fn align_feedback_layouts(
    graph: &Graph,
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    registry: &KernelRegistry,
    nodes: &mut [CompiledNode],
    work: &mut usize,
) -> Result<bool, CompileError> {
    if graph.feedback.is_empty() {
        return Ok(true);
    }
    let steps = step_of_node(nodes, work);
    let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for edge in &graph.feedback {
        spend(work, 1);
        groups.entry(edge.from.clone()).or_default().push(edge);
    }
    for (source, edges) in groups {
        let from_index = step_index(&steps, source.node)?;
        let from_port = nodes[from_index]
            .output_ports
            .iter()
            .position(|port| port == &source.port)
            .ok_or_else(|| CompileError::UnknownPort(source.node, source.port.clone()))?;
        let from_descriptor = descriptors[&source.node]
            .outputs
            .iter()
            .find(|port| port.name == source.port)
            .ok_or_else(|| CompileError::UnknownPort(source.node, source.port.clone()))?;
        let from_kernel = registry
            .kernels
            .get(&nodes[from_index].kernel)
            .ok_or_else(|| CompileError::InvalidFeedback(source.node, source.port.clone()))?;
        let producer_fixed = matches!(
            nodes[from_index].output_bindings[from_port],
            OutputBinding::Buffer(_)
        );
        let mut layouts: Vec<_> = from_descriptor
            .layouts
            .iter()
            .filter(|layout| from_kernel.output_layouts.contains(layout))
            .copied()
            .collect();
        let mut consumers = Vec::with_capacity(edges.len());
        for edge in edges {
            let to_index = step_index(&steps, edge.to.node)?;
            let to_port = nodes[to_index]
                .input_ports
                .iter()
                .position(|port| port == &edge.to.port)
                .ok_or_else(|| CompileError::UnknownPort(edge.to.node, edge.to.port.clone()))?;
            let to_descriptor = descriptors[&edge.to.node]
                .inputs
                .iter()
                .find(|port| port.name == edge.to.port)
                .ok_or_else(|| CompileError::UnknownPort(edge.to.node, edge.to.port.clone()))?;
            let to_kernel = registry
                .kernels
                .get(&nodes[to_index].kernel)
                .ok_or_else(|| CompileError::InvalidFeedback(edge.to.node, edge.to.port.clone()))?;
            layouts.retain(|layout| {
                to_descriptor.layouts.contains(layout) && to_kernel.input_layouts.contains(layout)
            });
            consumers.push((to_index, to_port));
        }
        layouts.sort_unstable();
        layouts.dedup();
        let selected = if producer_fixed {
            let current = nodes[from_index].output_contracts[from_port].layout;
            layouts.contains(&current).then_some(current)
        } else {
            layouts.first().copied()
        };
        let Some(selected) = selected else {
            return Ok(false);
        };
        nodes[from_index].output_contracts[from_port].layout = selected;
        for (to_index, to_port) in consumers {
            nodes[to_index].input_contracts[to_port].layout = selected;
        }
    }
    Ok(true)
}

pub(super) fn feedback_physical_compatible(
    graph: &Graph,
    nodes: &[CompiledNode],
    work: &mut usize,
) -> Result<bool, CompileError> {
    if graph.feedback.is_empty() {
        return Ok(true);
    }
    let steps = step_of_node(nodes, work);
    for edge in &graph.feedback {
        spend(work, 1);
        let from = &nodes[step_index(&steps, edge.from.node)?];
        let from_port = from
            .output_ports
            .iter()
            .position(|port| port == &edge.from.port)
            .ok_or_else(|| CompileError::UnknownPort(edge.from.node, edge.from.port.clone()))?;
        let to = &nodes[step_index(&steps, edge.to.node)?];
        let to_port = to
            .input_ports
            .iter()
            .position(|port| port == &edge.to.port)
            .ok_or_else(|| CompileError::UnknownPort(edge.to.node, edge.to.port.clone()))?;
        if !compiled_port_contract_satisfies(
            &from.output_contracts[from_port],
            &to.input_contracts[to_port],
        ) {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn lower_feedback(
    graph: &Graph,
    nodes: &mut [CompiledNode],
    max_feedback_edges: usize,
    work: &mut usize,
) -> Result<(Vec<crate::FeedbackPlan>, u64), CompileError> {
    // `Compiler::compile` refuses this before searching; kept so that this
    // function is bounded on its own.
    if graph.feedback.len() > max_feedback_edges {
        return Err(CompileError::CompileLimitExceeded);
    }
    let mut feedback_edges = graph.feedback.clone();
    feedback_edges.sort_by_key(|edge| (edge.from.clone(), edge.to.clone()));
    if feedback_edges
        .windows(2)
        .any(|pair| pair[0].from == pair[1].from && pair[0].to == pair[1].to)
    {
        return Err(CompileError::InvalidFeedback(
            feedback_edges[0].to.node,
            feedback_edges[0].to.port.clone(),
        ));
    }
    let steps = step_of_node(nodes, work);
    let mut plans = Vec::with_capacity(feedback_edges.len());
    let mut state_bytes = 0u64;
    for edge in feedback_edges {
        spend(work, 1);
        let from_step_index = step_index(&steps, edge.from.node)?;
        let from_port = nodes[from_step_index]
            .output_ports
            .iter()
            .position(|port| port == &edge.from.port)
            .ok_or_else(|| CompileError::UnknownPort(edge.from.node, edge.from.port.clone()))?;
        let to_step_index = step_index(&steps, edge.to.node)?;
        let to_port = nodes[to_step_index]
            .input_ports
            .iter()
            .position(|port| port == &edge.to.port)
            .ok_or_else(|| CompileError::UnknownPort(edge.to.node, edge.to.port.clone()))?;
        let output_contract = &nodes[from_step_index].output_contracts[from_port];
        let input_contract = &nodes[to_step_index].input_contracts[to_port];
        if !compiled_port_contract_satisfies(output_contract, input_contract) {
            return Err(CompileError::InvalidFeedback(
                edge.to.node,
                edge.to.port.clone(),
            ));
        }
        let value_bytes = output_contract.max_bytes;
        let bytes = value_bytes
            .checked_mul(u64::from(edge.delay.invocations))
            .ok_or(CompileError::ResourceOverflow)?;
        let id = feedback_id(plans.len())?;
        nodes[to_step_index].input_bindings[to_port] = crate::InputBinding::Feedback(id);
        plans.push(crate::FeedbackPlan {
            id,
            from_step: nodes[from_step_index].id,
            from_port: from_port as u32,
            to_step: nodes[to_step_index].id,
            to_port: to_port as u32,
            delay: edge.delay,
            state_bytes: bytes,
        });
        state_bytes = state_bytes
            .checked_add(bytes)
            .ok_or(CompileError::ResourceOverflow)?;
    }
    Ok((plans, state_bytes))
}

fn feedback_id(index: usize) -> Result<crate::FeedbackId, CompileError> {
    u32::try_from(index)
        .map(crate::FeedbackId)
        .map_err(|_| CompileError::CompileLimitExceeded)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::feedback_id;
    use crate::compile::test_support::fixture;
    use crate::compile::{CompileError, CompileLimits, Compiler};
    use crate::model::{
        CompiledPlan, ExecutionRealm, Layout, NodeId, NodeTypeRef, PortDescriptor, PortRef,
        StateContract, StateScope,
    };

    #[test]
    fn feedback_identity_conversion_is_checked() {
        assert_eq!(
            feedback_id(u32::MAX as usize),
            Ok(crate::FeedbackId(u32::MAX))
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            feedback_id(u32::MAX as usize + 1),
            Err(CompileError::CompileLimitExceeded)
        );
    }

    /// The feedback-edge limit is checked before the kernel-assignment
    /// search, which aligns every feedback edge for every assignment it
    /// lowers: what the search would find cannot mask it, and the search
    /// does no work for a graph the limit refuses.
    #[test]
    fn feedback_edge_limit_is_checked_before_the_search() {
        let (mut registry, mut graph) = fixture(false);
        let mut history = PortDescriptor::opaque("history", "sample.block", 64);
        history.optional = true;
        registry
            .descriptors
            .get_mut(&("source".into(), 1))
            .unwrap()
            .inputs
            .push(history);
        graph.feedback.push(crate::FeedbackEdge {
            from: PortRef {
                node: NodeId(1),
                port: "out".into(),
            },
            to: PortRef {
                node: NodeId(0),
                port: "history".into(),
            },
            delay: crate::DelayContract {
                invocations: 1,
                initial: crate::DelayInitial::Absent,
            },
        });
        graph.session = Some(crate::SessionContract {
            namespace: "feedback".into(),
            max_concurrent_sessions: 1,
            max_idle_millis: 1_000,
            reset_on_plan_change: true,
        });
        let compiler = |max_feedback_edges, max_search_states| {
            Compiler::new(&registry, ExecutionRealm::HostStream).with_limits(CompileLimits {
                max_feedback_edges,
                max_search_states,
                ..CompileLimits::default()
            })
        };
        // No assignment fits in one byte, and one search state is too few.
        for limited in [
            compiler(0, CompileLimits::default().max_search_states).with_memory_limit(1),
            compiler(0, 1),
        ] {
            assert_eq!(
                limited.compile(&graph),
                Err(CompileError::CompileLimitExceeded)
            );
        }
        let mut spent = crate::compile::lower::SearchSpent::default();
        assert_eq!(
            compiler(0, CompileLimits::default().max_search_states)
                .compile_spending(&graph, &mut spent),
            Err(CompileError::CompileLimitExceeded)
        );
        assert_eq!((spent.regions, spent.work), (0, 0));
        assert_eq!(
            compiler(1, CompileLimits::default().max_search_states)
                .compile(&graph)
                .unwrap()
                .feedback
                .len(),
            1
        );
    }

    #[test]
    fn session_feedback_has_explicit_binding_and_exact_bounded_state() {
        let (mut registry, mut graph) = fixture(false);
        let source = registry.descriptors.get_mut(&("source".into(), 1)).unwrap();
        let mut history = PortDescriptor::opaque("history", "sample.block", 64);
        history.optional = true;
        source.inputs.push(history);
        registry
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .state = StateContract {
            scope: StateScope::Session,
            max_bytes: 128,
            checkpoint: crate::CheckpointContract {
                mode: crate::CheckpointMode::Required,
                max_snapshot_bytes: 64,
                max_interval_invocations: 8,
            },
        };
        graph.feedback.push(crate::FeedbackEdge {
            from: PortRef {
                node: NodeId(1),
                port: "out".into(),
            },
            to: PortRef {
                node: NodeId(0),
                port: "history".into(),
            },
            delay: crate::DelayContract {
                invocations: 1,
                initial: crate::DelayInitial::Absent,
            },
        });
        graph.session = Some(crate::SessionContract {
            namespace: "patient-session".into(),
            max_concurrent_sessions: 16,
            max_idle_millis: 60_000,
            reset_on_plan_change: true,
        });

        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.feedback.len(), 1);
        assert_eq!(plan.persistent_state_bytes, 192);
        assert!(plan.nodes.iter().any(|step| {
            step.input_bindings
                .contains(&crate::InputBinding::Feedback(crate::FeedbackId(0)))
        }));
        let bytes = plan.to_aot_bytes().unwrap();
        assert!(CompiledPlan::from_aot_bytes(&bytes, crate::PlanLimits::default()).is_ok());

        graph.feedback[0].delay.invocations = 3;
        let longer_delay = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(longer_delay.feedback[0].state_bytes, 192);
        assert_eq!(longer_delay.persistent_state_bytes, 320);

        let mut overlapping_layouts = registry.clone();
        let mut overlapping_graph = graph.clone();
        overlapping_graph.feedback[0].from.node = NodeId(2);
        overlapping_graph.feedback.push(crate::FeedbackEdge {
            from: PortRef {
                node: NodeId(2),
                port: "out".into(),
            },
            to: PortRef {
                node: NodeId(1),
                port: "history-2".into(),
            },
            delay: crate::DelayContract {
                invocations: 3,
                initial: crate::DelayInitial::Absent,
            },
        });
        overlapping_layouts
            .descriptors
            .get_mut(&("source".into(), 1))
            .unwrap()
            .inputs[0]
            .layouts = vec![Layout::ChannelMajor, Layout::TimeMajor];
        overlapping_layouts
            .descriptors
            .get_mut(&("sink".into(), 1))
            .unwrap()
            .outputs[0]
            .layouts = vec![Layout::Canonical, Layout::TimeMajor];
        let mut history_2 = PortDescriptor::opaque("history-2", "sample.block", 64);
        history_2.optional = true;
        history_2.layouts = vec![Layout::ChannelMajor, Layout::TimeMajor];
        overlapping_layouts
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .inputs
            .push(history_2);
        for kernel in overlapping_layouts.kernels.values_mut() {
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "source".into(),
                    version: 1,
                }]
            {
                kernel.input_layouts = vec![Layout::ChannelMajor, Layout::TimeMajor];
            }
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "sink".into(),
                    version: 1,
                }]
            {
                kernel.output_layouts = vec![Layout::Canonical, Layout::TimeMajor];
            }
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "process".into(),
                    version: 1,
                }]
            {
                kernel.input_layouts =
                    vec![Layout::Canonical, Layout::ChannelMajor, Layout::TimeMajor];
            }
        }
        let overlapping = Compiler::new(&overlapping_layouts, ExecutionRealm::HostStream)
            .compile(&overlapping_graph)
            .unwrap();
        for feedback in &overlapping.feedback {
            assert_eq!(
                overlapping.nodes[feedback.from_step.0 as usize].output_contracts
                    [feedback.from_port as usize]
                    .layout,
                Layout::TimeMajor
            );
            assert_eq!(
                overlapping.nodes[feedback.to_step.0 as usize].input_contracts
                    [feedback.to_port as usize]
                    .layout,
                Layout::TimeMajor
            );
        }

        let mut incompatible_layouts = registry.clone();
        incompatible_layouts
            .descriptors
            .get_mut(&("source".into(), 1))
            .unwrap()
            .inputs[0]
            .layouts = vec![Layout::TimeMajor];
        incompatible_layouts
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .outputs[0]
            .layouts = vec![Layout::ChannelMajor];
        incompatible_layouts
            .descriptors
            .get_mut(&("sink".into(), 1))
            .unwrap()
            .inputs[0]
            .layouts = vec![Layout::ChannelMajor];
        for kernel in incompatible_layouts.kernels.values_mut() {
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "source".into(),
                    version: 1,
                }]
            {
                kernel.input_layouts = vec![Layout::TimeMajor];
            }
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "process".into(),
                    version: 1,
                }]
            {
                kernel.output_layouts = vec![Layout::ChannelMajor];
            }
            if kernel.implements.as_slice()
                == [NodeTypeRef {
                    type_name: "sink".into(),
                    version: 1,
                }]
            {
                kernel.input_layouts = vec![Layout::ChannelMajor];
            }
        }
        assert_eq!(
            Compiler::new(&incompatible_layouts, ExecutionRealm::HostStream)
                .compile(&graph)
                .unwrap_err(),
            CompileError::InvalidFeedback(NodeId(0), "history".into())
        );

        registry
            .descriptors
            .get_mut(&("source".into(), 1))
            .unwrap()
            .inputs[0]
            .optional = false;
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::InvalidFeedback(NodeId(0), _))
        ));
    }
}
