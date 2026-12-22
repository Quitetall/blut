// SPDX-License-Identifier: AGPL-3.0-or-later
//! Search for the cheapest chain of layout-conversion kernels.

use alloc::vec::Vec;

use super::error::CompileError;
use super::registry::KernelRegistry;
use crate::model::{KernelDescriptor, Layout, Target};

pub(super) struct ConversionRequest<'a> {
    pub(super) target: Target,
    pub(super) semantic_type: &'a str,
    pub(super) max_bytes: u64,
    pub(super) from: Layout,
    pub(super) targets: &'a [Layout],
    pub(super) target_max_bytes: u64,
}

pub(super) struct ConversionBudget<'a> {
    pub(super) searched: &'a mut usize,
    pub(super) max_states: usize,
}

pub(super) fn conversion_path<'a>(
    registry: &'a KernelRegistry,
    request: ConversionRequest<'_>,
    budget: &mut ConversionBudget<'_>,
) -> Result<Option<Vec<&'a KernelDescriptor>>, CompileError> {
    let mut kernels: Vec<_> = registry
        .kernels
        .values()
        .filter(|kernel| {
            kernel.target == request.target
                && kernel.implements.is_empty()
                && kernel.determinism == crate::model::Determinism::BitExact
                && kernel.conversion.as_ref().is_some_and(|conversion| {
                    conversion.semantic_type == request.semantic_type
                        && kernel.input_layouts.contains(&conversion.from)
                        && kernel.output_layouts.contains(&conversion.to)
                })
        })
        .collect();
    kernels.sort_by_key(|kernel| (kernel.implementation_id, kernel.id));
    let mut frontier = alloc::vec![(
        request.from,
        request.max_bytes,
        Vec::new(),
        alloc::vec![request.from],
    )];
    let mut solutions = Vec::new();
    while let Some((layout, capacity_bytes, path, visited)) = frontier.pop() {
        *budget.searched = budget
            .searched
            .checked_add(1)
            .ok_or(CompileError::SearchLimitExceeded)?;
        if *budget.searched > budget.max_states {
            return Err(CompileError::SearchLimitExceeded);
        }
        if request.targets.contains(&layout)
            && capacity_bytes <= request.target_max_bytes
            && !path.is_empty()
        {
            solutions.push(path);
            continue;
        }
        if visited.len() >= 5 {
            continue;
        }
        for kernel in kernels.iter().rev() {
            let conversion = kernel.conversion.as_ref().expect("filtered");
            if conversion.from == layout
                && conversion.max_input_bytes >= capacity_bytes
                && !visited.contains(&conversion.to)
            {
                let mut next_path = path.clone();
                next_path.push(*kernel);
                let mut next_visited = visited.clone();
                next_visited.push(conversion.to);
                frontier.push((
                    conversion.to,
                    conversion.max_output_bytes,
                    next_path,
                    next_visited,
                ));
            }
        }
    }
    Ok(solutions.into_iter().min_by_key(|path| {
        let workspace = path
            .iter()
            .map(|kernel| {
                kernel
                    .resources
                    .peak_bytes
                    .saturating_add(kernel.resources.scratch_bytes)
            })
            .max()
            .unwrap_or_default();
        let implementations: Vec<_> = path.iter().map(|kernel| kernel.implementation_id).collect();
        let ids: Vec<_> = path.iter().map(|kernel| kernel.id).collect();
        (path.len(), workspace, implementations, ids)
    }))
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::compile::test_support::{NoTransactions, fixture};
    use crate::compile::{CompileError, CompileLimits, Compiler, KernelRegistry};
    use crate::model::{
        CompiledNode, Determinism, Edge, ExecutionRealm, Graph, ImplementationId, KernelDescriptor,
        KernelId, Layout, NodeId, OutputBinding, PortRef, ResourceEnvelope, Target,
    };

    fn conversion_kernel(id: u32, from: Layout, to: Layout) -> KernelDescriptor {
        KernelDescriptor {
            id: KernelId(id),
            implements: vec![],
            implementation_id: ImplementationId([id as u8; 32]),
            conversion: Some(crate::LayoutConversion {
                semantic_type: "sample.block".to_string(),
                from,
                to,
                max_input_bytes: 64,
                max_output_bytes: 64,
            }),
            target: Target::Host,
            input_layouts: vec![from],
            output_layouts: vec![to],
            resources: ResourceEnvelope::bounded(8, 0, 1),
            determinism: Determinism::BitExact,
            lowering: format!("convert-{from:?}-{to:?}"),
        }
    }

    /// source -> process needs one ChannelMajor -> TimeMajor conversion,
    /// whose search visits two states; source -> sink needs none.
    fn converting_fixture() -> (KernelRegistry, Graph) {
        let (mut registry, mut graph) = fixture(false);
        graph
            .edges
            .retain(|edge| !(edge.from.node == NodeId(1) && edge.to.node == NodeId(2)));
        graph.edges.push(Edge {
            from: PortRef {
                node: NodeId(0),
                port: "out".to_string(),
            },
            to: PortRef {
                node: NodeId(2),
                port: "in".to_string(),
            },
        });
        for (name, input, layout) in [
            ("source", false, Layout::ChannelMajor),
            ("process", true, Layout::TimeMajor),
            ("sink", true, Layout::ChannelMajor),
        ] {
            let descriptor = registry
                .descriptors
                .get_mut(&(name.to_string(), 1))
                .unwrap();
            let ports = if input {
                &mut descriptor.inputs
            } else {
                &mut descriptor.outputs
            };
            ports[0].layouts = vec![layout];
        }
        registry
            .kernels
            .get_mut(&KernelId(0))
            .unwrap()
            .output_layouts = vec![Layout::ChannelMajor];
        registry
            .kernels
            .get_mut(&KernelId(3))
            .unwrap()
            .input_layouts = vec![Layout::TimeMajor];
        registry
            .kernels
            .get_mut(&KernelId(6))
            .unwrap()
            .input_layouts = vec![Layout::ChannelMajor];
        registry
            .register_kernel(conversion_kernel(
                210,
                Layout::ChannelMajor,
                Layout::TimeMajor,
            ))
            .unwrap();
        (registry, graph)
    }

    #[test]
    fn conversion_budget_is_spent_across_the_whole_compile() {
        let (mut registry, graph) = converting_fixture();
        let compile = |registry: &KernelRegistry, max_conversion_states| {
            Compiler::new(registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_conversion_states,
                    ..CompileLimits::default()
                })
                .compile(&graph)
        };
        // One kernel assignment, one lowering, one two-state route.
        assert!(compile(&registry, 2).is_ok());
        assert_eq!(
            compile(&registry, 1),
            Err(CompileError::SearchLimitExceeded)
        );

        // A second sink kernel doubles the assignments, and each assignment's
        // lowering searches the same route again. The budget does not reset.
        let mut second_sink = registry.kernels[&KernelId(6)].clone();
        second_sink.id = KernelId(300);
        second_sink.implementation_id = ImplementationId([30; 32]);
        registry.register_kernel(second_sink).unwrap();
        assert_eq!(
            compile(&registry, 3),
            Err(CompileError::SearchLimitExceeded)
        );
        assert!(compile(&registry, 4).is_ok());
    }

    #[test]
    fn layout_conversion_is_explicit_and_preserves_semantic_receipts() {
        struct ConversionExecutor;
        impl crate::KernelExecutor for ConversionExecutor {
            type Value = u32;

            fn execute(
                &mut self,
                node: &CompiledNode,
                inputs: &[Option<&Self::Value>],
            ) -> Result<Vec<Self::Value>, crate::ExecutionError> {
                let input = inputs
                    .iter()
                    .flatten()
                    .next()
                    .map(|value| **value)
                    .unwrap_or_default();
                let value = if node.conversion.is_some() {
                    input
                } else {
                    input + 1
                };
                Ok(vec![value; node.output_bindings.len()])
            }
        }

        let (mut registry, mut graph) = fixture(false);
        graph
            .edges
            .retain(|edge| !(edge.from.node == NodeId(1) && edge.to.node == NodeId(2)));
        graph.edges.push(Edge {
            from: PortRef {
                node: NodeId(0),
                port: "out".to_string(),
            },
            to: PortRef {
                node: NodeId(2),
                port: "in".to_string(),
            },
        });
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .outputs[0]
            .layouts = vec![Layout::ChannelMajor];
        registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap()
            .inputs[0]
            .layouts = vec![Layout::TimeMajor];
        registry
            .descriptors
            .get_mut(&("sink".to_string(), 1))
            .unwrap()
            .inputs[0]
            .layouts = vec![Layout::ChannelMajor];
        registry
            .kernels
            .get_mut(&KernelId(0))
            .unwrap()
            .output_layouts = vec![Layout::ChannelMajor];
        registry
            .kernels
            .get_mut(&KernelId(3))
            .unwrap()
            .input_layouts = vec![Layout::TimeMajor];
        registry
            .kernels
            .get_mut(&KernelId(6))
            .unwrap()
            .input_layouts = vec![Layout::ChannelMajor];

        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_fusion(false)
                .compile(&graph),
            Err(CompileError::LayoutUnavailable(..))
        ));
        let mut expanding = conversion_kernel(210, Layout::ChannelMajor, Layout::TimeMajor);
        expanding.conversion.as_mut().unwrap().max_output_bytes = 128;
        registry.register_kernel(expanding).unwrap();
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_fusion(false)
                .compile(&graph),
            Err(CompileError::LayoutUnavailable(..))
        ));
        registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap()
            .inputs[0]
            .max_bytes = 128;
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_fusion(false)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.nodes.len(), 4);
        assert_eq!(plan.nodes[1].semantic_nodes, Vec::<NodeId>::new());
        assert!(plan.nodes[1].conversion.is_some());
        let conversion_output = plan.nodes[1].output_bindings[0];
        let OutputBinding::Buffer(conversion_output) = conversion_output else {
            panic!("conversion output must be buffered");
        };
        assert_eq!(
            plan.buffers[conversion_output.0 as usize].capacity_bytes,
            128
        );

        let roots = BTreeMap::new();
        let mut executor = ConversionExecutor;
        let mut transactions = NoTransactions;
        let result = crate::PlanExecutor::new(&mut executor, &mut transactions)
            .execute(&plan, [7; 32], roots)
            .unwrap();
        assert_eq!(result.terminal_values[&NodeId(1)], vec![2]);
        assert_eq!(result.terminal_values[&NodeId(2)], vec![2]);
        assert_eq!(result.receipt.completed_nodes, plan.order);
        assert_eq!(result.receipt.attempts.len(), 4);
        assert!(result.receipt.attempts[1].semantic_nodes.is_empty());
    }
}
