// SPDX-License-Identifier: AGPL-3.0-or-later
//! Validation of hierarchical subgraph schemas and of a descriptor's lowering
//! onto one.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use super::error::CompileError;
use crate::model::{NodeDescriptor, PortDescriptor};

pub(super) fn subgraph_implements_descriptor(
    schema: &crate::SubgraphSchema,
    descriptor: &NodeDescriptor,
    descriptors: &BTreeMap<(String, u32), NodeDescriptor>,
) -> bool {
    fn interface_matches(
        schema: &crate::SubgraphSchema,
        interface: &crate::SubgraphInterfacePort,
        expected: &PortDescriptor,
        descriptors: &BTreeMap<(String, u32), NodeDescriptor>,
        input: bool,
    ) -> bool {
        let Some(node) = schema
            .nodes
            .iter()
            .find(|node| node.id == interface.inner.node)
        else {
            return false;
        };
        let Some(descriptor) =
            descriptors.get(&(node.node_type.type_name.clone(), node.node_type.version))
        else {
            return false;
        };
        let ports = if input {
            &descriptor.inputs
        } else {
            &descriptor.outputs
        };
        let Some(inner) = ports.iter().find(|port| port.name == interface.inner.port) else {
            return false;
        };
        let mut inner = inner.clone();
        inner.name = interface.name.clone();
        &inner == expected
    }

    schema.inputs.len() == descriptor.inputs.len()
        && schema.outputs.len() == descriptor.outputs.len()
        && descriptor.inputs.iter().all(|expected| {
            schema
                .inputs
                .iter()
                .find(|interface| interface.name == expected.name)
                .is_some_and(|interface| {
                    interface_matches(schema, interface, expected, descriptors, true)
                })
        })
        && descriptor.outputs.iter().all(|expected| {
            schema
                .outputs
                .iter()
                .find(|interface| interface.name == expected.name)
                .is_some_and(|interface| {
                    interface_matches(schema, interface, expected, descriptors, false)
                })
        })
}

pub(super) fn subgraph_is_acyclic(schema: &crate::SubgraphSchema) -> bool {
    let mut indegree: BTreeMap<_, usize> = schema.nodes.iter().map(|node| (node.id, 0)).collect();
    let mut outgoing: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for edge in &schema.edges {
        let Some(degree) = indegree.get_mut(&edge.to.node) else {
            return false;
        };
        *degree += 1;
        outgoing
            .entry(edge.from.node)
            .or_default()
            .push(edge.to.node);
    }
    let mut ready: Vec<_> = indegree
        .iter()
        .filter_map(|(node, degree)| (*degree == 0).then_some(*node))
        .collect();
    let mut visited = 0usize;
    while let Some(node) = ready.pop() {
        visited += 1;
        for target in outgoing.get(&node).into_iter().flatten() {
            let Some(degree) = indegree.get_mut(target) else {
                return false;
            };
            *degree -= 1;
            if *degree == 0 {
                ready.push(*target);
            }
        }
    }
    visited == schema.nodes.len()
}

/// What walking subgraph schemas may spend, and has spent, in one compile or
/// one plan decode. It is created once and passed by `&mut` to every
/// [`validate_subgraph_path`] call, so the entry limit bounds the whole
/// compile; a fresh count per node instance would let a graph multiply its
/// way past it with many instances.
pub(super) struct SubgraphBudget {
    max_depth: usize,
    max_entries: usize,
    searched: usize,
}

impl SubgraphBudget {
    pub(super) const fn new(max_depth: usize, max_entries: usize) -> Self {
        Self {
            max_depth,
            max_entries,
            searched: 0,
        }
    }
}

pub(super) fn validate_subgraph_path(
    schemas: &BTreeMap<crate::SubgraphId, crate::SubgraphSchema>,
    root: crate::SubgraphId,
    budget: &mut SubgraphBudget,
) -> Result<(), CompileError> {
    let mut pending = alloc::vec![(root, 1usize, BTreeSet::new())];
    while let Some((id, depth, mut ancestors)) = pending.pop() {
        let schema = schemas.get(&id).ok_or(CompileError::UnknownSubgraph(id))?;
        budget.searched = budget
            .searched
            .checked_add(schema.nodes.len())
            .and_then(|count| count.checked_add(schema.edges.len()))
            .and_then(|count| count.checked_add(schema.inputs.len()))
            .and_then(|count| count.checked_add(schema.outputs.len()))
            .ok_or(CompileError::SubgraphEntryLimitExceeded)?;
        if budget.searched > budget.max_entries {
            return Err(CompileError::SubgraphEntryLimitExceeded);
        }
        if depth > budget.max_depth {
            return Err(CompileError::SubgraphDepthExceeded);
        }
        if !ancestors.insert(id) {
            return Err(CompileError::InvalidSubgraph(id));
        }
        for child in schema.nodes.iter().filter_map(|node| node.child) {
            pending.push((child, depth + 1, ancestors.clone()));
        }
    }
    Ok(())
}

fn config_type_satisfies(outer: &crate::ConfigType, inner: &crate::ConfigType) -> bool {
    match (outer, inner) {
        (crate::ConfigType::Bool, crate::ConfigType::Bool) => true,
        (
            crate::ConfigType::I64 {
                minimum: outer_min,
                maximum: outer_max,
            },
            crate::ConfigType::I64 {
                minimum: inner_min,
                maximum: inner_max,
            },
        ) => outer_min >= inner_min && outer_max <= inner_max,
        (
            crate::ConfigType::U64 {
                minimum: outer_min,
                maximum: outer_max,
            },
            crate::ConfigType::U64 {
                minimum: inner_min,
                maximum: inner_max,
            },
        ) => outer_min >= inner_min && outer_max <= inner_max,
        (
            crate::ConfigType::Text {
                max_bytes: outer_max,
            },
            crate::ConfigType::Text {
                max_bytes: inner_max,
            },
        )
        | (
            crate::ConfigType::Bytes {
                max_bytes: outer_max,
            },
            crate::ConfigType::Bytes {
                max_bytes: inner_max,
            },
        ) => outer_max <= inner_max,
        (
            crate::ConfigType::Choice {
                values: outer_values,
            },
            crate::ConfigType::Choice {
                values: inner_values,
            },
        ) => outer_values
            .iter()
            .all(|value| inner_values.contains(value)),
        (
            crate::ConfigType::Choice {
                values: outer_values,
            },
            crate::ConfigType::Text { max_bytes },
        ) => outer_values
            .iter()
            .all(|value| value.len() <= *max_bytes as usize),
        _ => false,
    }
}

pub(super) fn validate_subgraph_lowering(
    descriptor: &NodeDescriptor,
    lowering: &crate::SubgraphLowering,
    schemas: &BTreeMap<crate::SubgraphId, crate::SubgraphSchema>,
    descriptors: &BTreeMap<(String, u32), NodeDescriptor>,
) -> Result<(), CompileError> {
    let schema = schemas
        .get(&lowering.subgraph)
        .ok_or(CompileError::UnknownSubgraph(lowering.subgraph))?;
    let input_names: BTreeSet<_> = descriptor
        .inputs
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    let output_names: BTreeSet<_> = descriptor
        .outputs
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    let mapped_inputs: BTreeSet<_> = lowering
        .input_map
        .iter()
        .map(|map| map.outer.as_str())
        .collect();
    let mapped_outputs: BTreeSet<_> = lowering
        .output_map
        .iter()
        .map(|map| map.outer.as_str())
        .collect();
    let inner_inputs: BTreeSet<_> = schema
        .inputs
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    let inner_outputs: BTreeSet<_> = schema
        .outputs
        .iter()
        .map(|port| port.name.as_str())
        .collect();
    let outer_fields: BTreeMap<_, _> = descriptor
        .config
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field))
        .collect();
    let mapped_outer_fields: BTreeSet<_> = lowering
        .config_map
        .iter()
        .map(|map| map.outer.as_str())
        .collect();
    let inner_nodes: BTreeMap<_, _> = schema.nodes.iter().map(|node| (node.id, node)).collect();
    let mut config_targets = BTreeSet::new();
    let invalid_config_map = lowering.config_map.iter().any(|map| {
        let Some(outer) = outer_fields.get(map.outer.as_str()) else {
            return true;
        };
        let Some(node) = inner_nodes.get(&map.node) else {
            return true;
        };
        let Some(inner_descriptor) =
            descriptors.get(&(node.node_type.type_name.clone(), node.node_type.version))
        else {
            return true;
        };
        let Some(inner) = inner_descriptor
            .config
            .fields
            .iter()
            .find(|field| field.name == map.inner)
        else {
            return true;
        };
        !config_targets.insert((map.node, map.inner.as_str()))
            || !config_type_satisfies(&outer.value_type, &inner.value_type)
    });
    if input_names != mapped_inputs
        || output_names != mapped_outputs
        || lowering.input_map.len() != input_names.len()
        || lowering.output_map.len() != output_names.len()
        || lowering
            .input_map
            .iter()
            .any(|map| !inner_inputs.contains(map.inner.as_str()))
        || lowering
            .output_map
            .iter()
            .any(|map| !inner_outputs.contains(map.inner.as_str()))
        || lowering
            .input_map
            .iter()
            .map(|map| map.inner.as_str())
            .collect::<BTreeSet<_>>()
            .len()
            != lowering.input_map.len()
        || lowering
            .output_map
            .iter()
            .map(|map| map.inner.as_str())
            .collect::<BTreeSet<_>>()
            .len()
            != lowering.output_map.len()
        || invalid_config_map
        || mapped_outer_fields != outer_fields.keys().copied().collect()
    {
        return Err(CompileError::InvalidSubgraph(lowering.subgraph));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::vec;

    use crate::compile::test_support::{fixture, lower_onto_leaf};
    use crate::compile::{CompileError, CompileLimits, Compiler, subgraph_identity};
    use crate::model::{Edge, ExecutionRealm, NodeId, NodeInstance, NodeTypeRef, PortRef};

    #[test]
    fn subgraph_entry_limit_bounds_the_whole_compile() {
        let (mut registry, mut graph) = fixture(false);
        lower_onto_leaf(&mut registry, "process");
        let compile = |registry: &crate::compile::KernelRegistry,
                       graph: &crate::Graph,
                       max_subgraph_entries| {
            Compiler::new(registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_subgraph_entries,
                    ..CompileLimits::default()
                })
                .compile(graph)
        };
        // The leaf costs three entries.
        assert_eq!(
            compile(&registry, &graph, 2),
            Err(CompileError::SubgraphEntryLimitExceeded)
        );
        compile(&registry, &graph, 3).unwrap();

        // Fifty more instances of the lowered node: the lowering is validated
        // once, so they cost nothing more.
        for id in 3..53 {
            graph.nodes.push(NodeInstance {
                id: NodeId(id),
                descriptor: "process".into(),
                descriptor_version: 1,
                config: BTreeMap::new(),
            });
            graph.edges.push(Edge {
                from: PortRef {
                    node: NodeId(0),
                    port: "out".into(),
                },
                to: PortRef {
                    node: NodeId(id),
                    port: "in".into(),
                },
            });
        }
        assert_eq!(compile(&registry, &graph, 3).unwrap().nodes.len(), 53);

        // A second lowering spends from the same budget.
        lower_onto_leaf(&mut registry, "sink");
        assert_eq!(
            compile(&registry, &graph, 5),
            Err(CompileError::SubgraphEntryLimitExceeded)
        );
        compile(&registry, &graph, 6).unwrap();
    }

    #[test]
    fn hierarchical_lowering_identity_and_depth_are_bounded() {
        let (mut registry, graph) = fixture(false);
        let mut leaf = crate::SubgraphSchema {
            id: crate::SubgraphId([0; 32]),
            version: 1,
            nodes: vec![crate::SubgraphNode {
                id: NodeId(0),
                node_type: NodeTypeRef {
                    type_name: "process".into(),
                    version: 1,
                },
                config: BTreeMap::from([("gain".into(), crate::ConfigValue::Text("1".into()))]),
                child: None,
            }],
            edges: vec![],
            inputs: vec![crate::SubgraphInterfacePort {
                name: "in".into(),
                inner: PortRef {
                    node: NodeId(0),
                    port: "in".into(),
                },
            }],
            outputs: vec![crate::SubgraphInterfacePort {
                name: "out".into(),
                inner: PortRef {
                    node: NodeId(0),
                    port: "out".into(),
                },
            }],
        };
        leaf.id = subgraph_identity(&leaf);
        registry.register_subgraph(leaf.clone()).unwrap();
        let mut repeated = leaf.clone();
        repeated.nodes.push(crate::SubgraphNode {
            id: NodeId(1),
            node_type: NodeTypeRef {
                type_name: "process".into(),
                version: 1,
            },
            config: BTreeMap::from([("gain".into(), crate::ConfigValue::Text("1".into()))]),
            child: None,
        });
        repeated.id = subgraph_identity(&repeated);
        assert_ne!(
            leaf.id, repeated.id,
            "repeated instances are identity-bearing"
        );
        let mut parent = crate::SubgraphSchema {
            id: crate::SubgraphId([0; 32]),
            version: 1,
            nodes: vec![crate::SubgraphNode {
                id: NodeId(0),
                node_type: NodeTypeRef {
                    type_name: "process".into(),
                    version: 1,
                },
                config: BTreeMap::from([("gain".into(), crate::ConfigValue::Text("1".into()))]),
                child: Some(leaf.id),
            }],
            edges: vec![],
            inputs: vec![crate::SubgraphInterfacePort {
                name: "in".into(),
                inner: PortRef {
                    node: NodeId(0),
                    port: "in".into(),
                },
            }],
            outputs: vec![crate::SubgraphInterfacePort {
                name: "out".into(),
                inner: PortRef {
                    node: NodeId(0),
                    port: "out".into(),
                },
            }],
        };
        parent.id = subgraph_identity(&parent);
        registry.register_subgraph(parent.clone()).unwrap();
        registry
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .subgraph = Some(crate::SubgraphLowering {
            subgraph: parent.id,
            input_map: vec![crate::PortMap {
                outer: "in".into(),
                inner: "in".into(),
            }],
            output_map: vec![crate::PortMap {
                outer: "out".into(),
                inner: "out".into(),
            }],
            config_map: vec![crate::SubgraphConfigMap {
                outer: "gain".into(),
                node: NodeId(0),
                inner: "gain".into(),
            }],
        });

        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_subgraph_entries: 5,
                    ..CompileLimits::default()
                })
                .compile(&graph),
            Err(CompileError::SubgraphEntryLimitExceeded)
        );
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .with_limits(CompileLimits {
                    max_subgraph_depth: 1,
                    ..CompileLimits::default()
                })
                .compile(&graph),
            Err(CompileError::SubgraphDepthExceeded)
        ));
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_limits(CompileLimits {
                max_subgraph_depth: 2,
                ..CompileLimits::default()
            })
            .compile(&graph)
            .unwrap();
        assert!(
            plan.nodes
                .iter()
                .any(|step| step.subgraph_path == [parent.id])
        );
    }
}
