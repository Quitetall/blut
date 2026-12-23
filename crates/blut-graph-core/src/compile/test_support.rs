// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fixtures shared by the compile tests.

use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::compile::KernelRegistry;
use crate::model::{
    Capability, CompiledNode, Determinism, Edge, Effect, FidelityContract, Graph, ImplementationId,
    KernelDescriptor, KernelId, Layout, NodeDescriptor, NodeId, NodeInstance, NodeTypeRef,
    PolicyContract, PortDescriptor, PortRef, ProofContract, ResourceEnvelope, StateContract,
    Target,
};

pub(super) struct SemanticKernels;

impl crate::KernelExecutor for SemanticKernels {
    type Value = u32;

    fn execute(
        &mut self,
        node: &CompiledNode,
        inputs: &[Option<&Self::Value>],
    ) -> Result<Vec<Self::Value>, crate::ExecutionError> {
        let input = inputs
            .first()
            .and_then(|value| *value)
            .copied()
            .unwrap_or_default();
        let value = match node.implementation_id.0[0] {
            1 => input + 10,
            4 => input * 2,
            7 => input.saturating_sub(3),
            100 => (input + 10) * 2,
            other => panic!("unexpected test implementation {other}"),
        };
        Ok(vec![value; node.output_bindings.len()])
    }
}

pub(super) struct NoTransactions;

impl crate::TransactionalSink for NoTransactions {
    fn prepare(&mut self, _idempotency_key: &str) -> Result<(), crate::ExecutionError> {
        Ok(())
    }

    fn commit(&mut self, _idempotency_key: &str) -> Result<String, crate::ExecutionError> {
        unreachable!("fixture nodes are pure")
    }

    fn abort(&mut self, _idempotency_key: &str) {}
}

pub(super) fn descriptor(name: &str, input: bool) -> NodeDescriptor {
    NodeDescriptor {
        type_name: name.to_string(),
        version: 1,
        inputs: if input {
            vec![PortDescriptor {
                name: "in".to_string(),
                semantic_type: "sample.block".to_string(),
                optional: false,
                layouts: vec![Layout::Canonical],
                max_bytes: 64,
                ..PortDescriptor::opaque("in", "sample.block", 64)
            }]
        } else {
            vec![]
        },
        outputs: vec![PortDescriptor {
            name: "out".to_string(),
            semantic_type: "sample.block".to_string(),
            optional: false,
            layouts: vec![Layout::Canonical],
            max_bytes: 64,
            ..PortDescriptor::opaque("out", "sample.block", 64)
        }],
        capabilities: vec![Capability("sample".to_string())],
        targets: vec![Target::Host, Target::McuAot, Target::BlutDurable],
        resources: ResourceEnvelope::bounded(64, 0, 1),
        determinism: Determinism::BitExact,
        config: crate::ConfigSchema {
            fields: vec![crate::ConfigField {
                name: "gain".into(),
                value_type: crate::ConfigType::Text { max_bytes: 16 },
                required: false,
                default: None,
            }],
        },
        state: StateContract::stateless(),
        subgraph: None,
        proof: ProofContract {
            requires: vec![],
            provides: vec![format!("{name}.verified")],
            invalidates: vec![],
        },
        policy: PolicyContract {
            requires: vec![],
            adds: vec![],
        },
        fidelity: FidelityContract {
            minimum_input: 0,
            maximum_loss: 0,
        },
        partiality: crate::Partiality::Atomic,
        failure: crate::FailureContract { domains: vec![] },
        effect: Effect::Pure,
        retry_limit: 0,
    }
}

pub(super) fn fixture(reverse: bool) -> (KernelRegistry, Graph) {
    let mut registry = KernelRegistry::default();
    for (index, name) in ["source", "process", "sink"].into_iter().enumerate() {
        registry
            .register_descriptor(descriptor(name, index != 0))
            .unwrap();
        for (target_index, target) in [Target::Host, Target::McuAot, Target::BlutDurable]
            .into_iter()
            .enumerate()
        {
            registry
                .register_kernel(KernelDescriptor {
                    id: KernelId((index * 3 + target_index) as u32),
                    implements: vec![NodeTypeRef {
                        type_name: name.to_string(),
                        version: 1,
                    }],
                    implementation_id: ImplementationId([(index * 3 + target_index + 1) as u8; 32]),
                    conversion: None,
                    target,
                    input_layouts: vec![Layout::Canonical],
                    output_layouts: vec![Layout::Canonical],
                    resources: ResourceEnvelope::bounded(64, 0, 1),
                    determinism: Determinism::BitExact,
                    lowering: "test".to_string(),
                })
                .unwrap();
        }
    }
    for (target_index, target) in [Target::Host, Target::McuAot, Target::BlutDurable]
        .into_iter()
        .enumerate()
    {
        registry
            .register_kernel(KernelDescriptor {
                id: KernelId(100 + target_index as u32),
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
                implementation_id: ImplementationId([100 + target_index as u8; 32]),
                conversion: None,
                target,
                input_layouts: vec![Layout::Canonical],
                output_layouts: vec![Layout::Canonical],
                resources: ResourceEnvelope::bounded(64, 0, 1),
                determinism: Determinism::BitExact,
                lowering: "test.fused.source-process".to_string(),
            })
            .unwrap();
    }
    let mut nodes = vec![
        NodeInstance {
            id: NodeId(0),
            descriptor: "source".to_string(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        },
        NodeInstance {
            id: NodeId(1),
            descriptor: "process".to_string(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        },
        NodeInstance {
            id: NodeId(2),
            descriptor: "sink".to_string(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        },
    ];
    if reverse {
        nodes.reverse();
    }
    let graph = Graph {
        version: 3,
        nodes,
        edges: vec![
            Edge {
                from: PortRef {
                    node: NodeId(0),
                    port: "out".to_string(),
                },
                to: PortRef {
                    node: NodeId(1),
                    port: "in".to_string(),
                },
            },
            Edge {
                from: PortRef {
                    node: NodeId(1),
                    port: "out".to_string(),
                },
                to: PortRef {
                    node: NodeId(2),
                    port: "in".to_string(),
                },
            },
        ],
        feedback: vec![],
        invocation_inputs: vec![],
        required_capabilities: vec![Capability("sample".to_string())],
        required_proofs: vec![],
        policy: vec![],
        minimum_fidelity: u16::MAX,
        session: None,
    };
    (registry, graph)
}

/// Lower the fixture descriptor `type_name` (one input `in`, one output `out`)
/// onto a new subgraph holding one node of the same type. Walking that
/// subgraph costs three entries: one node, one input and one output.
pub(super) fn lower_onto_leaf(registry: &mut KernelRegistry, type_name: &str) {
    let interface = |name: &str| crate::SubgraphInterfacePort {
        name: name.into(),
        inner: PortRef {
            node: NodeId(0),
            port: name.into(),
        },
    };
    let mut leaf = crate::SubgraphSchema {
        id: crate::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![crate::SubgraphNode {
            id: NodeId(0),
            node_type: NodeTypeRef {
                type_name: type_name.into(),
                version: 1,
            },
            config: BTreeMap::from([("gain".into(), crate::ConfigValue::Text("1".into()))]),
            child: None,
        }],
        edges: vec![],
        inputs: vec![interface("in")],
        outputs: vec![interface("out")],
    };
    leaf.id = crate::compile::subgraph_identity(&leaf);
    registry.register_subgraph(leaf.clone()).unwrap();
    let map = |name: &str| crate::PortMap {
        outer: name.into(),
        inner: name.into(),
    };
    registry
        .descriptors
        .get_mut(&(type_name.to_string(), 1))
        .unwrap()
        .subgraph = Some(crate::SubgraphLowering {
        subgraph: leaf.id,
        input_map: vec![map("in")],
        output_map: vec![map("out")],
        config_map: vec![crate::SubgraphConfigMap {
            outer: "gain".into(),
            node: NodeId(0),
            inner: "gain".into(),
        }],
    });
}
