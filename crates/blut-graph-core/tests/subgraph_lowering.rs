use std::collections::BTreeMap;

use blut_graph_core::{
    Capability, CompileError, Compiler, ConfigField, ConfigSchema, ConfigType, ConfigValue,
    Determinism, Edge, Effect, ExecutionRealm, FailureContract, FidelityContract, Graph,
    ImplementationId, KernelDescriptor, KernelId, KernelRegistry, Layout, NodeDescriptor, NodeId,
    NodeInstance, NodeTypeRef, Partiality, PolicyContract, PortDescriptor, PortMap, PortRef,
    ProofContract, ResourceEnvelope, StateContract, SubgraphConfigMap, SubgraphInterfacePort,
    SubgraphLowering, SubgraphNode, SubgraphSchema, Target, subgraph_identity,
};

fn config_schema(name: &str) -> ConfigSchema {
    ConfigSchema {
        fields: vec![ConfigField {
            name: name.into(),
            value_type: ConfigType::U64 {
                minimum: 1,
                maximum: 64,
            },
            required: true,
            default: None,
        }],
    }
}

fn descriptor(
    name: &str,
    input_type: &str,
    output_type: &str,
    config: ConfigSchema,
    failures: &[&str],
) -> NodeDescriptor {
    NodeDescriptor {
        type_name: name.into(),
        version: 1,
        inputs: vec![PortDescriptor::opaque("input", input_type, 64)],
        outputs: vec![PortDescriptor::opaque("output", output_type, 64)],
        capabilities: vec![Capability("test.capability".into())],
        targets: vec![Target::Host],
        resources: ResourceEnvelope::bounded(64, 0, 1),
        determinism: Determinism::BitExact,
        config,
        state: StateContract::stateless(),
        subgraph: None,
        proof: ProofContract {
            requires: vec![],
            provides: vec![],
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
        partiality: Partiality::Atomic,
        failure: FailureContract {
            domains: failures.iter().map(|value| (*value).into()).collect(),
        },
        effect: Effect::Pure,
        retry_limit: 0,
    }
}

fn kernel(id: u32, implements: &[&str], input: Layout, output: Layout) -> KernelDescriptor {
    KernelDescriptor {
        id: KernelId(id),
        implements: implements
            .iter()
            .map(|name| NodeTypeRef {
                type_name: (*name).into(),
                version: 1,
            })
            .collect(),
        implementation_id: ImplementationId([id as u8; 32]),
        conversion: None,
        target: Target::Host,
        input_layouts: vec![input],
        output_layouts: vec![output],
        resources: ResourceEnvelope::bounded(64, 0, 1),
        determinism: Determinism::BitExact,
        lowering: format!("test:{id}"),
    }
}

#[test]
fn outer_config_materializes_into_inner_subgraph_and_changes_graph_identity() {
    let mut registry = KernelRegistry::default();
    registry
        .register_descriptor(descriptor(
            "test.stage",
            "test.signal",
            "test.packet",
            config_schema("order"),
            &["test.codec"],
        ))
        .unwrap();
    registry
        .register_kernel(kernel(
            1,
            &["test.stage"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();

    let mut schema = SubgraphSchema {
        id: blut_graph_core::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![SubgraphNode {
            id: NodeId(0),
            node_type: NodeTypeRef {
                type_name: "test.stage".into(),
                version: 1,
            },
            config: BTreeMap::from([("order".into(), ConfigValue::U64(1))]),
            child: None,
        }],
        edges: vec![],
        inputs: vec![SubgraphInterfacePort {
            name: "input".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "input".into(),
            },
        }],
        outputs: vec![SubgraphInterfacePort {
            name: "output".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "output".into(),
            },
        }],
    };
    schema.id = subgraph_identity(&schema);
    registry.register_subgraph(schema.clone()).unwrap();

    let mut outer = descriptor(
        "test.outer",
        "test.signal",
        "test.packet",
        config_schema("max_order"),
        &["test.codec"],
    );
    outer.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![PortMap {
            outer: "input".into(),
            inner: "input".into(),
        }],
        output_map: vec![PortMap {
            outer: "output".into(),
            inner: "output".into(),
        }],
        config_map: vec![SubgraphConfigMap {
            outer: "max_order".into(),
            node: NodeId(0),
            inner: "order".into(),
        }],
    });
    registry.register_descriptor(outer).unwrap();

    let materialize = |value| {
        registry
            .materialize_subgraph(&NodeInstance {
                id: NodeId(9),
                descriptor: "test.outer".into(),
                descriptor_version: 1,
                config: BTreeMap::from([("max_order".into(), ConfigValue::U64(value))]),
            })
            .unwrap()
    };
    let order_7 = materialize(7);
    let order_8 = materialize(8);
    assert_eq!(order_7.graph.nodes[0].config["order"], ConfigValue::U64(7));
    assert_eq!(order_7.inputs[0].name, "input");
    assert_eq!(order_7.outputs[0].name, "output");

    let plan_7 = Compiler::new(&registry, ExecutionRealm::HostStream)
        .compile(&order_7.graph)
        .unwrap();
    let plan_8 = Compiler::new(&registry, ExecutionRealm::HostStream)
        .compile(&order_8.graph)
        .unwrap();
    assert_ne!(plan_7.as_plan().graph_id, plan_8.as_plan().graph_id);
}

/// The reference graph's invocation inputs carry what the outer node's input
/// ports were guaranteed to carry, so an interface port's own requirements
/// are met by the reference graph's contract.
#[test]
fn materialized_subgraph_carries_the_outer_input_ports_contract() {
    let with_requirements = |name: &str| {
        let mut stage = descriptor(
            name,
            "test.signal",
            "test.packet",
            ConfigSchema::default(),
            &[],
        );
        stage.inputs[0].proof.requires = vec!["signed".into()];
        stage.inputs[0].policy.requires = vec!["phi-cleared".into()];
        stage
    };
    let mut registry = KernelRegistry::default();
    registry
        .register_descriptor(with_requirements("test.stage"))
        .unwrap();
    registry
        .register_kernel(kernel(
            1,
            &["test.stage"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();
    let mut schema = SubgraphSchema {
        id: blut_graph_core::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![SubgraphNode {
            id: NodeId(0),
            node_type: NodeTypeRef {
                type_name: "test.stage".into(),
                version: 1,
            },
            config: BTreeMap::new(),
            child: None,
        }],
        edges: vec![],
        inputs: vec![SubgraphInterfacePort {
            name: "input".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "input".into(),
            },
        }],
        outputs: vec![SubgraphInterfacePort {
            name: "output".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "output".into(),
            },
        }],
    };
    schema.id = subgraph_identity(&schema);
    registry.register_subgraph(schema.clone()).unwrap();
    let mut outer = with_requirements("test.outer");
    outer.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![PortMap {
            outer: "input".into(),
            inner: "input".into(),
        }],
        output_map: vec![PortMap {
            outer: "output".into(),
            inner: "output".into(),
        }],
        config_map: vec![],
    });
    registry.register_descriptor(outer).unwrap();

    let materialized = registry
        .materialize_subgraph(&NodeInstance {
            id: NodeId(9),
            descriptor: "test.outer".into(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        })
        .unwrap();
    assert_eq!(materialized.graph.required_proofs, vec!["signed"]);
    assert_eq!(materialized.graph.policy, vec!["phi-cleared"]);
    for fuse in [false, true] {
        Compiler::new(&registry, ExecutionRealm::HostStream)
            .with_fusion(fuse)
            .compile(&materialized.graph)
            .unwrap();
    }

    // Bound at invocation in a graph whose contract does not provide them,
    // the same requirements are refused.
    let mut unproven = materialized.graph.clone();
    unproven.required_proofs.clear();
    assert_eq!(
        Compiler::new(&registry, ExecutionRealm::HostStream).compile(&unproven),
        Err(CompileError::InvocationContractMismatch(
            NodeId(0),
            "input".into()
        ))
    );
}

/// An outer node with inputs `a` (whose port requires "signed") and `b`
/// (whose port requires `outer_b`), lowered onto `left(a)` beside
/// `right(b) -> check`. `right.input` requires `inner_b` at port level and
/// `check` requires `check_requires` at node level.
fn two_input_subgraph(
    outer_b: &[&str],
    inner_b: &[&str],
    check_requires: &[&str],
) -> (KernelRegistry, blut_graph_core::MaterializedSubgraph) {
    two_input_subgraph_with(outer_b, inner_b, check_requires, |_, _| {})
}

/// [`two_input_subgraph`], with `adjust` applied to the outer descriptor and
/// to `right` before they are registered.
fn two_input_subgraph_with(
    outer_b: &[&str],
    inner_b: &[&str],
    check_requires: &[&str],
    adjust: impl FnOnce(&mut NodeDescriptor, &mut NodeDescriptor),
) -> (KernelRegistry, blut_graph_core::MaterializedSubgraph) {
    let strings = |values: &[&str]| values.iter().map(|value| (*value).into()).collect();
    let mut registry = KernelRegistry::default();
    let mut outer = descriptor(
        "test.outer",
        "test.signal",
        "test.packet",
        ConfigSchema::default(),
        &[],
    );
    let mut right = descriptor(
        "test.right",
        "test.signal",
        "test.packet",
        ConfigSchema::default(),
        &[],
    );
    right.inputs[0].proof.requires = strings(inner_b);
    adjust(&mut outer, &mut right);
    let mut check = descriptor(
        "test.check",
        "test.packet",
        "test.packet",
        ConfigSchema::default(),
        &[],
    );
    check.proof.requires = strings(check_requires);
    let left = descriptor(
        "test.left",
        "test.signal",
        "test.packet",
        ConfigSchema::default(),
        &[],
    );
    for (id, inner) in [left, right, check].into_iter().enumerate() {
        let name = inner.type_name.clone();
        registry.register_descriptor(inner).unwrap();
        registry
            .register_kernel(kernel(
                id as u32 + 1,
                &[name.as_str()],
                Layout::Canonical,
                Layout::Canonical,
            ))
            .unwrap();
    }
    let node = |id, name: &str| SubgraphNode {
        id: NodeId(id),
        node_type: NodeTypeRef {
            type_name: name.into(),
            version: 1,
        },
        config: BTreeMap::new(),
        child: None,
    };
    let port = |name: &str, node, port: &str| SubgraphInterfacePort {
        name: name.into(),
        inner: PortRef {
            node: NodeId(node),
            port: port.into(),
        },
    };
    let mut schema = SubgraphSchema {
        id: blut_graph_core::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![
            node(0, "test.left"),
            node(1, "test.right"),
            node(2, "test.check"),
        ],
        edges: vec![Edge {
            from: PortRef {
                node: NodeId(1),
                port: "output".into(),
            },
            to: PortRef {
                node: NodeId(2),
                port: "input".into(),
            },
        }],
        inputs: vec![port("a", 0, "input"), port("b", 1, "input")],
        outputs: vec![port("out", 2, "output")],
    };
    schema.id = subgraph_identity(&schema);
    registry.register_subgraph(schema.clone()).unwrap();

    let mut a = PortDescriptor::opaque("a", "test.signal", 64);
    a.proof.requires = vec!["signed".into()];
    a.policy.requires = vec!["phi-cleared".into()];
    let mut b = PortDescriptor::opaque("b", "test.signal", 64);
    b.proof.requires = strings(outer_b);
    outer.inputs = vec![a, b];
    let map = |outer: &str, inner: &str| PortMap {
        outer: outer.into(),
        inner: inner.into(),
    };
    outer.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![map("a", "a"), map("b", "b")],
        output_map: vec![map("output", "out")],
        config_map: vec![],
    });
    registry.register_descriptor(outer).unwrap();
    let materialized = registry
        .materialize_subgraph(&NodeInstance {
            id: NodeId(9),
            descriptor: "test.outer".into(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        })
        .unwrap();
    (registry, materialized)
}

/// A graph has one contract for all of its invocation inputs, so a reference
/// graph may assume only what every outer input port was guaranteed to carry:
/// `a`'s "signed" says nothing about the value at `b`.
#[test]
fn materialized_subgraph_credits_only_what_every_input_port_carried() {
    let compile = |registry: &KernelRegistry, graph: &Graph| {
        Compiler::new(registry, ExecutionRealm::HostStream).compile(graph)
    };

    // `check` sees only `b`'s value, which nothing signed.
    let (registry, materialized) = two_input_subgraph(&[], &[], &["signed"]);
    assert!(materialized.graph.required_proofs.is_empty());
    assert!(materialized.graph.policy.is_empty());
    assert_eq!(
        compile(&registry, &materialized.graph),
        Err(CompileError::ProofMissing(NodeId(2), "signed".into()))
    );

    // Nor may `b`'s own inner port borrow `a`'s guarantee.
    let (registry, materialized) = two_input_subgraph(&[], &["signed"], &[]);
    assert_eq!(
        compile(&registry, &materialized.graph),
        Err(CompileError::InvocationContractMismatch(
            NodeId(1),
            "input".into()
        ))
    );

    // When every outer input port carried "signed", every inner value does.
    let (registry, materialized) = two_input_subgraph(&["signed"], &["signed"], &["signed"]);
    assert_eq!(materialized.graph.required_proofs, vec!["signed"]);
    assert!(materialized.graph.policy.is_empty());
    compile(&registry, &materialized.graph).unwrap();
}

/// The semantic pass joins policy labels by union, so the outer node's own
/// policy requirement is met when one input carries the label. Here `a`
/// carries it and `b` does not: the outer graph compiles, so the reference
/// graph may not assume the label of `b`'s value, and `right`, which
/// requires it of `b`, is refused.
#[test]
fn materialized_subgraph_does_not_credit_a_node_policy_requirement_to_every_input() {
    let (mut registry, materialized) = two_input_subgraph_with(&[], &[], &[], |outer, right| {
        outer.policy.requires = vec!["L".into()];
        right.inputs[0].policy.requires = vec!["L".into()];
    });
    assert!(materialized.graph.policy.is_empty());
    assert_eq!(
        Compiler::new(&registry, ExecutionRealm::HostStream).compile(&materialized.graph),
        Err(CompileError::InvocationContractMismatch(
            NodeId(1),
            "input".into()
        ))
    );

    // The outer graph: `tagged` feeds `a` and adds "L", `plain` feeds `b`.
    let source = |name: &str| {
        let mut source = descriptor(
            name,
            "test.unused",
            "test.signal",
            ConfigSchema::default(),
            &[],
        );
        source.inputs.clear();
        source
    };
    let mut tagged = source("test.tagged");
    tagged.outputs[0].proof.provides = vec!["signed".into()];
    tagged.outputs[0].policy.adds = vec!["phi-cleared".into()];
    tagged.policy.adds = vec!["L".into()];
    for (id, emitter) in [(10, tagged), (11, source("test.plain"))] {
        let name = emitter.type_name.clone();
        registry.register_descriptor(emitter).unwrap();
        registry
            .register_kernel(kernel(
                id,
                &[name.as_str()],
                Layout::Canonical,
                Layout::Canonical,
            ))
            .unwrap();
    }
    registry
        .register_kernel(kernel(
            12,
            &["test.outer"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();
    let node = |id, name: &str| NodeInstance {
        id: NodeId(id),
        descriptor: name.into(),
        descriptor_version: 1,
        config: BTreeMap::new(),
    };
    let edge = |from, to: &str| Edge {
        from: PortRef {
            node: NodeId(from),
            port: "output".into(),
        },
        to: PortRef {
            node: NodeId(2),
            port: to.into(),
        },
    };
    let outer_graph = Graph {
        version: 3,
        nodes: vec![
            node(0, "test.tagged"),
            node(1, "test.plain"),
            node(2, "test.outer"),
        ],
        edges: vec![edge(0, "a"), edge(1, "b")],
        feedback: vec![],
        invocation_inputs: vec![],
        required_capabilities: vec![Capability("test.capability".into())],
        required_proofs: vec![],
        policy: vec![],
        minimum_fidelity: 0,
        session: None,
    };
    Compiler::new(&registry, ExecutionRealm::HostStream)
        .compile(&outer_graph)
        .unwrap();
}

/// A node without inputs starts from the outer graph's contract alone, which
/// met its own policy requirement, so its reference graph keeps it.
#[test]
fn materialized_subgraph_of_a_node_without_inputs_keeps_its_policy_requirement() {
    let mut registry = KernelRegistry::default();
    let mut emit = descriptor(
        "test.emit",
        "test.unused",
        "test.signal",
        ConfigSchema::default(),
        &[],
    );
    emit.inputs.clear();
    emit.policy.requires = vec!["L".into()];
    registry.register_descriptor(emit.clone()).unwrap();
    registry
        .register_kernel(kernel(
            1,
            &["test.emit"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();
    let mut schema = SubgraphSchema {
        id: blut_graph_core::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![SubgraphNode {
            id: NodeId(0),
            node_type: NodeTypeRef {
                type_name: "test.emit".into(),
                version: 1,
            },
            config: BTreeMap::new(),
            child: None,
        }],
        edges: vec![],
        inputs: vec![],
        outputs: vec![SubgraphInterfacePort {
            name: "output".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "output".into(),
            },
        }],
    };
    schema.id = subgraph_identity(&schema);
    registry.register_subgraph(schema.clone()).unwrap();
    let mut outer = emit;
    outer.type_name = "test.outer".into();
    outer.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![],
        output_map: vec![PortMap {
            outer: "output".into(),
            inner: "output".into(),
        }],
        config_map: vec![],
    });
    registry.register_descriptor(outer).unwrap();
    let materialized = registry
        .materialize_subgraph(&NodeInstance {
            id: NodeId(9),
            descriptor: "test.outer".into(),
            descriptor_version: 1,
            config: BTreeMap::new(),
        })
        .unwrap();
    assert_eq!(materialized.graph.policy, vec!["L"]);
    Compiler::new(&registry, ExecutionRealm::HostStream)
        .compile(&materialized.graph)
        .unwrap();
}

#[test]
fn fused_fallible_chain_preserves_declared_failure_domain_union() {
    let mut registry = KernelRegistry::default();
    registry
        .register_descriptor(descriptor(
            "test.first",
            "test.signal",
            "test.middle",
            ConfigSchema::default(),
            &["test.decode", "test.io"],
        ))
        .unwrap();
    registry
        .register_descriptor(descriptor(
            "test.second",
            "test.middle",
            "test.packet",
            ConfigSchema::default(),
            &["test.codec", "test.io"],
        ))
        .unwrap();
    registry
        .register_kernel(kernel(
            1,
            &["test.first"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();
    registry
        .register_kernel(kernel(
            2,
            &["test.second"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();
    registry
        .register_kernel(kernel(
            3,
            &["test.first", "test.second"],
            Layout::Canonical,
            Layout::Canonical,
        ))
        .unwrap();

    let graph = Graph {
        version: 3,
        nodes: vec![
            NodeInstance {
                id: NodeId(0),
                descriptor: "test.first".into(),
                descriptor_version: 1,
                config: BTreeMap::new(),
            },
            NodeInstance {
                id: NodeId(1),
                descriptor: "test.second".into(),
                descriptor_version: 1,
                config: BTreeMap::new(),
            },
        ],
        edges: vec![Edge {
            from: PortRef {
                node: NodeId(0),
                port: "output".into(),
            },
            to: PortRef {
                node: NodeId(1),
                port: "input".into(),
            },
        }],
        feedback: vec![],
        invocation_inputs: vec![PortRef {
            node: NodeId(0),
            port: "input".into(),
        }],
        required_capabilities: vec![Capability("test.capability".into())],
        required_proofs: vec![],
        policy: vec![],
        minimum_fidelity: 0,
        session: None,
    };

    let reference = Compiler::new(&registry, ExecutionRealm::HostStream)
        .with_fusion(false)
        .compile(&graph)
        .unwrap();
    let fused = Compiler::new(&registry, ExecutionRealm::HostStream)
        .compile(&graph)
        .unwrap();
    assert_eq!(reference.as_plan().nodes.len(), 2);
    assert_eq!(fused.as_plan().nodes.len(), 1);
    assert_eq!(
        fused.as_plan().nodes[0].failure.domains,
        vec!["test.codec", "test.decode", "test.io"]
    );
}

#[test]
fn config_binding_rejects_unknown_or_incompatible_fields() {
    let mut registry = KernelRegistry::default();
    registry
        .register_descriptor(descriptor(
            "test.stage",
            "test.signal",
            "test.packet",
            config_schema("order"),
            &[],
        ))
        .unwrap();
    let mut schema = SubgraphSchema {
        id: blut_graph_core::SubgraphId([0; 32]),
        version: 1,
        nodes: vec![SubgraphNode {
            id: NodeId(0),
            node_type: NodeTypeRef {
                type_name: "test.stage".into(),
                version: 1,
            },
            config: BTreeMap::from([("order".into(), ConfigValue::U64(1))]),
            child: None,
        }],
        edges: vec![],
        inputs: vec![SubgraphInterfacePort {
            name: "input".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "input".into(),
            },
        }],
        outputs: vec![SubgraphInterfacePort {
            name: "output".into(),
            inner: PortRef {
                node: NodeId(0),
                port: "output".into(),
            },
        }],
    };
    schema.id = subgraph_identity(&schema);
    registry.register_subgraph(schema.clone()).unwrap();

    let mut outer = descriptor(
        "test.outer",
        "test.signal",
        "test.packet",
        config_schema("max_order"),
        &[],
    );
    outer.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![PortMap {
            outer: "input".into(),
            inner: "input".into(),
        }],
        output_map: vec![PortMap {
            outer: "output".into(),
            inner: "output".into(),
        }],
        config_map: vec![SubgraphConfigMap {
            outer: "missing".into(),
            node: NodeId(0),
            inner: "order".into(),
        }],
    });
    assert!(matches!(
        registry.register_descriptor(outer),
        Err(CompileError::InvalidDescriptor(name, 1)) if name == "test.outer"
    ));

    let mut unmapped = descriptor(
        "test.unmapped",
        "test.signal",
        "test.packet",
        ConfigSchema {
            fields: vec![
                ConfigField {
                    name: "max_order".into(),
                    value_type: ConfigType::U64 {
                        minimum: 1,
                        maximum: 64,
                    },
                    required: true,
                    default: None,
                },
                ConfigField {
                    name: "window_size".into(),
                    value_type: ConfigType::U64 {
                        minimum: 1,
                        maximum: 64,
                    },
                    required: true,
                    default: None,
                },
            ],
        },
        &[],
    );
    unmapped.subgraph = Some(SubgraphLowering {
        subgraph: schema.id,
        input_map: vec![PortMap {
            outer: "input".into(),
            inner: "input".into(),
        }],
        output_map: vec![PortMap {
            outer: "output".into(),
            inner: "output".into(),
        }],
        config_map: vec![SubgraphConfigMap {
            outer: "max_order".into(),
            node: NodeId(0),
            inner: "order".into(),
        }],
    });
    assert!(matches!(
        registry.register_descriptor(unmapped),
        Err(CompileError::InvalidDescriptor(name, 1)) if name == "test.unmapped"
    ));
}
