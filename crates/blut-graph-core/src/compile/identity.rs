// SPDX-License-Identifier: AGPL-3.0-or-later
//! Domain-separated content identities: the subgraph, semantic graph and
//! compiled plan hashes.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::{
    CompiledPlan, CompiledPortContract, Graph, NodeDescriptor, NodeId, OutputBinding,
    PortDescriptor, StateContract,
};

/// Domain-separated semantic identity for a normalized hierarchical schema.
pub fn subgraph_identity(schema: &crate::SubgraphSchema) -> crate::SubgraphId {
    let mut hasher = blake3::Hasher::new_derive_key("blut.subgraph.v1");
    put_u32(&mut hasher, schema.version);
    let mut nodes = schema.nodes.clone();
    nodes.sort_by_key(|node| node.id);
    put_u32(&mut hasher, nodes.len() as u32);
    for node in &nodes {
        put_u32(&mut hasher, node.id.0);
        put_str(&mut hasher, &node.node_type.type_name);
        put_u32(&mut hasher, node.node_type.version);
        put_u32(&mut hasher, node.config.len() as u32);
        for (key, value) in &node.config {
            put_str(&mut hasher, key);
            hash_config_value(&mut hasher, value);
        }
        match node.child {
            Some(child) => {
                hasher.update(&[1]);
                hasher.update(&child.0);
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
    let mut edges = schema.edges.clone();
    edges.sort_by_key(|edge| (edge.from.clone(), edge.to.clone()));
    put_u32(&mut hasher, edges.len() as u32);
    for edge in &edges {
        put_port_ref(&mut hasher, &edge.from);
        put_port_ref(&mut hasher, &edge.to);
    }
    for ports in [&schema.inputs, &schema.outputs] {
        let mut ports = ports.clone();
        ports.sort_unstable();
        put_u32(&mut hasher, ports.len() as u32);
        for port in &ports {
            put_str(&mut hasher, &port.name);
            put_port_ref(&mut hasher, &port.inner);
        }
    }
    crate::SubgraphId(*hasher.finalize().as_bytes())
}

pub(super) fn hash_graph(
    graph: &Graph,
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("blut.graph.v3");
    put_u32(&mut hasher, graph.version);
    let mut nodes = graph.nodes.clone();
    nodes.sort_by_key(|node| node.id);
    put_u32(&mut hasher, nodes.len() as u32);
    for node in nodes {
        put_u32(&mut hasher, node.id.0);
        put_str(&mut hasher, &node.descriptor);
        put_u32(&mut hasher, node.descriptor_version);
        hash_descriptor(&mut hasher, descriptors[&node.id]);
        put_u32(&mut hasher, node.config.len() as u32);
        for (key, value) in node.config {
            put_str(&mut hasher, &key);
            hash_config_value(&mut hasher, &value);
        }
    }
    let mut edges = graph.edges.clone();
    edges.sort_by_key(|edge| (edge.from.clone(), edge.to.clone()));
    put_u32(&mut hasher, edges.len() as u32);
    for edge in edges {
        put_u32(&mut hasher, edge.from.node.0);
        put_str(&mut hasher, &edge.from.port);
        put_u32(&mut hasher, edge.to.node.0);
        put_str(&mut hasher, &edge.to.port);
    }
    let mut feedback = graph.feedback.clone();
    feedback.sort_by_key(|edge| (edge.from.clone(), edge.to.clone()));
    put_u32(&mut hasher, feedback.len() as u32);
    for edge in feedback {
        put_port_ref(&mut hasher, &edge.from);
        put_port_ref(&mut hasher, &edge.to);
        put_u32(&mut hasher, edge.delay.invocations);
        hash_delay_initial(&mut hasher, &edge.delay.initial);
    }
    let mut invocation_ports = graph.invocation_inputs.clone();
    invocation_ports.sort_unstable();
    invocation_ports.dedup();
    put_u32(&mut hasher, invocation_ports.len() as u32);
    for port in invocation_ports {
        put_u32(&mut hasher, port.node.0);
        put_str(&mut hasher, &port.port);
    }
    let mut capabilities: Vec<_> = graph
        .required_capabilities
        .iter()
        .map(|capability| capability.0.as_str())
        .collect();
    capabilities.sort_unstable();
    capabilities.dedup();
    put_str_set(&mut hasher, &capabilities);
    let mut proofs: Vec<_> = graph.required_proofs.iter().map(String::as_str).collect();
    proofs.sort_unstable();
    proofs.dedup();
    put_str_set(&mut hasher, &proofs);
    let mut policy: Vec<_> = graph.policy.iter().map(String::as_str).collect();
    policy.sort_unstable();
    policy.dedup();
    put_str_set(&mut hasher, &policy);
    put_u32(&mut hasher, u32::from(graph.minimum_fidelity));
    hash_session(&mut hasher, graph.session.as_ref());
    *hasher.finalize().as_bytes()
}

fn hash_descriptor(hasher: &mut blake3::Hasher, descriptor: &NodeDescriptor) {
    fn hash_ports(hasher: &mut blake3::Hasher, ports: &[PortDescriptor]) {
        let mut ports = ports.to_vec();
        ports.sort_by(|a, b| a.name.cmp(&b.name));
        put_u32(hasher, ports.len() as u32);
        for port in ports {
            put_str(hasher, &port.name);
            put_str(hasher, &port.semantic_type);
            put_u32(hasher, u32::from(port.optional));
            let mut layouts = port.layouts;
            layouts.sort_unstable();
            layouts.dedup();
            put_u32(hasher, layouts.len() as u32);
            for layout in layouts {
                put_u32(hasher, layout.token());
            }
            hasher.update(&port.max_bytes.to_le_bytes());
            hash_domain_type(hasher, &port.domain);
            hash_proof(hasher, &port.proof);
            hash_policy(hasher, &port.policy);
            hash_fidelity(hasher, &port.fidelity);
            hash_extent(hasher, &port.extent);
            hash_lease(hasher, &port.lease);
        }
    }
    hash_ports(hasher, &descriptor.inputs);
    hash_ports(hasher, &descriptor.outputs);
    let mut capabilities: Vec<_> = descriptor
        .capabilities
        .iter()
        .map(|capability| capability.0.as_str())
        .collect();
    capabilities.sort_unstable();
    capabilities.dedup();
    put_str_set(hasher, &capabilities);
    let mut targets = descriptor.targets.clone();
    targets.sort_unstable();
    targets.dedup();
    put_u32(hasher, targets.len() as u32);
    for target in targets {
        put_u32(hasher, target.token());
    }
    hasher.update(&descriptor.resources.peak_bytes.to_le_bytes());
    hasher.update(&descriptor.resources.scratch_bytes.to_le_bytes());
    put_u32(hasher, u32::from(descriptor.resources.threads));
    match &descriptor.resources.device {
        Some(device) => {
            hasher.update(&[1]);
            put_str(hasher, device);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    put_u32(hasher, descriptor.determinism as u32);
    hash_config_schema(hasher, &descriptor.config);
    hash_state(hasher, &descriptor.state);
    match &descriptor.subgraph {
        Some(lowering) => {
            hasher.update(&[1]);
            hasher.update(&lowering.subgraph.0);
            hash_port_maps(hasher, &lowering.input_map);
            hash_port_maps(hasher, &lowering.output_map);
            put_u32(hasher, lowering.config_map.len() as u32);
            for map in &lowering.config_map {
                put_str(hasher, &map.outer);
                put_u32(hasher, map.node.0);
                put_str(hasher, &map.inner);
            }
        }
        None => {
            hasher.update(&[0]);
        }
    }
    let mut proof_requires: Vec<_> = descriptor
        .proof
        .requires
        .iter()
        .map(String::as_str)
        .collect();
    proof_requires.sort_unstable();
    proof_requires.dedup();
    put_str_set(hasher, &proof_requires);
    let mut proof_provides: Vec<_> = descriptor
        .proof
        .provides
        .iter()
        .map(String::as_str)
        .collect();
    proof_provides.sort_unstable();
    proof_provides.dedup();
    put_str_set(hasher, &proof_provides);
    let mut proof_invalidates: Vec<_> = descriptor
        .proof
        .invalidates
        .iter()
        .map(String::as_str)
        .collect();
    proof_invalidates.sort_unstable();
    proof_invalidates.dedup();
    put_str_set(hasher, &proof_invalidates);
    let mut policy_requires: Vec<_> = descriptor
        .policy
        .requires
        .iter()
        .map(String::as_str)
        .collect();
    policy_requires.sort_unstable();
    policy_requires.dedup();
    put_str_set(hasher, &policy_requires);
    let mut policy_adds: Vec<_> = descriptor.policy.adds.iter().map(String::as_str).collect();
    policy_adds.sort_unstable();
    policy_adds.dedup();
    put_str_set(hasher, &policy_adds);
    put_u32(hasher, u32::from(descriptor.fidelity.minimum_input));
    put_u32(hasher, u32::from(descriptor.fidelity.maximum_loss));
    put_u32(hasher, descriptor.partiality as u32);
    let mut failure_domains: Vec<_> = descriptor
        .failure
        .domains
        .iter()
        .map(String::as_str)
        .collect();
    failure_domains.sort_unstable();
    failure_domains.dedup();
    put_str_set(hasher, &failure_domains);
    put_u32(hasher, descriptor.effect as u32);
    put_u32(hasher, u32::from(descriptor.retry_limit));
}

fn put_str_set(hasher: &mut blake3::Hasher, values: &[&str]) {
    put_u32(hasher, values.len() as u32);
    for value in values {
        put_str(hasher, value);
    }
}

fn hash_config_value(hasher: &mut blake3::Hasher, value: &crate::ConfigValue) {
    match value {
        crate::ConfigValue::Bool(value) => {
            hasher.update(&[0, u8::from(*value)]);
        }
        crate::ConfigValue::I64(value) => {
            hasher.update(&[1]);
            hasher.update(&value.to_le_bytes());
        }
        crate::ConfigValue::U64(value) => {
            hasher.update(&[2]);
            hasher.update(&value.to_le_bytes());
        }
        crate::ConfigValue::Text(value) => {
            hasher.update(&[3]);
            put_str(hasher, value);
        }
        crate::ConfigValue::Bytes(value) => {
            hasher.update(&[4]);
            put_u32(hasher, value.len() as u32);
            hasher.update(value);
        }
    }
}

fn hash_config_schema(hasher: &mut blake3::Hasher, schema: &crate::ConfigSchema) {
    put_u32(hasher, schema.fields.len() as u32);
    for field in &schema.fields {
        put_str(hasher, &field.name);
        match &field.value_type {
            crate::ConfigType::Bool => {
                hasher.update(&[0]);
            }
            crate::ConfigType::I64 { minimum, maximum } => {
                hasher.update(&[1]);
                hasher.update(&minimum.to_le_bytes());
                hasher.update(&maximum.to_le_bytes());
            }
            crate::ConfigType::U64 { minimum, maximum } => {
                hasher.update(&[2]);
                hasher.update(&minimum.to_le_bytes());
                hasher.update(&maximum.to_le_bytes());
            }
            crate::ConfigType::Text { max_bytes } => {
                hasher.update(&[3]);
                put_u32(hasher, *max_bytes);
            }
            crate::ConfigType::Choice { values } => {
                hasher.update(&[4]);
                put_u32(hasher, values.len() as u32);
                for value in values {
                    put_str(hasher, value);
                }
            }
            crate::ConfigType::Bytes { max_bytes } => {
                hasher.update(&[5]);
                put_u32(hasher, *max_bytes);
            }
        };
        hasher.update(&[u8::from(field.required)]);
        match &field.default {
            Some(value) => {
                hasher.update(&[1]);
                hash_config_value(hasher, value);
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
}

fn hash_domain_type(hasher: &mut blake3::Hasher, domain: &crate::DomainType) {
    // Tokens are opaque, so the plan hash folds their BYTES. The pre-migration shape
    // hashed a numeric discriminant per enum variant plus the string only for the
    // `Unknown` escape; hashing the string uniformly is what makes the compiler
    // independent of any domain's variant list. Absolute plan ids therefore move
    // once, at this commit -- nothing pins one (every assertion in this crate is
    // relational: `assert_eq!(a.plan_id, b.plan_id)`), and the alpha has no
    // persisted plan cache to invalidate.
    put_str(hasher, domain.root.as_str());
    put_str(hasher, domain.view.as_str());
}

fn hash_proof(hasher: &mut blake3::Hasher, proof: &crate::ProofContract) {
    let requires = proof
        .requires
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let provides = proof
        .provides
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let invalidates = proof
        .invalidates
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    put_str_set(hasher, &requires);
    put_str_set(hasher, &provides);
    put_str_set(hasher, &invalidates);
}

fn hash_policy(hasher: &mut blake3::Hasher, policy: &crate::PolicyContract) {
    let requires = policy
        .requires
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let adds = policy.adds.iter().map(String::as_str).collect::<Vec<_>>();
    put_str_set(hasher, &requires);
    put_str_set(hasher, &adds);
}

fn hash_fidelity(hasher: &mut blake3::Hasher, fidelity: &crate::FidelityContract) {
    put_u32(hasher, u32::from(fidelity.minimum_input));
    put_u32(hasher, u32::from(fidelity.maximum_loss));
}

fn hash_extent(hasher: &mut blake3::Hasher, extent: &crate::ExtentContract) {
    hasher.update(&[extent.rank]);
    put_u32(hasher, extent.maximum_shape.len() as u32);
    for size in &extent.maximum_shape {
        hasher.update(&size.to_le_bytes());
    }
    hasher.update(&extent.max_elements.to_le_bytes());
    hasher.update(&[u8::from(extent.ragged), u8::from(extent.sparse)]);
}

fn hash_lease(hasher: &mut blake3::Hasher, lease: &crate::LeaseContract) {
    put_u32(hasher, lease.access as u32);
    put_u32(hasher, lease.lifetime as u32);
    hasher.update(&[
        u8::from(lease.zero_copy_permitted),
        u8::from(lease.contiguous_required),
    ]);
}

fn hash_state(hasher: &mut blake3::Hasher, state: &StateContract) {
    put_u32(hasher, state.scope as u32);
    hasher.update(&state.max_bytes.to_le_bytes());
    put_u32(hasher, state.checkpoint.mode as u32);
    hasher.update(&state.checkpoint.max_snapshot_bytes.to_le_bytes());
    put_u32(hasher, state.checkpoint.max_interval_invocations);
}

fn hash_port_maps(hasher: &mut blake3::Hasher, maps: &[crate::PortMap]) {
    put_u32(hasher, maps.len() as u32);
    for map in maps {
        put_str(hasher, &map.outer);
        put_str(hasher, &map.inner);
    }
}

fn hash_delay_initial(hasher: &mut blake3::Hasher, initial: &crate::DelayInitial) {
    match initial {
        crate::DelayInitial::Absent => {
            hasher.update(&[0]);
        }
        crate::DelayInitial::Zeroed => {
            hasher.update(&[1]);
        }
        crate::DelayInitial::ContentId(id) => {
            hasher.update(&[2]);
            hasher.update(id);
        }
    };
}

fn hash_session(hasher: &mut blake3::Hasher, session: Option<&crate::SessionContract>) {
    match session {
        Some(session) => {
            hasher.update(&[1]);
            put_str(hasher, &session.namespace);
            put_u32(hasher, session.max_concurrent_sessions);
            hasher.update(&session.max_idle_millis.to_le_bytes());
            hasher.update(&[u8::from(session.reset_on_plan_change)]);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

fn hash_compiled_ports(hasher: &mut blake3::Hasher, ports: &[CompiledPortContract]) {
    put_u32(hasher, ports.len() as u32);
    for port in ports {
        put_str(hasher, &port.name);
        put_str(hasher, &port.semantic_type);
        hasher.update(&[u8::from(port.optional)]);
        put_u32(hasher, port.layout.token());
        hasher.update(&port.max_bytes.to_le_bytes());
        hash_domain_type(hasher, &port.domain);
        hash_proof(hasher, &port.proof);
        hash_policy(hasher, &port.policy);
        hash_fidelity(hasher, &port.fidelity);
        hash_extent(hasher, &port.extent);
        hash_lease(hasher, &port.lease);
    }
}

fn put_port_ref(hasher: &mut blake3::Hasher, port: &crate::PortRef) {
    put_u32(hasher, port.node.0);
    put_str(hasher, &port.port);
}

pub(crate) fn hash_plan(plan: &CompiledPlan) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("blut.compiled-plan.v3");
    put_u32(&mut hasher, plan.schema_version);
    hasher.update(&plan.graph_id.0);
    put_u32(&mut hasher, plan.realm.token());
    put_u32(&mut hasher, plan.order.len() as u32);
    for node in &plan.order {
        put_u32(&mut hasher, node.0);
    }
    put_u32(&mut hasher, plan.nodes.len() as u32);
    for node in &plan.nodes {
        put_u32(&mut hasher, node.id.0);
        put_u32(&mut hasher, node.semantic_nodes.len() as u32);
        for semantic in &node.semantic_nodes {
            put_u32(&mut hasher, semantic.0);
        }
        put_u32(&mut hasher, node.semantic_types.len() as u32);
        for semantic_type in &node.semantic_types {
            put_str(&mut hasher, &semantic_type.type_name);
            put_u32(&mut hasher, semantic_type.version);
        }
        put_u32(&mut hasher, node.semantic_configs.len() as u32);
        for config in &node.semantic_configs {
            put_u32(&mut hasher, config.len() as u32);
            for (key, value) in config {
                put_str(&mut hasher, key);
                hash_config_value(&mut hasher, value);
            }
        }
        put_u32(&mut hasher, node.kernel.0);
        hasher.update(&node.implementation_id.0);
        hasher.update(&node.resources.peak_bytes.to_le_bytes());
        hasher.update(&node.resources.scratch_bytes.to_le_bytes());
        put_u32(&mut hasher, u32::from(node.resources.threads));
        match &node.resources.device {
            Some(device) => {
                hasher.update(&[1]);
                put_str(&mut hasher, device);
            }
            None => {
                hasher.update(&[0]);
            }
        }
        put_u32(&mut hasher, node.determinism as u32);
        put_str(&mut hasher, &node.lowering);
        match &node.conversion {
            Some(conversion) => {
                hasher.update(&[1]);
                put_str(&mut hasher, &conversion.semantic_type);
                put_u32(&mut hasher, conversion.from.token());
                put_u32(&mut hasher, conversion.to.token());
                hasher.update(&conversion.max_input_bytes.to_le_bytes());
                hasher.update(&conversion.max_output_bytes.to_le_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        put_u32(&mut hasher, node.input_ports.len() as u32);
        for port in &node.input_ports {
            put_str(&mut hasher, port);
        }
        put_u32(&mut hasher, node.output_ports.len() as u32);
        for port in &node.output_ports {
            put_str(&mut hasher, port);
        }
        hash_compiled_ports(&mut hasher, &node.input_contracts);
        hash_compiled_ports(&mut hasher, &node.output_contracts);
        put_u32(&mut hasher, node.input_bindings.len() as u32);
        for binding in &node.input_bindings {
            match binding {
                crate::model::InputBinding::Buffer(buffer) => {
                    hasher.update(&[1]);
                    put_u32(&mut hasher, buffer.0);
                }
                crate::model::InputBinding::Invocation(invocation) => {
                    hasher.update(&[2]);
                    put_u32(&mut hasher, *invocation);
                }
                crate::model::InputBinding::Feedback(feedback) => {
                    hasher.update(&[3]);
                    put_u32(&mut hasher, feedback.0);
                }
                crate::model::InputBinding::Absent => {
                    hasher.update(&[0]);
                }
            }
        }
        put_u32(&mut hasher, node.output_bindings.len() as u32);
        for binding in &node.output_bindings {
            match binding {
                OutputBinding::Buffer(buffer) => {
                    hasher.update(&[1]);
                    put_u32(&mut hasher, buffer.0);
                }
                OutputBinding::Terminal => {
                    hasher.update(&[0]);
                }
            }
        }
        put_u32(&mut hasher, node.partiality as u32);
        let mut failure_domains = node.failure.domains.clone();
        failure_domains.sort_unstable();
        failure_domains.dedup();
        put_u32(&mut hasher, failure_domains.len() as u32);
        for domain in failure_domains {
            put_str(&mut hasher, &domain);
        }
        put_u32(&mut hasher, node.effect as u32);
        put_u32(&mut hasher, u32::from(node.retry_limit));
        hash_state(&mut hasher, &node.state);
        put_u32(&mut hasher, node.subgraph_path.len() as u32);
        for subgraph in &node.subgraph_path {
            hasher.update(&subgraph.0);
        }
    }
    put_u32(&mut hasher, plan.invocation_ports.len() as u32);
    for port in &plan.invocation_ports {
        put_u32(&mut hasher, port.node.0);
        put_str(&mut hasher, &port.port);
    }
    put_u32(&mut hasher, plan.buffers.len() as u32);
    for buffer in &plan.buffers {
        put_u32(&mut hasher, buffer.id.0);
        put_u32(&mut hasher, buffer.layout.token());
        hasher.update(&buffer.capacity_bytes.to_le_bytes());
        put_u32(&mut hasher, buffer.producer.0);
        put_u32(&mut hasher, buffer.consumers.len() as u32);
        for consumer in &buffer.consumers {
            put_u32(&mut hasher, consumer.0);
        }
        put_u32(&mut hasher, buffer.last_consumer.0);
        match buffer.aliases {
            Some(alias) => {
                hasher.update(&[1]);
                put_u32(&mut hasher, alias.0);
            }
            None => {
                hasher.update(&[0]);
            }
        };
    }
    put_u32(&mut hasher, plan.feedback.len() as u32);
    for feedback in &plan.feedback {
        put_u32(&mut hasher, feedback.id.0);
        put_u32(&mut hasher, feedback.from_step.0);
        put_u32(&mut hasher, feedback.from_port);
        put_u32(&mut hasher, feedback.to_step.0);
        put_u32(&mut hasher, feedback.to_port);
        put_u32(&mut hasher, feedback.delay.invocations);
        hash_delay_initial(&mut hasher, &feedback.delay.initial);
        hasher.update(&feedback.state_bytes.to_le_bytes());
    }
    put_u32(&mut hasher, plan.propagated_proofs.len() as u32);
    for proof in &plan.propagated_proofs {
        put_str(&mut hasher, proof);
    }
    put_u32(&mut hasher, plan.propagated_policy.len() as u32);
    for policy in &plan.propagated_policy {
        put_str(&mut hasher, policy);
    }
    put_u32(&mut hasher, u32::from(plan.resulting_fidelity));
    hasher.update(&plan.peak_bytes.to_le_bytes());
    hasher.update(&plan.persistent_state_bytes.to_le_bytes());
    hash_session(&mut hasher, plan.session.as_ref());
    *hasher.finalize().as_bytes()
}

fn put_str(hasher: &mut blake3::Hasher, value: &str) {
    put_u32(hasher, value.len() as u32);
    hasher.update(value.as_bytes());
}

fn put_u32(hasher: &mut blake3::Hasher, value: u32) {
    hasher.update(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::compile::test_support::fixture;
    use crate::compile::{CompileError, Compiler, KernelRegistry};
    use crate::model::{Capability, ExecutionRealm, ImplementationId, KernelId, NodeId};

    #[test]
    fn deterministic_across_insertion_order() {
        let (registry_a, graph_a) = fixture(false);
        let (registry_template, graph_b) = fixture(true);
        let mut registry_b = KernelRegistry::default();
        for descriptor in registry_template.descriptors.values().rev() {
            registry_b.register_descriptor(descriptor.clone()).unwrap();
        }
        for kernel in registry_template.kernels.values().rev() {
            registry_b.register_kernel(kernel.clone()).unwrap();
        }
        let a = Compiler::new(&registry_a, ExecutionRealm::HostStream)
            .compile(&graph_a)
            .unwrap();
        let b = Compiler::new(&registry_b, ExecutionRealm::HostStream)
            .compile(&graph_b)
            .unwrap();
        assert_eq!(a.graph_id, b.graph_id);
        assert_eq!(a.plan_id, b.plan_id);
        assert_eq!(a.order, vec![NodeId(0), NodeId(1), NodeId(2)]);
        assert_eq!(a.nodes.len(), 2, "source and process must fuse");
    }

    #[test]
    fn semantic_graph_identity_covers_graph_contracts() {
        let (registry, graph) = fixture(false);
        let baseline = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap()
            .graph_id;

        let mut variants = Vec::new();
        let mut policy = graph.clone();
        policy.policy.push("export-controlled".to_string());
        variants.push(policy);
        let mut proofs = graph.clone();
        proofs.required_proofs.push("calibrated".to_string());
        variants.push(proofs);
        let mut fidelity = graph.clone();
        fidelity.minimum_fidelity -= 1;
        variants.push(fidelity);

        for variant in variants {
            let identity = Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&variant)
                .unwrap()
                .graph_id;
            assert_ne!(identity, baseline);
        }

        let mut unsupported = graph.clone();
        unsupported
            .required_capabilities
            .push(Capability("accelerator".to_string()));
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&unsupported),
            Err(CompileError::CapabilityUnsupported(
                "accelerator".to_string()
            ))
        );
    }

    #[test]
    fn semantic_set_order_and_duplicates_do_not_change_identity() {
        let (registry, mut graph) = fixture(false);
        graph
            .policy
            .extend(["alpha".to_string(), "beta".to_string()]);
        graph
            .required_proofs
            .extend(["proof-a".to_string(), "proof-b".to_string()]);
        graph
            .required_capabilities
            .push(Capability("sample".to_string()));
        let canonical = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();

        let mut reordered = graph.clone();
        reordered.policy.reverse();
        reordered.policy.push("alpha".to_string());
        reordered.required_proofs.reverse();
        reordered.required_proofs.push("proof-a".to_string());
        reordered.required_capabilities.reverse();
        reordered
            .required_capabilities
            .push(Capability("sample".to_string()));
        let duplicate = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&reordered)
            .unwrap();
        assert_eq!(canonical.graph_id, duplicate.graph_id);
        assert_eq!(canonical.plan_id, duplicate.plan_id);
    }

    #[test]
    fn descriptor_and_implementation_contracts_are_identity_bound() {
        let (registry, graph) = fixture(false);
        let baseline = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();

        let mut descriptor_changed = registry.clone();
        descriptor_changed
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .policy
            .adds
            .push("regulated".to_string());
        let semantic_change = Compiler::new(&descriptor_changed, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_ne!(baseline.graph_id, semantic_change.graph_id);

        let mut implementation_changed = registry.clone();
        implementation_changed
            .kernels
            .get_mut(&KernelId(100))
            .unwrap()
            .implementation_id = ImplementationId([222; 32]);
        let physical_change = Compiler::new(&implementation_changed, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(baseline.graph_id, physical_change.graph_id);
        assert_ne!(baseline.plan_id, physical_change.plan_id);
    }

    #[test]
    fn all_realms_compile_the_same_semantic_graph() {
        let (registry, graph) = fixture(false);
        let host = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let mcu = Compiler::new(&registry, ExecutionRealm::McuAot)
            .compile(&graph)
            .unwrap();
        let durable = Compiler::new(&registry, ExecutionRealm::BlutDurable)
            .compile(&graph)
            .unwrap();
        assert_eq!(host.graph_id, mcu.graph_id);
        assert_eq!(host.graph_id, durable.graph_id);
        assert_eq!(host.order, mcu.order);
        assert_eq!(host.order, durable.order);
        assert_ne!(host.plan_id, mcu.plan_id);
        assert_ne!(host.plan_id, durable.plan_id);
        for plan in [&host, &mcu, &durable] {
            assert_eq!(
                crate::CompiledPlan::from_aot_bytes(
                    &plan.to_aot_bytes().unwrap(),
                    crate::PlanLimits::default()
                )
                .unwrap(),
                *plan.as_plan()
            );
        }
    }

    #[test]
    fn typed_configuration_defaults_are_identity_canonical_and_invalid_values_fail() {
        let (mut registry, graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("process".into(), 1))
            .unwrap()
            .config
            .fields[0]
            .default = Some(crate::ConfigValue::Text("1".into()));

        let implicit = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let mut explicit_graph = graph.clone();
        explicit_graph.nodes[1]
            .config
            .insert("gain".into(), crate::ConfigValue::Text("1".into()));
        let explicit = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&explicit_graph)
            .unwrap();
        assert_eq!(implicit.graph_id, explicit.graph_id);
        assert_eq!(implicit.plan_id, explicit.plan_id);

        explicit_graph.nodes[1]
            .config
            .insert("gain".into(), crate::ConfigValue::Text("x".repeat(17)));
        assert!(matches!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&explicit_graph),
            Err(CompileError::InvalidConfig(NodeId(1), _))
        ));
    }
}
