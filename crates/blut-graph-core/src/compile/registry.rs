// SPDX-License-Identifier: AGPL-3.0-or-later
//! The trusted registry of node descriptors, kernels and subgraph schemas, and
//! authorization of a decoded plan against it.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use super::contracts::{
    compiled_port_matches, conversion_contracts_match, failure_domain_union,
    fused_layouts_compatible, normalize_contract, port_contract_satisfies, valid_contract_names,
    valid_port_contract, valid_state_contract,
};
use super::error::CompileError;
use super::identity::subgraph_identity;
use super::subgraph::{
    SubgraphBudget, subgraph_implements_descriptor, subgraph_is_acyclic,
    validate_subgraph_lowering, validate_subgraph_path,
};
use crate::model::{
    AuthorizedPlan, CompiledPlan, KernelDescriptor, KernelId, NodeDescriptor, NodeTypeRef,
    PortDescriptor, StateContract, StateScope,
};

#[derive(Clone, Debug, Default)]
pub struct KernelRegistry {
    pub(super) descriptors: BTreeMap<(String, u32), NodeDescriptor>,
    pub(super) kernels: BTreeMap<KernelId, KernelDescriptor>,
    pub(super) subgraphs: BTreeMap<crate::SubgraphId, crate::SubgraphSchema>,
}

impl KernelRegistry {
    /// Return exact normalized semantic contract trusted by this registry.
    ///
    /// Product runtimes use this after compilation to ensure live policy grants
    /// are required by the semantic node they authorize.
    pub fn descriptor(&self, node_type: &NodeTypeRef) -> Option<&NodeDescriptor> {
        self.descriptors
            .get(&(node_type.type_name.clone(), node_type.version))
    }

    pub fn register_descriptor(
        &mut self,
        mut descriptor: NodeDescriptor,
    ) -> Result<(), CompileError> {
        for port in descriptor
            .inputs
            .iter_mut()
            .chain(descriptor.outputs.iter_mut())
        {
            port.layouts.sort_unstable();
            port.layouts.dedup();
            normalize_contract(&mut port.proof, &mut port.policy);
        }
        descriptor.capabilities.sort_unstable();
        descriptor.capabilities.dedup();
        descriptor.targets.sort_unstable();
        descriptor.targets.dedup();
        descriptor.proof.requires.sort_unstable();
        descriptor.proof.requires.dedup();
        descriptor.proof.provides.sort_unstable();
        descriptor.proof.provides.dedup();
        descriptor.proof.invalidates.sort_unstable();
        descriptor.proof.invalidates.dedup();
        descriptor.policy.requires.sort_unstable();
        descriptor.policy.requires.dedup();
        descriptor.policy.adds.sort_unstable();
        descriptor.policy.adds.dedup();
        descriptor.failure.domains.sort_unstable();
        descriptor.failure.domains.dedup();
        if let Some(lowering) = &mut descriptor.subgraph {
            lowering.input_map.sort_unstable();
            lowering.input_map.dedup();
            lowering.output_map.sort_unstable();
            lowering.output_map.dedup();
            lowering.config_map.sort_unstable();
            lowering.config_map.dedup();
        }
        descriptor.config.normalize().map_err(|_| {
            CompileError::InvalidDescriptor(descriptor.type_name.clone(), descriptor.version)
        })?;
        let key = (descriptor.type_name.clone(), descriptor.version);
        if self.descriptors.contains_key(&key) {
            return Err(CompileError::DuplicateDescriptor(key.0, key.1));
        }
        fn invalid_ports(ports: &[PortDescriptor]) -> bool {
            let mut names = BTreeSet::new();
            ports.iter().any(|port| {
                port.name.is_empty()
                    || port.semantic_type.is_empty()
                    || port.max_bytes == 0
                    || port.layouts.is_empty()
                    || !valid_port_contract(port)
                    || !names.insert(port.name.as_str())
            })
        }
        if descriptor.type_name.is_empty()
            || descriptor.version == 0
            || descriptor.resources.threads == 0
            || !valid_contract_names(&descriptor.proof, &descriptor.policy)
            || invalid_ports(&descriptor.inputs)
            || invalid_ports(&descriptor.outputs)
            || (descriptor.effect == crate::model::Effect::AtMostOnce && descriptor.retry_limit > 0)
            || descriptor
                .failure
                .domains
                .iter()
                .any(|domain| domain.is_empty())
            || (descriptor.partiality == crate::model::Partiality::ExplicitGaps
                && descriptor.failure.domains.is_empty())
            || !valid_state_contract(&descriptor.state)
        {
            return Err(CompileError::InvalidDescriptor(key.0, key.1));
        }
        if descriptor.subgraph.as_ref().is_some_and(|lowering| {
            validate_subgraph_lowering(&descriptor, lowering, &self.subgraphs, &self.descriptors)
                .is_err()
        }) {
            return Err(CompileError::InvalidDescriptor(key.0, key.1));
        }
        self.descriptors.insert(key, descriptor);
        Ok(())
    }

    pub fn register_subgraph(
        &mut self,
        mut schema: crate::SubgraphSchema,
    ) -> Result<(), CompileError> {
        schema.nodes.sort_by_key(|node| node.id);
        schema
            .edges
            .sort_by_key(|edge| (edge.from.clone(), edge.to.clone()));
        schema.inputs.sort_unstable();
        schema.outputs.sort_unstable();
        let duplicate_nodes = schema.nodes.windows(2).any(|pair| pair[0].id == pair[1].id);
        let duplicate_edges = schema.edges.windows(2).any(|pair| pair[0] == pair[1]);
        let duplicate_interface = |ports: &[crate::SubgraphInterfacePort]| {
            ports.windows(2).any(|pair| pair[0].name == pair[1].name)
                || ports
                    .iter()
                    .map(|port| &port.inner)
                    .collect::<BTreeSet<_>>()
                    .len()
                    != ports.len()
        };
        if schema.version == 0
            || schema.nodes.is_empty()
            || duplicate_nodes
            || duplicate_edges
            || duplicate_interface(&schema.inputs)
            || duplicate_interface(&schema.outputs)
            || schema.id != subgraph_identity(&schema)
            || self.subgraphs.contains_key(&schema.id)
        {
            return Err(CompileError::InvalidSubgraph(schema.id));
        }
        let mut descriptors = BTreeMap::new();
        for node in &schema.nodes {
            let descriptor = self
                .descriptors
                .get(&(node.node_type.type_name.clone(), node.node_type.version))
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            let invalid_config = match descriptor.config.canonicalize(&node.config) {
                Ok(canonical) => canonical != node.config,
                Err(_) => true,
            };
            let invalid_child = match node.child {
                Some(child) if child == schema.id => true,
                Some(child) => self.subgraphs.get(&child).is_none_or(|child| {
                    !subgraph_implements_descriptor(child, descriptor, &self.descriptors)
                }),
                None => false,
            };
            if invalid_config || invalid_child {
                return Err(CompileError::InvalidSubgraph(schema.id));
            }
            descriptors.insert(node.id, descriptor);
        }
        let mut bound_inputs = BTreeSet::new();
        for edge in &schema.edges {
            let from = descriptors
                .get(&edge.from.node)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            let to = descriptors
                .get(&edge.to.node)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            let output = from
                .outputs
                .iter()
                .find(|port| port.name == edge.from.port)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            let input = to
                .inputs
                .iter()
                .find(|port| port.name == edge.to.port)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            if !port_contract_satisfies(output, input) || !bound_inputs.insert(edge.to.clone()) {
                return Err(CompileError::InvalidSubgraph(schema.id));
            }
        }
        for port in &schema.inputs {
            let descriptor = descriptors
                .get(&port.inner.node)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            if port.name.is_empty()
                || !descriptor
                    .inputs
                    .iter()
                    .any(|input| input.name == port.inner.port)
                || !bound_inputs.insert(port.inner.clone())
            {
                return Err(CompileError::InvalidSubgraph(schema.id));
            }
        }
        for port in &schema.outputs {
            let descriptor = descriptors
                .get(&port.inner.node)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            if port.name.is_empty()
                || !descriptor
                    .outputs
                    .iter()
                    .any(|output| output.name == port.inner.port)
            {
                return Err(CompileError::InvalidSubgraph(schema.id));
            }
        }
        if descriptors.iter().any(|(node, descriptor)| {
            descriptor.inputs.iter().any(|input| {
                !input.optional
                    && !bound_inputs.contains(&crate::PortRef {
                        node: *node,
                        port: input.name.clone(),
                    })
            })
        }) || !subgraph_is_acyclic(&schema)
        {
            return Err(CompileError::InvalidSubgraph(schema.id));
        }
        self.subgraphs.insert(schema.id, schema);
        Ok(())
    }

    pub fn register_kernel(&mut self, mut kernel: KernelDescriptor) -> Result<(), CompileError> {
        kernel.input_layouts.sort_unstable();
        kernel.input_layouts.dedup();
        kernel.output_layouts.sort_unstable();
        kernel.output_layouts.dedup();
        let id = kernel.id;
        if self.kernels.contains_key(&id) {
            return Err(CompileError::DuplicateKernel(id));
        }
        let conversion_role = kernel.conversion.is_some();
        if conversion_role != kernel.implements.is_empty()
            || kernel.resources.threads == 0
            || kernel.conversion.as_ref().is_some_and(|conversion| {
                conversion.max_input_bytes == 0
                    || conversion.max_output_bytes == 0
                    || conversion.semantic_type.is_empty()
                    || conversion.from == conversion.to
                    || !kernel.input_layouts.contains(&conversion.from)
                    || !kernel.output_layouts.contains(&conversion.to)
                    || kernel.determinism != crate::model::Determinism::BitExact
            })
        {
            return Err(CompileError::InvalidKernelContract(id));
        }
        self.kernels.insert(id, kernel);
        Ok(())
    }

    /// Apply one outer node instance's canonical configuration to its declared
    /// inner DAG. This is an explicit reference graph, not physical inlining:
    /// callers compile it normally with fusion enabled or disabled.
    ///
    /// The interface inputs become the reference graph's invocation inputs,
    /// and its contract is what every one of the outer node's input values
    /// was guaranteed to carry. That is the proof and policy requirements
    /// every outer input port shares, which the outer edge (or the outer
    /// graph's contract, for an invocation-bound port) discharged, and the
    /// outer node's own proof requirements, which the semantic pass checks
    /// against what every input carries. The outer node's own policy
    /// requirements are not included when it has inputs: the semantic pass
    /// joins policy labels by union, so such a requirement is met when any
    /// one input carries the label. A node without inputs starts from the
    /// outer graph's contract alone, so its own policy requirements are
    /// included.
    ///
    /// A graph has one contract for all of its invocation inputs, so a
    /// requirement of only some ports is not assumed: it vouches for that
    /// port's value, not for its siblings'. An interface port that requires
    /// more than that contract is therefore refused
    /// (`InvocationContractMismatch`) when the reference graph is compiled.
    pub fn materialize_subgraph(
        &self,
        instance: &crate::NodeInstance,
    ) -> Result<crate::MaterializedSubgraph, CompileError> {
        let descriptor = self
            .descriptors
            .get(&(instance.descriptor.clone(), instance.descriptor_version))
            .ok_or_else(|| {
                CompileError::UnknownDescriptor(
                    instance.descriptor.clone(),
                    instance.descriptor_version,
                )
            })?;
        let lowering = descriptor
            .subgraph
            .as_ref()
            .ok_or(CompileError::InvalidSubgraph(crate::SubgraphId([0; 32])))?;
        validate_subgraph_lowering(descriptor, lowering, &self.subgraphs, &self.descriptors)?;
        let schema = self
            .subgraphs
            .get(&lowering.subgraph)
            .ok_or(CompileError::UnknownSubgraph(lowering.subgraph))?;
        if schema.nodes.iter().any(|node| node.child.is_some()) {
            return Err(CompileError::InvalidSubgraph(schema.id));
        }
        let outer_config = descriptor
            .config
            .canonicalize(&instance.config)
            .map_err(|error| CompileError::InvalidConfig(instance.id, error))?;
        let mut nodes = schema
            .nodes
            .iter()
            .map(|node| crate::NodeInstance {
                id: node.id,
                descriptor: node.node_type.type_name.clone(),
                descriptor_version: node.node_type.version,
                config: node.config.clone(),
            })
            .collect::<Vec<_>>();
        for binding in &lowering.config_map {
            let value = outer_config
                .get(&binding.outer)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?
                .clone();
            let node = nodes
                .iter_mut()
                .find(|node| node.id == binding.node)
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            node.config.insert(binding.inner.clone(), value);
        }
        for node in &mut nodes {
            let inner = self
                .descriptors
                .get(&(node.descriptor.clone(), node.descriptor_version))
                .ok_or(CompileError::InvalidSubgraph(schema.id))?;
            node.config = inner
                .config
                .canonicalize(&node.config)
                .map_err(|_| CompileError::InvalidSubgraph(schema.id))?;
        }

        let map_interfaces =
            |maps: &[crate::PortMap], interfaces: &[crate::SubgraphInterfacePort]| {
                maps.iter()
                    .map(|map| {
                        interfaces
                            .iter()
                            .find(|interface| interface.name == map.inner)
                            .map(|interface| crate::SubgraphInterfacePort {
                                name: map.outer.clone(),
                                inner: interface.inner.clone(),
                            })
                            .ok_or(CompileError::InvalidSubgraph(schema.id))
                    })
                    .collect::<Result<Vec<_>, _>>()
            };
        let mut inputs = map_interfaces(&lowering.input_map, &schema.inputs)?;
        let mut outputs = map_interfaces(&lowering.output_map, &schema.outputs)?;
        inputs.sort_unstable();
        outputs.sort_unstable();
        let mut required_capabilities = schema
            .nodes
            .iter()
            .flat_map(|node| {
                self.descriptors[&(node.node_type.type_name.clone(), node.node_type.version)]
                    .capabilities
                    .clone()
            })
            .collect::<Vec<_>>();
        required_capabilities.sort_unstable();
        required_capabilities.dedup();
        // What every input port requires: the intersection over the ports,
        // and nothing for a node without inputs.
        let shared = |requires: fn(&crate::PortDescriptor) -> &Vec<String>| {
            let mut ports = descriptor.inputs.iter();
            let mut shared = ports.next().map(requires).cloned().unwrap_or_default();
            for port in ports {
                shared.retain(|name| requires(port).contains(name));
            }
            shared
        };
        // The semantic pass meets proofs by intersection, so the outer node's
        // own proof requirements held of every value it received. It joins
        // policy labels by union, so the outer node's own policy requirement
        // held only of some value, unless the node has no inputs: then the
        // only value it started from was the outer graph's contract.
        let mut required_proofs = descriptor.proof.requires.clone();
        required_proofs.extend(shared(|port| &port.proof.requires));
        let mut policy = shared(|port| &port.policy.requires);
        if descriptor.inputs.is_empty() {
            policy.extend(descriptor.policy.requires.iter().cloned());
        }
        required_proofs.sort_unstable();
        required_proofs.dedup();
        policy.sort_unstable();
        policy.dedup();
        Ok(crate::MaterializedSubgraph {
            graph: crate::Graph {
                version: 3,
                nodes,
                edges: schema.edges.clone(),
                feedback: Vec::new(),
                invocation_inputs: inputs
                    .iter()
                    .map(|interface| interface.inner.clone())
                    .collect(),
                required_capabilities,
                required_proofs,
                policy,
                minimum_fidelity: descriptor.fidelity.minimum_input,
                session: None,
            },
            inputs,
            outputs,
        })
    }

    /// Decode an untrusted physical plan, bind it to a trusted realm/PlanId,
    /// and verify every executable step against this registry before use.
    ///
    /// What this re-derives is what the registry knows: each step's kernel,
    /// descriptor and port contracts, and each buffer and feedback edge
    /// between two ports. The graph's own contract (its required proofs and
    /// policy) is not in the plan, so two checks the compiler makes against it
    /// rest on the trusted `PlanId` instead, which binds the plan's `GraphId`
    /// and through it that contract: the requirements of an invocation-bound
    /// input port, and of a feedback edge's port while the edge delivers its
    /// initial value, against the graph contract; and the proof, policy and
    /// fidelity propagation over edges, invocation inputs and feedback. Trust a
    /// `PlanId` only from a compiler that makes them; graph-core up to 0.3.0
    /// did not check invocation-bound ports or feedback initial values, joined
    /// an invocation-bound node's edge inputs without the graph contract, and
    /// ignored feedback in the semantic pass.
    pub fn decode_authorized_plan(
        &self,
        bytes: &[u8],
        limits: crate::PlanLimits,
        authorization: crate::PlanAuthorization,
    ) -> Result<AuthorizedPlan, crate::PlanDecodeError> {
        let plan = CompiledPlan::from_authorized_aot_bytes(bytes, limits, authorization)?;
        let target = plan.realm.target();
        // As in `Compiler::compile`: one subgraph budget for the whole plan,
        // and each lowering validated once however many steps use it.
        let mut subgraph_budget =
            SubgraphBudget::new(limits.max_subgraph_depth, limits.max_contract_entries);
        let mut validated_lowerings = BTreeSet::new();
        for node in &plan.nodes {
            let kernel = self
                .kernels
                .get(&node.kernel)
                .ok_or(crate::PlanDecodeError::UnauthorizedPlan)?;
            if kernel.target != target
                || kernel.implements != node.semantic_types
                || kernel.implementation_id != node.implementation_id
                || kernel.conversion != node.conversion
                || kernel.resources != node.resources
                || kernel.determinism != node.determinism
                || kernel.lowering != node.lowering
            {
                return Err(crate::PlanDecodeError::UnauthorizedPlan);
            }
            if let Some(conversion) = &node.conversion {
                if !kernel.implements.is_empty()
                    || node.input_ports.as_slice() != ["input"]
                    || node.output_ports.as_slice() != ["output"]
                    || node.input_contracts.len() != 1
                    || node.output_contracts.len() != 1
                    || !conversion_contracts_match(
                        &node.input_contracts[0],
                        &node.output_contracts[0],
                        conversion,
                    )
                    || node.partiality != crate::model::Partiality::Atomic
                    || !node.failure.domains.is_empty()
                    || node.state != StateContract::stateless()
                    || !node.subgraph_path.is_empty()
                {
                    return Err(crate::PlanDecodeError::UnauthorizedPlan);
                }
                continue;
            }
            let mut semantic_descriptors = Vec::with_capacity(node.semantic_types.len());
            for semantic_type in &node.semantic_types {
                semantic_descriptors.push(
                    self.descriptors
                        .get(&(semantic_type.type_name.clone(), semantic_type.version))
                        .ok_or(crate::PlanDecodeError::UnauthorizedPlan)?,
                );
            }
            let first = semantic_descriptors
                .first()
                .ok_or(crate::PlanDecodeError::UnauthorizedPlan)?;
            let last = semantic_descriptors
                .last()
                .ok_or(crate::PlanDecodeError::UnauthorizedPlan)?;
            if semantic_descriptors.iter().zip(&node.semantic_configs).any(
                |(descriptor, config)| match descriptor.config.canonicalize(config) {
                    Ok(canonical) => canonical != *config,
                    Err(_) => true,
                },
            ) {
                return Err(crate::PlanDecodeError::UnauthorizedPlan);
            }
            if semantic_descriptors
                .iter()
                .any(|descriptor| kernel.determinism > descriptor.determinism)
                || !fused_layouts_compatible(first, last, kernel)
                || node.input_bindings.len() != first.inputs.len()
                || node.output_bindings.len() != last.outputs.len()
                || node.input_ports
                    != first
                        .inputs
                        .iter()
                        .map(|port| port.name.clone())
                        .collect::<Vec<_>>()
                || node.input_contracts.len() != first.inputs.len()
                || node.output_contracts.len() != last.outputs.len()
                || node
                    .input_contracts
                    .iter()
                    .any(|contract| !kernel.input_layouts.contains(&contract.layout))
                || node
                    .output_contracts
                    .iter()
                    .any(|contract| !kernel.output_layouts.contains(&contract.layout))
                || node
                    .input_contracts
                    .iter()
                    .zip(&first.inputs)
                    .any(|(compiled, port)| !compiled_port_matches(compiled, port))
                || node
                    .output_contracts
                    .iter()
                    .zip(&last.outputs)
                    .any(|(compiled, port)| !compiled_port_matches(compiled, port))
                || node.output_ports
                    != last
                        .outputs
                        .iter()
                        .map(|port| port.name.clone())
                        .collect::<Vec<_>>()
                || first
                    .inputs
                    .iter()
                    .zip(&node.input_bindings)
                    .enumerate()
                    .any(|(input_index, (port, binding))| {
                        (!port.optional && matches!(binding, crate::model::InputBinding::Absent))
                            || match binding {
                                crate::model::InputBinding::Invocation(invocation) => plan
                                    .invocation_ports
                                    .get(*invocation as usize)
                                    .is_none_or(|invocation_port| {
                                        invocation_port.node != node.semantic_nodes[0]
                                            || invocation_port.port
                                                != first.inputs[input_index].name
                                    }),
                                _ => false,
                            }
                    })
            {
                return Err(crate::PlanDecodeError::UnauthorizedPlan);
            }
            if semantic_descriptors.len() == 1 {
                if node.effect != first.effect
                    || node.retry_limit != first.retry_limit
                    || node.state != first.state
                    || node.subgraph_path
                        != first
                            .subgraph
                            .iter()
                            .map(|lowering| lowering.subgraph)
                            .collect::<Vec<_>>()
                    || node.partiality != first.partiality
                    || node.failure != first.failure
                {
                    return Err(crate::PlanDecodeError::UnauthorizedPlan);
                }
                if let Some(lowering) = &first.subgraph
                    && validated_lowerings.insert((first.type_name.as_str(), first.version))
                {
                    validate_subgraph_path(
                        &self.subgraphs,
                        lowering.subgraph,
                        &mut subgraph_budget,
                    )
                    .map_err(|_| crate::PlanDecodeError::UnauthorizedPlan)?;
                    validate_subgraph_lowering(first, lowering, &self.subgraphs, &self.descriptors)
                        .map_err(|_| crate::PlanDecodeError::UnauthorizedPlan)?;
                }
            } else {
                let expected_failures = failure_domain_union(semantic_descriptors.iter().copied());
                if node.effect != crate::model::Effect::Pure
                    || node.retry_limit != 0
                    || node.state != StateContract::stateless()
                    || !node.subgraph_path.is_empty()
                    || node.partiality != crate::model::Partiality::Atomic
                    || node.failure.domains != expected_failures
                    || semantic_descriptors.iter().any(|descriptor| {
                        descriptor.effect != crate::model::Effect::Pure
                            || descriptor.state.scope != StateScope::Stateless
                            || descriptor.retry_limit != 0
                            || descriptor.state.checkpointable()
                            || descriptor.partiality != crate::model::Partiality::Atomic
                            || descriptor.subgraph.is_some()
                    })
                {
                    return Err(crate::PlanDecodeError::UnauthorizedPlan);
                }
            }
        }
        Ok(AuthorizedPlan::new(plan))
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::{String, ToString};
    use alloc::vec;
    use alloc::vec::Vec;

    use super::KernelRegistry;
    use crate::compile::test_support::{descriptor, fixture, lower_onto_leaf};
    use crate::compile::{CompileError, Compiler, hash_plan};
    use crate::model::{
        CompiledPlan, DomainToken, DomainType, Edge, ExecutionRealm, KernelId, NodeId,
        NodeInstance, NodeTypeRef, PlanId, PortDescriptor, PortRef,
    };

    /// `from_aot_bytes` checks untrusted bytes before anything authorizes
    /// them, so its checks must cost the plan's size, not its square. A step
    /// with many outputs or inputs, or a buffer with many consumers, was
    /// checked by scanning the step's bindings or the buffer's consumers once
    /// per buffer or binding. Counted are comparisons of step and buffer
    /// identifiers (`crate::probe`), which a scan makes however it is written.
    #[test]
    fn plan_decode_is_linear_in_fan_in_and_fan_out() {
        // `source` with `width` outputs, each read by its own input of `sink`.
        let wide = |width: usize| {
            let (mut registry, mut graph) = fixture(false);
            let ports = |prefix: &str| {
                (0..width)
                    .map(|index| {
                        PortDescriptor::opaque(
                            alloc::format!("{prefix}{index}"),
                            "sample.block",
                            64,
                        )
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
        };
        // `source` read by `width` sinks through one buffer.
        let fan_out = |width: usize| {
            let (registry, mut graph) = fixture(false);
            let source = graph.nodes[0].clone();
            let sink = graph.nodes[2].clone();
            graph.nodes = core::iter::once(source)
                .chain((1..=width as u32).map(|id| NodeInstance {
                    id: NodeId(id),
                    ..sink.clone()
                }))
                .collect();
            graph.edges = (1..=width as u32)
                .map(|id| Edge {
                    from: PortRef {
                        node: NodeId(0),
                        port: "out".to_string(),
                    },
                    to: PortRef {
                        node: NodeId(id),
                        port: "in".to_string(),
                    },
                })
                .collect();
            (registry, graph)
        };
        let comparisons = |(registry, graph): (KernelRegistry, crate::Graph)| {
            let bytes = Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .unwrap()
                .to_aot_bytes()
                .unwrap();
            let limits = crate::PlanLimits {
                max_bytes: 16 << 20,
                ..crate::PlanLimits::default()
            };
            let (plan, compared) =
                crate::probe::comparisons(|| CompiledPlan::from_aot_bytes(&bytes, limits));
            plan.unwrap();
            compared
        };
        let measured = [
            ("wide", comparisons(wide(16)), comparisons(wide(2048))),
            (
                "fan-out",
                comparisons(fan_out(16)),
                comparisons(fan_out(2048)),
            ),
        ];
        for (shape, small, large) in measured {
            std::eprintln!("{shape}: {small} comparisons at width 16, {large} at 2048");
        }
        for (shape, small, large) in measured {
            // 128 times the width may cost up to six times the comparisons per
            // unit of width, for the logarithm of an index lookup; a scan per
            // binding costs far more.
            assert!(
                large <= 6 * 128 * small,
                "{shape}: {large} comparisons at width 2048, {small} at 16"
            );
        }
    }

    /// A compiled `source -> sink` plan whose one buffer's producer port
    /// provides `count` proof and `count` policy labels and whose consumer
    /// port requires all of them, its identity recomputed. Valid: decode does
    /// not check a port's contract against the registry.
    fn labelled_plan(count: usize) -> CompiledPlan {
        let (registry, mut graph) = fixture(false);
        graph.nodes.retain(|node| node.id != NodeId(1));
        graph.edges = vec![Edge {
            from: PortRef {
                node: NodeId(0),
                port: "out".to_string(),
            },
            to: PortRef {
                node: NodeId(2),
                port: "in".to_string(),
            },
        }];
        let mut plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap()
            .into_plan();
        // Zero-padded, so they sort as they are numbered.
        let labels: Vec<String> = (0..count)
            .map(|index| alloc::format!("label-{index:08}"))
            .collect();
        let buffer = plan.buffers[0].clone();
        let producer = &mut plan.nodes[buffer.producer.0 as usize].output_contracts[0];
        producer.proof.provides = labels.clone();
        producer.policy.adds = labels.clone();
        let consumer = &mut plan.nodes[buffer.consumers[0].0 as usize].input_contracts[0];
        consumer.proof.requires = labels.clone();
        consumer.policy.requires = labels;
        plan.plan_id = PlanId(hash_plan(&plan));
        plan
    }

    /// A port's required proof and policy labels are found among its
    /// producer's by bisection, which decode already requires sorted, not by
    /// a scan: `from_aot_bytes` checks untrusted bytes before anything
    /// authorizes them, and a port requiring as many labels as its producer
    /// provides cost the square of that count. Labels are strings, so the
    /// lookup counts its own comparisons (`crate::probe`): at least one per
    /// required label, since each must be found, and at most a logarithm of
    /// the labels provided, plus one.
    #[test]
    fn plan_decode_bisects_contract_labels() {
        let decode = |plan: &CompiledPlan| {
            let bytes = plan.to_aot_bytes().unwrap();
            let (decoded, compared) = crate::probe::comparisons(|| {
                CompiledPlan::from_aot_bytes(&bytes, crate::PlanLimits::default())
            });
            assert_eq!(decoded.as_ref(), Ok(plan));
            compared
        };
        let count = 4096usize;
        // Identifier comparisons do not depend on the labels.
        let labelled = decode(&labelled_plan(count)) - decode(&labelled_plan(0));
        let lookups = 2 * count as u64;
        let per_lookup = u64::from(usize::BITS - count.leading_zeros()) + 1;
        assert!(
            (lookups..=lookups * per_lookup).contains(&labelled),
            "{labelled} label comparisons for {lookups} lookups among {count} labels"
        );
    }

    /// Bytes that do not claim the authorized realm and `PlanId` are refused
    /// before they are checked, so they cost their decode and no more: no
    /// identifier or label is compared, however many labels their ports
    /// require. The claim alone authorizes nothing.
    #[test]
    fn an_unauthorized_plan_is_refused_before_it_is_checked() {
        let plan = labelled_plan(4096);
        let authorize = |bytes: &[u8], expected_realm, expected_plan_id| {
            crate::probe::comparisons(|| {
                CompiledPlan::from_authorized_aot_bytes(
                    bytes,
                    crate::PlanLimits::default(),
                    crate::PlanAuthorization {
                        expected_realm,
                        expected_plan_id,
                    },
                )
            })
        };
        let bytes = plan.to_aot_bytes().unwrap();
        assert_eq!(
            authorize(&bytes, plan.realm, PlanId([9; 32])),
            (Err(crate::PlanDecodeError::UnauthorizedPlan), 0)
        );
        assert_eq!(
            authorize(&bytes, ExecutionRealm::McuAot, plan.plan_id),
            (Err(crate::PlanDecodeError::RealmMismatch), 0)
        );
        let (authorized, compared) = authorize(&bytes, plan.realm, plan.plan_id);
        assert_eq!(authorized, Ok(plan.clone()));
        assert!(compared > 0);

        let mut forged = plan.clone();
        let consumer = forged.buffers[0].consumers[0].0 as usize;
        forged.nodes[consumer].input_contracts[0]
            .proof
            .requires
            .pop();
        assert_eq!(
            authorize(&forged.to_aot_bytes().unwrap(), plan.realm, plan.plan_id).0,
            Err(crate::PlanDecodeError::IdentityMismatch)
        );
    }

    /// The bisection above, timed: decoding a port that requires every one of
    /// its producer's labels costs about the same per label at 16,000 labels
    /// as at 1,000. A scan cost sixteen times as much per label.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "times an optimized build; run with cargo test --release"
    )]
    fn plan_decode_time_is_linear_in_contract_labels() {
        let limits = crate::PlanLimits {
            max_bytes: 16 << 20,
            max_contract_entries: 1 << 20,
            ..crate::PlanLimits::default()
        };
        let nanos_per_label = |count: usize| {
            let bytes = labelled_plan(count).to_aot_bytes().unwrap();
            let fastest = (0..3)
                .map(|_| {
                    let start = std::time::Instant::now();
                    CompiledPlan::from_aot_bytes(&bytes, limits).unwrap();
                    start.elapsed()
                })
                .min()
                .expect("three runs");
            fastest.as_nanos() / count as u128
        };
        let small = nanos_per_label(1000);
        let large = nanos_per_label(16_000);
        std::eprintln!("ns per label {small} at 1000, {large} at 16000");
        assert!(
            large <= 3 * small,
            "{large} ns per label at 16000, {small} ns at 1000"
        );
    }

    #[test]
    fn descriptor_lookup_returns_normalized_registered_contract_only() {
        let mut registry = KernelRegistry::default();
        let mut contract = descriptor("lookup", false);
        contract.policy.requires = vec!["z".into(), "a".into(), "z".into()];
        let node_type = NodeTypeRef {
            type_name: contract.type_name.clone(),
            version: contract.version,
        };
        registry.register_descriptor(contract).unwrap();

        assert_eq!(
            registry.descriptor(&node_type).unwrap().policy.requires,
            ["a", "z"]
        );
        assert!(
            registry
                .descriptor(&NodeTypeRef {
                    type_name: "missing".into(),
                    version: 1,
                })
                .is_none()
        );
    }

    #[test]
    fn duplicate_registry_identities_do_not_replace_the_first_definition() {
        let (mut registry, graph) = fixture(false);
        let descriptor_key = ("source".to_string(), 1);
        let original_descriptor = registry.descriptors[&descriptor_key].clone();
        let mut replacement_descriptor = original_descriptor.clone();
        replacement_descriptor.targets.clear();
        assert_eq!(
            registry.register_descriptor(replacement_descriptor),
            Err(CompileError::DuplicateDescriptor("source".to_string(), 1))
        );
        assert_eq!(registry.descriptors[&descriptor_key], original_descriptor);

        let original_kernel = registry.kernels[&KernelId(0)].clone();
        let mut replacement_kernel = original_kernel.clone();
        replacement_kernel.implements[0].type_name = "replacement".to_string();
        assert_eq!(
            registry.register_kernel(replacement_kernel),
            Err(CompileError::DuplicateKernel(KernelId(0)))
        );
        assert_eq!(registry.kernels[&KernelId(0)], original_kernel);
        Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
    }

    #[test]
    fn descriptor_registration_rejects_empty_contract_names() {
        let mut descriptor_contract = descriptor("empty-descriptor-contract", false);
        descriptor_contract.policy.adds.push(String::new());
        let mut registry = KernelRegistry::default();
        assert_eq!(
            registry.register_descriptor(descriptor_contract),
            Err(CompileError::InvalidDescriptor(
                "empty-descriptor-contract".to_string(),
                1
            ))
        );

        let mut port_contract = descriptor("empty-port-contract", false);
        port_contract.outputs[0].proof.provides.push(String::new());
        assert_eq!(
            registry.register_descriptor(port_contract),
            Err(CompileError::InvalidDescriptor(
                "empty-port-contract".to_string(),
                1
            ))
        );
    }

    #[test]
    fn descriptor_registration_rejects_empty_domain_tokens() {
        // The compiler treats a domain token as opaque, so "is it a
        // legal token" reduces to "is it non-empty". That is the ONLY structural
        // claim graph-core still makes about domain vocabulary, and it replaces
        // the pre-migration rejection of `AbirRootType::Unknown("")`. Neither the old
        // check nor this one had a test until now; a guard nothing exercises is
        // indistinguishable from a guard that cannot fire.
        let mut registry = KernelRegistry::default();

        let mut empty_root = descriptor("empty-domain-root", false);
        empty_root.outputs[0].domain.root = DomainToken::default();
        assert_eq!(
            registry.register_descriptor(empty_root),
            Err(CompileError::InvalidDescriptor(
                "empty-domain-root".to_string(),
                1
            ))
        );

        let mut empty_view = descriptor("empty-domain-view", false);
        empty_view.outputs[0].domain.view = DomainToken::new("");
        assert_eq!(
            registry.register_descriptor(empty_view),
            Err(CompileError::InvalidDescriptor(
                "empty-domain-view".to_string(),
                1
            ))
        );

        // A non-empty token graph-core has never heard of is ACCEPTED -- that is
        // the whole point of moving the vocabulary out of the compiler.
        let mut foreign = descriptor("foreign-domain-vocabulary", false);
        foreign.outputs[0].domain = DomainType::new("dicom-series", "frame");
        assert!(registry.register_descriptor(foreign).is_ok());
    }

    #[test]
    fn decode_spends_one_subgraph_budget_for_the_whole_plan() {
        let (mut registry, graph) = fixture(false);
        lower_onto_leaf(&mut registry, "process");
        lower_onto_leaf(&mut registry, "sink");
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let bytes = plan.to_aot_bytes().unwrap();
        let decode = |max_contract_entries| {
            registry.decode_authorized_plan(
                &bytes,
                crate::PlanLimits {
                    max_contract_entries,
                    ..crate::PlanLimits::default()
                },
                crate::PlanAuthorization {
                    expected_realm: plan.realm,
                    expected_plan_id: plan.plan_id,
                },
            )
        };
        // Two lowerings of three entries each.
        assert_eq!(decode(5), Err(crate::PlanDecodeError::UnauthorizedPlan));
        assert_eq!(decode(6).unwrap(), plan);
    }

    #[test]
    fn registry_authorization_rejects_self_consistent_forged_resources() {
        let (registry, graph) = fixture(false);
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let authorization = crate::PlanAuthorization {
            expected_realm: plan.realm,
            expected_plan_id: plan.plan_id,
        };
        assert_eq!(
            registry
                .decode_authorized_plan(
                    &plan.to_aot_bytes().unwrap(),
                    crate::PlanLimits::default(),
                    authorization,
                )
                .unwrap(),
            plan
        );

        let mut forged = plan.clone().into_plan();
        forged.nodes[0].resources.peak_bytes += 1;
        forged.peak_bytes += 1;
        forged.plan_id = PlanId(hash_plan(&forged));
        let bytes = forged.to_aot_bytes().unwrap();
        let forged_authorization = crate::PlanAuthorization {
            expected_realm: forged.realm,
            expected_plan_id: forged.plan_id,
        };
        assert!(
            CompiledPlan::from_authorized_aot_bytes(
                &bytes,
                crate::PlanLimits::default(),
                forged_authorization,
            )
            .is_ok()
        );
        assert_eq!(
            registry.decode_authorized_plan(
                &bytes,
                crate::PlanLimits::default(),
                forged_authorization,
            ),
            Err(crate::PlanDecodeError::UnauthorizedPlan)
        );
    }
}
