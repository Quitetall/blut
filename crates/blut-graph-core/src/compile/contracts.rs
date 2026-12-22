// SPDX-License-Identifier: AGPL-3.0-or-later
//! Predicates over port, state, layout and failure contracts, and the compiled
//! port contracts built from them.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::model::{
    CompiledPortContract, KernelDescriptor, Layout, NodeDescriptor, PortDescriptor, StateContract,
    StateScope,
};

pub(super) fn normalize_contract(
    proof: &mut crate::ProofContract,
    policy: &mut crate::PolicyContract,
) {
    proof.requires.sort_unstable();
    proof.requires.dedup();
    proof.provides.sort_unstable();
    proof.provides.dedup();
    proof.invalidates.sort_unstable();
    proof.invalidates.dedup();
    policy.requires.sort_unstable();
    policy.requires.dedup();
    policy.adds.sort_unstable();
    policy.adds.dedup();
}

pub(super) fn valid_contract_names(
    proof: &crate::ProofContract,
    policy: &crate::PolicyContract,
) -> bool {
    proof
        .requires
        .iter()
        .chain(&proof.provides)
        .chain(&proof.invalidates)
        .chain(&policy.requires)
        .chain(&policy.adds)
        .all(|name| !name.is_empty())
}

pub(crate) fn valid_port_contract(port: &PortDescriptor) -> bool {
    let extent = &port.extent;
    if extent.maximum_shape.len() != usize::from(extent.rank)
        || extent.max_elements == 0
        || extent.maximum_shape.contains(&0)
    {
        return false;
    }
    let shape_product = extent
        .maximum_shape
        .iter()
        .try_fold(1u64, |product, size| product.checked_mul(*size));
    if shape_product.is_none_or(|product| product > extent.max_elements) {
        return false;
    }
    if port.lease.access == crate::LeaseAccess::ExclusiveWrite
        && port.lease.lifetime == crate::LeaseLifetime::Session
    {
        return false;
    }
    valid_contract_names(&port.proof, &port.policy)
        && !port.domain.root.is_empty()
        && !port.domain.view.is_empty()
}

pub(crate) fn valid_state_contract(state: &StateContract) -> bool {
    match state.scope {
        StateScope::Stateless => {
            state.max_bytes == 0
                && state.checkpoint.mode == crate::CheckpointMode::Disabled
                && state.checkpoint.max_snapshot_bytes == 0
                && state.checkpoint.max_interval_invocations == 0
        }
        StateScope::Invocation => {
            state.max_bytes > 0
                && state.checkpoint.mode == crate::CheckpointMode::Disabled
                && state.checkpoint.max_snapshot_bytes == 0
                && state.checkpoint.max_interval_invocations == 0
        }
        StateScope::Session => {
            state.max_bytes > 0
                && match state.checkpoint.mode {
                    crate::CheckpointMode::Disabled => {
                        state.checkpoint.max_snapshot_bytes == 0
                            && state.checkpoint.max_interval_invocations == 0
                    }
                    crate::CheckpointMode::Optional | crate::CheckpointMode::Required => {
                        state.checkpoint.max_snapshot_bytes > 0
                            && state.checkpoint.max_snapshot_bytes <= state.max_bytes
                            && state.checkpoint.max_interval_invocations > 0
                    }
                }
        }
        StateScope::Durable => {
            state.max_bytes > 0
                && state.checkpoint.mode == crate::CheckpointMode::Required
                && state.checkpoint.max_snapshot_bytes > 0
                && state.checkpoint.max_snapshot_bytes <= state.max_bytes
                && state.checkpoint.max_interval_invocations > 0
        }
    }
}

pub(super) fn port_contract_satisfies(output: &PortDescriptor, input: &PortDescriptor) -> bool {
    output.semantic_type == input.semantic_type
        && output.domain == input.domain
        && (!output.optional || input.optional)
        && output.max_bytes <= input.max_bytes
        && output.extent.rank == input.extent.rank
        && output.extent.max_elements <= input.extent.max_elements
        && output
            .extent
            .maximum_shape
            .iter()
            .zip(&input.extent.maximum_shape)
            .all(|(actual, maximum)| actual <= maximum)
        && (!output.extent.ragged || input.extent.ragged)
        && (!output.extent.sparse || input.extent.sparse)
        && input
            .proof
            .requires
            .iter()
            .all(|required| output.proof.provides.contains(required))
        && input
            .policy
            .requires
            .iter()
            .all(|required| output.policy.adds.contains(required))
        && output.fidelity.maximum_loss <= input.fidelity.maximum_loss
        && output.fidelity.minimum_input >= input.fidelity.minimum_input
        && output.lease == input.lease
}

pub(crate) fn compiled_port_contract_satisfies(
    output: &CompiledPortContract,
    input: &CompiledPortContract,
) -> bool {
    output.layout == input.layout
        && output.semantic_type == input.semantic_type
        && output.domain == input.domain
        && (!output.optional || input.optional)
        && output.max_bytes <= input.max_bytes
        && output.extent.rank == input.extent.rank
        && output.extent.max_elements <= input.extent.max_elements
        && output
            .extent
            .maximum_shape
            .iter()
            .zip(&input.extent.maximum_shape)
            .all(|(actual, maximum)| actual <= maximum)
        && (!output.extent.ragged || input.extent.ragged)
        && (!output.extent.sparse || input.extent.sparse)
        && input
            .proof
            .requires
            .iter()
            .all(|required| output.proof.provides.contains(required))
        && input
            .policy
            .requires
            .iter()
            .all(|required| output.policy.adds.contains(required))
        && output.fidelity.maximum_loss <= input.fidelity.maximum_loss
        && output.fidelity.minimum_input >= input.fidelity.minimum_input
        && output.lease == input.lease
}

pub(super) fn select_layout(port: &PortDescriptor, kernel_layouts: &[Layout]) -> Layout {
    port.layouts
        .iter()
        .filter(|layout| kernel_layouts.contains(layout))
        .copied()
        .min()
        .expect("kernel compatibility was checked")
}

pub(super) fn compiled_port_contract(
    port: &PortDescriptor,
    layout: Layout,
) -> CompiledPortContract {
    CompiledPortContract {
        name: port.name.clone(),
        semantic_type: port.semantic_type.clone(),
        optional: port.optional,
        layout,
        max_bytes: port.max_bytes,
        domain: port.domain.clone(),
        proof: port.proof.clone(),
        policy: port.policy.clone(),
        fidelity: port.fidelity.clone(),
        extent: port.extent.clone(),
        lease: port.lease.clone(),
    }
}

pub(super) fn conversion_port_contract(
    port: &PortDescriptor,
    layout: Layout,
    name: &str,
    max_bytes: u64,
) -> CompiledPortContract {
    let mut contract = compiled_port_contract(port, layout);
    contract.name = name.to_string();
    contract.optional = false;
    contract.max_bytes = max_bytes;
    contract
}

pub(super) fn compiled_port_matches(
    compiled: &CompiledPortContract,
    descriptor: &PortDescriptor,
) -> bool {
    compiled.name == descriptor.name
        && compiled.semantic_type == descriptor.semantic_type
        && compiled.optional == descriptor.optional
        && descriptor.layouts.contains(&compiled.layout)
        && compiled.max_bytes == descriptor.max_bytes
        && compiled.domain == descriptor.domain
        && compiled.proof == descriptor.proof
        && compiled.policy == descriptor.policy
        && compiled.fidelity == descriptor.fidelity
        && compiled.extent == descriptor.extent
        && compiled.lease == descriptor.lease
}

pub(super) fn conversion_contracts_match(
    input: &CompiledPortContract,
    output: &CompiledPortContract,
    conversion: &crate::LayoutConversion,
) -> bool {
    input.name == "input"
        && output.name == "output"
        && !input.optional
        && !output.optional
        && input.semantic_type == conversion.semantic_type
        && output.semantic_type == conversion.semantic_type
        && input.layout == conversion.from
        && output.layout == conversion.to
        && input.max_bytes <= conversion.max_input_bytes
        && output.max_bytes == conversion.max_output_bytes
        && input.domain == output.domain
        && input.proof == output.proof
        && input.policy == output.policy
        && input.fidelity == output.fidelity
        && input.extent == output.extent
        && input.lease == output.lease
}

pub(super) fn descriptor_layouts_compatible(
    descriptor: &NodeDescriptor,
    kernel: &KernelDescriptor,
) -> bool {
    descriptor.inputs.iter().all(|port| {
        port.layouts
            .iter()
            .any(|layout| kernel.input_layouts.contains(layout))
    }) && descriptor.outputs.iter().all(|port| {
        port.layouts
            .iter()
            .any(|layout| kernel.output_layouts.contains(layout))
    })
}

pub(super) fn failure_domain_union<'a>(
    descriptors: impl IntoIterator<Item = &'a NodeDescriptor>,
) -> Vec<String> {
    let mut domains = descriptors
        .into_iter()
        .flat_map(|descriptor| descriptor.failure.domains.iter().cloned())
        .collect::<Vec<_>>();
    domains.sort_unstable();
    domains.dedup();
    domains
}

pub(super) fn fused_layouts_compatible(
    first: &NodeDescriptor,
    last: &NodeDescriptor,
    kernel: &KernelDescriptor,
) -> bool {
    first.inputs.iter().all(|port| {
        port.layouts
            .iter()
            .any(|layout| kernel.input_layouts.contains(layout))
    }) && last.outputs.iter().all(|port| {
        port.layouts
            .iter()
            .any(|layout| kernel.output_layouts.contains(layout))
    })
}
