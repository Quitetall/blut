// SPDX-License-Identifier: AGPL-3.0-or-later
//! Predicates over port, state, layout and failure contracts, and the compiled
//! port contracts built from them.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::model::{
    CompiledPortContract, FidelityContract, Graph, KernelDescriptor, Layout, NodeDescriptor,
    PolicyContract, PortDescriptor, ProofContract, StateContract, StateScope,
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

/// What a value reaching an input port is known to carry: the proofs and policy
/// labels it holds and the fidelity contract it was produced under.
///
/// An edge-bound port receives its producer's declared contract
/// ([`ProvidedContract::port`]); an invocation-bound port, and a feedback
/// edge's port while the edge still delivers its initial value, receive a value
/// no node produced, which carries exactly what the graph's own contract says
/// ([`ProvidedContract::invocation`]). All are judged by one predicate,
/// [`contract_authorizes`], so the bindings cannot drift apart.
///
/// Both label lists are sorted ascending, which [`contract_authorizes`]
/// relies on to bisect them: a registered port's lists are normalized at
/// registration, a decoded plan's are refused unless strictly ascending
/// (`wire::valid_compiled_port`), and the graph's are sorted once per compile
/// ([`GraphContract`]).
struct ProvidedContract<'a> {
    proofs: &'a [String],
    policy: &'a [String],
    fidelity: &'a FidelityContract,
}

/// The graph's own contract, its labels sorted: what every value no node
/// produced is assumed to carry ([`ProvidedContract::invocation`]). The graph
/// lists its labels in any order; sorting them once per compile, under
/// `CompileLimits::max_contract_labels`, lets each invocation-bound port and
/// each feedback initial value be judged by bisection.
pub(super) struct GraphContract {
    proofs: Vec<String>,
    policy: Vec<String>,
}

impl GraphContract {
    pub(super) fn new(graph: &Graph) -> Self {
        let sorted = |labels: &[String]| {
            let mut labels = labels.to_vec();
            labels.sort_unstable();
            labels.dedup();
            labels
        };
        Self {
            proofs: sorted(&graph.required_proofs),
            policy: sorted(&graph.policy),
        }
    }
}

/// The fidelity contract of a value bound at invocation. The graph declares no
/// fidelity for the values it receives, and the semantic pass starts them at
/// full fidelity (`u16::MAX`, nothing lost); this says the same thing in a
/// port's terms. A graph-level input fidelity, if one is ever added, belongs
/// here.
static INVOCATION_FIDELITY: FidelityContract = FidelityContract {
    minimum_input: u16::MAX,
    maximum_loss: 0,
};

impl<'a> ProvidedContract<'a> {
    /// The contract a producing port declares.
    fn port(
        proof: &'a ProofContract,
        policy: &'a PolicyContract,
        fidelity: &'a FidelityContract,
    ) -> Self {
        Self {
            proofs: &proof.provides,
            policy: &policy.adds,
            fidelity,
        }
    }

    /// The contract of a value no node produced (bound at invocation, or a
    /// feedback edge's initial value): the graph's required proofs and policy,
    /// which are what every such value is assumed to carry, and full fidelity.
    fn invocation(graph: &'a GraphContract) -> Self {
        Self {
            proofs: &graph.proofs,
            policy: &graph.policy,
            fidelity: &INVOCATION_FIDELITY,
        }
    }
}

/// Whether `label` is among `held`, which is sorted ascending
/// ([`ProvidedContract`]), found by bisection: a logarithm of `held` per label
/// where a scan cost one comparison per entry, so a port requiring many labels
/// of a producer providing many was quadratic to check, on decode before the
/// `PlanId` was compared. Bisection reports a label only where it compares
/// equal, so a list that is not sorted can make it refuse, never authorize.
/// Unit tests count each comparison (`crate::probe`).
fn holds(held: &[String], label: &str) -> bool {
    held.binary_search_by(|entry| {
        #[cfg(test)]
        crate::probe::compared();
        entry.as_str().cmp(label)
    })
    .is_ok()
}

/// The authorization half of an input port's contract: every proof and every
/// policy label the port requires is provided, and the provided fidelity
/// contract is no weaker than the one the port accepts. Every binding of an
/// input port, whether by edge, feedback edge or invocation, at compile time or
/// on decode, goes through this predicate.
fn contract_authorizes(
    provided: &ProvidedContract<'_>,
    proof: &ProofContract,
    policy: &PolicyContract,
    fidelity: &FidelityContract,
) -> bool {
    proof
        .requires
        .iter()
        .all(|required| holds(provided.proofs, required))
        && policy
            .requires
            .iter()
            .all(|required| holds(provided.policy, required))
        && provided.fidelity.maximum_loss <= fidelity.maximum_loss
        && provided.fidelity.minimum_input >= fidelity.minimum_input
}

/// Whether an input port's requirements are met by the graph's contract, for a
/// value no node produced: one bound at invocation, or the initial value a
/// feedback edge delivers before its delay fills. This is the authorization
/// half of [`port_contract_satisfies`], with the graph standing in for the
/// producer: the structural half (type, domain, extent, lease) has no producer
/// to compare against, because such a value is shaped by this port.
pub(super) fn invocation_contract_satisfies(graph: &GraphContract, input: &PortDescriptor) -> bool {
    contract_authorizes(
        &ProvidedContract::invocation(graph),
        &input.proof,
        &input.policy,
        &input.fidelity,
    )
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
        && contract_authorizes(
            &ProvidedContract::port(&output.proof, &output.policy, &output.fidelity),
            &input.proof,
            &input.policy,
            &input.fidelity,
        )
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
        && contract_authorizes(
            &ProvidedContract::port(&output.proof, &output.policy, &output.fidelity),
            &input.proof,
            &input.policy,
            &input.fidelity,
        )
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

#[cfg(test)]
mod tests {
    use alloc::string::{String, ToString};
    use alloc::vec;

    use super::{GraphContract, invocation_contract_satisfies, port_contract_satisfies};
    use crate::compile::test_support::fixture;
    use crate::model::{FidelityContract, PortDescriptor};

    fn names(name: &str) -> alloc::vec::Vec<String> {
        vec![name.to_string()]
    }

    /// Each of the proof, policy and fidelity clauses refuses on its own, and
    /// refuses an edge's producer and the graph contract of an invocation
    /// binding alike.
    #[test]
    fn edge_and_invocation_bindings_are_judged_by_one_predicate() {
        let mut input = PortDescriptor::opaque("in", "sample.block", 64);
        input.proof.requires = names("signed");
        input.policy.requires = names("phi-cleared");
        input.fidelity = FidelityContract {
            minimum_input: 100,
            maximum_loss: 10,
        };
        let mut output = PortDescriptor::opaque("out", "sample.block", 64);
        output.proof.provides = names("signed");
        output.policy.adds = names("phi-cleared");
        output.fidelity = input.fidelity.clone();
        let (_, mut graph) = fixture(false);
        graph.required_proofs = names("signed");
        graph.policy = names("phi-cleared");
        assert!(port_contract_satisfies(&output, &input));
        assert!(invocation_contract_satisfies(
            &GraphContract::new(&graph),
            &input
        ));

        let mut unproven = output.clone();
        unproven.proof.provides.clear();
        assert!(!port_contract_satisfies(&unproven, &input));
        let mut unproven_graph = graph.clone();
        unproven_graph.required_proofs.clear();
        assert!(!invocation_contract_satisfies(
            &GraphContract::new(&unproven_graph),
            &input
        ));

        let mut ungranted = output.clone();
        ungranted.policy.adds.clear();
        assert!(!port_contract_satisfies(&ungranted, &input));
        let mut ungranted_graph = graph.clone();
        ungranted_graph.policy.clear();
        assert!(!invocation_contract_satisfies(
            &GraphContract::new(&ungranted_graph),
            &input
        ));

        let mut lossier = output.clone();
        lossier.fidelity.maximum_loss = 11;
        assert!(!port_contract_satisfies(&lossier, &input));
        let mut weaker = output.clone();
        weaker.fidelity.minimum_input = 99;
        assert!(!port_contract_satisfies(&weaker, &input));
        // The graph declares no input fidelity: a value bound at invocation is
        // taken at full fidelity, as the semantic pass takes it, so the
        // strictest fidelity a port can ask for is met.
        input.fidelity = FidelityContract {
            minimum_input: u16::MAX,
            maximum_loss: 0,
        };
        assert!(invocation_contract_satisfies(
            &GraphContract::new(&graph),
            &input
        ));
    }

    /// A graph lists its contract's labels in any order, and repeats them if
    /// it likes; the labels are bisected, so they are sorted first.
    #[test]
    fn the_graph_contract_is_judged_in_any_order() {
        let labels = |names: &[&str]| names.iter().map(|name| name.to_string()).collect();
        let mut input = PortDescriptor::opaque("in", "sample.block", 64);
        input.proof.requires = labels(&["a", "m", "z"]);
        input.policy.requires = labels(&["b", "y"]);
        let (_, mut graph) = fixture(false);
        graph.required_proofs = labels(&["z", "m", "q", "m", "a"]);
        graph.policy = labels(&["y", "c", "b"]);
        assert!(invocation_contract_satisfies(
            &GraphContract::new(&graph),
            &input
        ));
        graph.required_proofs.retain(|label| label != "a");
        assert!(!invocation_contract_satisfies(
            &GraphContract::new(&graph),
            &input
        ));
    }
}
