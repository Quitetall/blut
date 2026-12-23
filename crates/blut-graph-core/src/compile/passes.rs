// SPDX-License-Identifier: AGPL-3.0-or-later
//! Semantic passes over the validated graph: topological order and proof,
//! policy and fidelity propagation.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

use super::error::CompileError;
use super::lower::spend;
use crate::model::{Edge, Graph, NodeDescriptor, NodeId};

pub(super) fn topological_order(graph: &Graph) -> Result<Vec<NodeId>, CompileError> {
    let mut indegree: BTreeMap<NodeId, usize> =
        graph.nodes.iter().map(|node| (node.id, 0)).collect();
    let mut outgoing: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for Edge { from, to } in &graph.edges {
        if !indegree.contains_key(&from.node) || !indegree.contains_key(&to.node) {
            return Err(CompileError::UnknownNode(
                if !indegree.contains_key(&from.node) {
                    from.node
                } else {
                    to.node
                },
            ));
        }
        *indegree.get_mut(&to.node).expect("checked") += 1;
        outgoing.entry(from.node).or_default().push(to.node);
    }
    for values in outgoing.values_mut() {
        values.sort();
    }
    let mut ready: BTreeSet<NodeId> = indegree
        .iter()
        .filter_map(|(id, count)| (*count == 0).then_some(*id))
        .collect();
    let mut result = Vec::with_capacity(indegree.len());
    while let Some(id) = ready.pop_first() {
        result.push(id);
        if let Some(next) = outgoing.get(&id) {
            for target in next {
                let degree = indegree.get_mut(target).expect("edge target checked");
                *degree -= 1;
                if *degree == 0 {
                    ready.insert(*target);
                }
            }
        }
    }
    if result.len() != indegree.len() {
        return Err(CompileError::Cycle);
    }
    Ok(result)
}

/// What the semantic pass knows about the values at one point in the graph.
#[derive(Clone)]
struct State {
    proofs: BTreeSet<String>,
    policy: BTreeSet<String>,
    fidelity: u16,
}

impl State {
    /// Fold in another value reaching the same node: a proof holds only if
    /// every value carries it, a policy label on any value applies, and the
    /// weakest fidelity wins.
    fn meet(&mut self, other: &State) {
        self.meet_feedback(other);
        self.policy.extend(other.policy.iter().cloned());
    }

    /// Fold in a value that arrives over a feedback edge. Its proofs and
    /// fidelity count exactly as an edge's do. Its policy labels are left
    /// out: a label only makes `policy.requires` easier to meet, so leaving it
    /// out is the stricter choice, and the plan's propagated policy (the union
    /// over terminals) already holds every label the feedback source holds,
    /// because that source reaches a terminal along edges.
    fn meet_feedback(&mut self, other: &State) {
        self.proofs.retain(|proof| other.proofs.contains(proof));
        self.fidelity = self.fidelity.min(other.fidelity);
    }

    /// The state of a node's outputs given the state of its inputs.
    fn transfer(&self, descriptor: &NodeDescriptor) -> State {
        let mut state = self.clone();
        state.fidelity = state
            .fidelity
            .saturating_sub(descriptor.fidelity.maximum_loss);
        for invalidated in &descriptor.proof.invalidates {
            state.proofs.remove(invalidated);
        }
        state
            .proofs
            .extend(descriptor.proof.provides.iter().cloned());
        state.policy.extend(descriptor.policy.adds.iter().cloned());
        state
    }
}

/// Where the values reaching each node come from.
struct Sources {
    /// Edge predecessors, which carry proofs, policy and fidelity.
    edges: BTreeMap<NodeId, Vec<NodeId>>,
    /// Feedback predecessors, which carry proofs and fidelity
    /// ([`State::meet_feedback`]).
    feedback: BTreeMap<NodeId, Vec<NodeId>>,
    /// Nodes that also receive the graph's own contract (`initial`): those
    /// with no edge predecessor, which originate values; those with an input
    /// bound at invocation, which receive a value from outside the graph; and
    /// those fed by a feedback edge with an initial value, which they receive
    /// until the delay fills. A value no node produced carries only what the
    /// graph's contract says.
    from_initial: BTreeSet<NodeId>,
}

pub(super) fn propagate_contracts(
    graph: &Graph,
    order: &[NodeId],
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    work: &mut usize,
) -> Result<(Vec<String>, Vec<String>, u16), CompileError> {
    let initial = State {
        proofs: graph.required_proofs.iter().cloned().collect(),
        policy: graph.policy.iter().cloned().collect(),
        fidelity: u16::MAX,
    };
    let mut sources = Sources {
        edges: BTreeMap::new(),
        feedback: BTreeMap::new(),
        from_initial: BTreeSet::new(),
    };
    let mut has_successor = BTreeSet::new();
    let mut connected_outputs = BTreeSet::new();
    for edge in &graph.edges {
        sources
            .edges
            .entry(edge.to.node)
            .or_default()
            .push(edge.from.node);
        has_successor.insert(edge.from.node);
        connected_outputs.insert((edge.from.node, edge.from.port.as_str()));
    }
    // Nodes that feed themselves: a component of one node is a cycle only
    // then.
    let mut self_fed = BTreeSet::new();
    for edge in &graph.feedback {
        spend(work, 1);
        sources
            .feedback
            .entry(edge.to.node)
            .or_default()
            .push(edge.from.node);
        if edge.from.node == edge.to.node {
            self_fed.insert(edge.to.node);
        }
    }
    for values in sources
        .edges
        .values_mut()
        .chain(sources.feedback.values_mut())
    {
        values.sort_unstable();
        values.dedup();
    }
    sources.from_initial = order
        .iter()
        .copied()
        .filter(|id| !sources.edges.contains_key(id))
        .chain(graph.invocation_inputs.iter().map(|port| port.node))
        .chain(
            graph
                .feedback
                .iter()
                .filter(|edge| !matches!(edge.delay.initial, crate::DelayInitial::Absent))
                .map(|edge| edge.to.node),
        )
        .collect();

    // Input and output states of every node. A component of the graph whose
    // arcs are edges and feedback edges is solved as a unit, in topological
    // order of the components; edges alone are acyclic, so only feedback
    // closes a component.
    let mut inputs: BTreeMap<NodeId, State> = BTreeMap::new();
    let mut outputs: BTreeMap<NodeId, State> = BTreeMap::new();
    for component in components(graph, order) {
        let cyclic = component.len() > 1 || self_fed.contains(&component[0]);
        if cyclic {
            solve_cycle(
                &component,
                &sources,
                &initial,
                descriptors,
                &mut inputs,
                &mut outputs,
            );
            continue;
        }
        let id = component[0];
        let mut incoming = sources
            .edges
            .get(&id)
            .into_iter()
            .flatten()
            .map(|predecessor| &outputs[predecessor])
            .chain(sources.from_initial.contains(&id).then_some(&initial));
        let mut state = incoming
            .next()
            .expect("a node has an edge predecessor or starts from the graph contract")
            .clone();
        for other in incoming {
            state.meet(other);
        }
        for predecessor in sources.feedback.get(&id).into_iter().flatten() {
            state.meet_feedback(&outputs[predecessor]);
        }
        outputs.insert(id, state.transfer(descriptors[&id]));
        inputs.insert(id, state);
    }

    for id in order {
        let descriptor = descriptors[id];
        let state = &inputs[id];
        for required in &descriptor.proof.requires {
            if !state.proofs.contains(required) {
                return Err(CompileError::ProofMissing(*id, required.clone()));
            }
        }
        for required in &descriptor.policy.requires {
            if !state.policy.contains(required) {
                return Err(CompileError::PolicyMissing(*id, required.clone()));
            }
        }
        if state.fidelity < descriptor.fidelity.minimum_input {
            return Err(CompileError::FidelityInsufficient(*id));
        }
    }
    // The plan's contract is what holds of every value it returns: a node's
    // output not bound by an edge is returned to the caller, whether or not
    // its other outputs feed further nodes. Nodes with no edge successor are
    // joined as before, outputs or not.
    let mut terminals = order.iter().filter(|id| {
        !has_successor.contains(id)
            || descriptors[*id]
                .outputs
                .iter()
                .any(|port| !connected_outputs.contains(&(**id, port.name.as_str())))
    });
    let first = *terminals.next().expect("non-empty graph has a terminal");
    let mut result = outputs[&first].clone();
    for terminal in terminals {
        result.meet(&outputs[terminal]);
    }
    if result.fidelity < graph.minimum_fidelity {
        return Err(CompileError::FidelityInsufficient(
            *order.last().expect("non-empty graph"),
        ));
    }
    Ok((
        result.proofs.into_iter().collect(),
        result.policy.into_iter().collect(),
        result.fidelity,
    ))
}

/// Strongly connected components of the graph whose arcs are its edges and its
/// feedback edges, in topological order of the condensation, each listed in
/// `order`. Tarjan's algorithm, iterative so that graph depth cannot exhaust
/// the stack.
fn components(graph: &Graph, order: &[NodeId]) -> Vec<Vec<NodeId>> {
    const UNVISITED: usize = usize::MAX;
    let position: BTreeMap<NodeId, usize> = order
        .iter()
        .enumerate()
        .map(|(index, id)| (*id, index))
        .collect();
    let mut successors = alloc::vec![Vec::new(); order.len()];
    for (from, to) in graph
        .edges
        .iter()
        .map(|edge| (&edge.from, &edge.to))
        .chain(graph.feedback.iter().map(|edge| (&edge.from, &edge.to)))
    {
        successors[position[&from.node]].push(position[&to.node]);
    }
    for list in &mut successors {
        list.sort_unstable();
        list.dedup();
    }
    let mut index = alloc::vec![UNVISITED; order.len()];
    let mut lowlink = alloc::vec![0usize; order.len()];
    let mut on_stack = alloc::vec![false; order.len()];
    let mut stack = Vec::new();
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let mut next_index = 0usize;
    let mut components = Vec::new();
    for root in 0..order.len() {
        if index[root] != UNVISITED {
            continue;
        }
        index[root] = next_index;
        lowlink[root] = next_index;
        next_index += 1;
        stack.push(root);
        on_stack[root] = true;
        frames.push((root, 0));
        while let Some(frame) = frames.last_mut() {
            let node = frame.0;
            if let Some(&next) = successors[node].get(frame.1) {
                frame.1 += 1;
                if index[next] == UNVISITED {
                    index[next] = next_index;
                    lowlink[next] = next_index;
                    next_index += 1;
                    stack.push(next);
                    on_stack[next] = true;
                    frames.push((next, 0));
                } else if on_stack[next] {
                    lowlink[node] = lowlink[node].min(index[next]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                lowlink[parent] = lowlink[parent].min(lowlink[node]);
            }
            if lowlink[node] == index[node] {
                let mut component = Vec::new();
                loop {
                    let member = stack.pop().expect("tarjan stack holds the component");
                    on_stack[member] = false;
                    component.push(member);
                    if member == node {
                        break;
                    }
                }
                component.sort_unstable();
                components.push(component.into_iter().map(|at| order[at]).collect());
            }
        }
    }
    // Tarjan emits a component only after every component it reaches.
    components.reverse();
    components
}

/// Solve one cyclic component exactly: the greatest fixed point of the meet
/// over edges, feedback edges and the graph contract, given the final states
/// of everything upstream. `component` is listed in topological `order`.
fn solve_cycle(
    component: &[NodeId],
    sources: &Sources,
    initial: &State,
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    inputs: &mut BTreeMap<NodeId, State>,
    outputs: &mut BTreeMap<NodeId, State>,
) {
    let members: BTreeSet<NodeId> = component.iter().copied().collect();
    let edge_sources = |id: &NodeId| sources.edges.get(id).into_iter().flatten();
    let feedback_sources = |id: &NodeId| sources.feedback.get(id).into_iter().flatten();

    // Policy flows along edges only, and edges are acyclic, so one pass in
    // topological order is exact.
    let mut policy_out: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
    let mut policy_in: BTreeMap<NodeId, BTreeSet<String>> = BTreeMap::new();
    for id in component {
        let mut policy = BTreeSet::new();
        for predecessor in edge_sources(id) {
            policy.extend(
                policy_out
                    .get(predecessor)
                    .unwrap_or_else(|| &outputs[predecessor].policy)
                    .iter()
                    .cloned(),
            );
        }
        if sources.from_initial.contains(id) {
            policy.extend(initial.policy.iter().cloned());
        }
        let mut out = policy.clone();
        out.extend(descriptors[id].policy.adds.iter().cloned());
        policy_out.insert(*id, out);
        policy_in.insert(*id, policy);
    }

    // What reaches each member from outside the component. `None` proofs is
    // the top of the lattice: nothing from outside constrains that member.
    let mut outside_proofs: BTreeMap<NodeId, Option<BTreeSet<String>>> = BTreeMap::new();
    let mut outside_fidelity = u16::MAX;
    for id in component {
        let mut proofs: Option<BTreeSet<String>> = None;
        let external = edge_sources(id)
            .chain(feedback_sources(id))
            .filter(|predecessor| !members.contains(*predecessor))
            .map(|predecessor| &outputs[predecessor])
            .chain(sources.from_initial.contains(id).then_some(initial));
        for state in external {
            proofs = Some(match proofs {
                None => state.proofs.clone(),
                Some(mut held) => {
                    held.retain(|proof| state.proofs.contains(proof));
                    held
                }
            });
            outside_fidelity = outside_fidelity.min(state.fidelity);
        }
        outside_proofs.insert(*id, proofs);
    }

    // Fidelity. Every member lies on a cycle through every other, so with no
    // loss inside, every member sees the weakest fidelity entering the
    // component; with any loss inside, that loss repeats on every trip round
    // the cycle and the only fixed point is zero.
    let lossy = component
        .iter()
        .any(|id| descriptors[id].fidelity.maximum_loss > 0);
    let fidelity = if lossy { 0 } else { outside_fidelity };

    // Proofs, one name at a time: a name is missing at a member's input if it
    // is missing from what reaches it from outside, or missing at the output
    // of a member feeding it. It is missing at an output unless the member
    // provides it, if it was missing at the input or the member invalidates
    // it. The least set closed under those rules is exact.
    let mut internal_successors: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for id in component {
        for predecessor in edge_sources(id).chain(feedback_sources(id)) {
            if members.contains(predecessor) {
                internal_successors
                    .entry(*predecessor)
                    .or_default()
                    .push(*id);
            }
        }
    }
    let mut names: BTreeSet<&String> = BTreeSet::new();
    for id in component {
        names.extend(outside_proofs[id].iter().flatten());
        names.extend(descriptors[id].proof.provides.iter());
    }
    let mut proofs_in: BTreeMap<NodeId, BTreeSet<String>> =
        component.iter().map(|id| (*id, BTreeSet::new())).collect();
    for name in names {
        let provides = |id: &NodeId| descriptors[id].proof.provides.contains(name);
        let mut missing_in: BTreeSet<NodeId> = component
            .iter()
            .copied()
            .filter(|id| {
                outside_proofs[id]
                    .as_ref()
                    .is_some_and(|held| !held.contains(name))
            })
            .collect();
        let mut missing_out: BTreeSet<NodeId> = component
            .iter()
            .copied()
            .filter(|id| {
                !provides(id)
                    && (missing_in.contains(id) || descriptors[id].proof.invalidates.contains(name))
            })
            .collect();
        let mut queue: Vec<NodeId> = missing_out.iter().copied().collect();
        while let Some(id) = queue.pop() {
            for successor in internal_successors.get(&id).into_iter().flatten() {
                if missing_in.insert(*successor)
                    && !provides(successor)
                    && missing_out.insert(*successor)
                {
                    queue.push(*successor);
                }
            }
        }
        for id in component {
            if !missing_in.contains(id) {
                proofs_in
                    .get_mut(id)
                    .expect("every member has an entry")
                    .insert(name.clone());
            }
        }
    }

    for id in component {
        let state = State {
            proofs: proofs_in.remove(id).expect("every member has an entry"),
            policy: policy_in.remove(id).expect("every member has an entry"),
            fidelity,
        };
        outputs.insert(*id, state.transfer(descriptors[id]));
        inputs.insert(*id, state);
    }
}

#[cfg(test)]
mod tests {
    use alloc::collections::BTreeMap;
    use alloc::string::{String, ToString};
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::compile::test_support::{NoTransactions, SemanticKernels, fixture};
    use crate::compile::{CompileError, Compiler, KernelRegistry};
    use crate::model::{Edge, ExecutionRealm, Graph, NodeId, PortDescriptor, PortRef};

    fn descriptor<'a>(
        registry: &'a mut KernelRegistry,
        name: &str,
    ) -> &'a mut crate::model::NodeDescriptor {
        registry
            .descriptors
            .get_mut(&(name.to_string(), 1))
            .unwrap()
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn a_node_with_edge_and_invocation_inputs_meets_the_graph_contract() {
        let (mut registry, mut graph) = fixture(false);
        let process = descriptor(&mut registry, "process");
        process
            .inputs
            .push(PortDescriptor::opaque("aux", "sample.block", 64));
        graph.invocation_inputs = vec![PortRef {
            node: NodeId(1),
            port: "aux".to_string(),
        }];
        // `aux` brings a value from outside the graph, which carries only the
        // graph's contract (no proofs here); the edge from `source` vouches
        // for its own value, not for that one.
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(
            plan.propagated_proofs,
            strings(&["process.verified", "sink.verified"])
        );

        descriptor(&mut registry, "process")
            .proof
            .requires
            .push("source.verified".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(
                NodeId(1),
                "source.verified".to_string()
            ))
        );
        graph.required_proofs = strings(&["source.verified"]);
        assert!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .is_ok()
        );
    }

    /// Feed `from`'s output back into a new optional `history` input of the
    /// node `to` (of descriptor `to_type`), one invocation later.
    fn feed_back(
        registry: &mut KernelRegistry,
        graph: &mut Graph,
        from: NodeId,
        to: NodeId,
        to_type: &str,
    ) {
        let mut history = PortDescriptor::opaque("history", "sample.block", 64);
        history.optional = true;
        descriptor(registry, to_type).inputs.push(history);
        graph.feedback.push(crate::FeedbackEdge {
            from: PortRef {
                node: from,
                port: "out".into(),
            },
            to: PortRef {
                node: to,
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
    }

    #[test]
    fn lossless_feedback_keeps_proofs_and_fidelity() {
        let (mut registry, mut graph) = fixture(false);
        feed_back(&mut registry, &mut graph, NodeId(1), NodeId(0), "source");
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.resulting_fidelity, u16::MAX);
        assert_eq!(
            plan.propagated_proofs,
            strings(&["process.verified", "sink.verified", "source.verified"])
        );
    }

    #[test]
    fn feedback_cannot_launder_an_invalidated_proof_into_its_consumer() {
        let (mut registry, mut graph) = fixture(false);
        feed_back(&mut registry, &mut graph, NodeId(1), NodeId(0), "source");
        graph.required_proofs = strings(&["clean"]);
        descriptor(&mut registry, "source")
            .proof
            .requires
            .push("clean".to_string());
        descriptor(&mut registry, "process")
            .proof
            .invalidates
            .push("clean".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(NodeId(0), "clean".to_string()))
        );
    }

    #[test]
    fn feedback_cannot_launder_an_invalidated_proof_downstream() {
        let (mut registry, mut graph) = fixture(false);
        // process <- sink: process mixes its fresh input with sink's last
        // output, so what process hands sink is no longer verified.
        feed_back(&mut registry, &mut graph, NodeId(2), NodeId(1), "process");
        let sink = descriptor(&mut registry, "sink");
        sink.proof.requires.push("source.verified".to_string());
        sink.proof.invalidates.push("source.verified".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(
                NodeId(2),
                "source.verified".to_string()
            ))
        );
    }

    #[test]
    fn feedback_cannot_launder_lost_fidelity() {
        let (mut registry, mut graph) = fixture(false);
        feed_back(&mut registry, &mut graph, NodeId(1), NodeId(0), "source");
        graph.minimum_fidelity = 0;
        descriptor(&mut registry, "process").fidelity.maximum_loss = 40_000;
        // Every trip round the loop loses again, so the only bound that holds
        // for every invocation is zero.
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.resulting_fidelity, 0);

        descriptor(&mut registry, "source").fidelity.minimum_input = 60_000;
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::FidelityInsufficient(NodeId(0)))
        );
    }

    /// `source -> process -> sink` along edges and `sink.out` fed back into
    /// `process.history` under `initial`. `source` and `sink` provide "fresh"
    /// on every value they produce, and `sink.out` adds the label "cleared".
    fn fresh_loop(initial: crate::DelayInitial) -> (KernelRegistry, Graph) {
        let (mut registry, mut graph) = fixture(false);
        feed_back(&mut registry, &mut graph, NodeId(2), NodeId(1), "process");
        graph.feedback[0].delay.initial = initial;
        for name in ["source", "sink"] {
            let produced = descriptor(&mut registry, name);
            produced.proof.provides.push("fresh".to_string());
            produced.outputs[0].proof.provides.push("fresh".to_string());
        }
        descriptor(&mut registry, "sink").outputs[0]
            .policy
            .adds
            .push("cleared".to_string());
        (registry, graph)
    }

    /// The initial values a feedback edge can deliver before its delay fills:
    /// values no node produced.
    const PRESET_INITIAL: [crate::DelayInitial; 2] = [
        crate::DelayInitial::Zeroed,
        crate::DelayInitial::ContentId([7; 32]),
    ];

    #[test]
    fn a_feedback_initial_value_is_authorized_like_an_invocation_input() {
        type Require = fn(&mut PortDescriptor);
        type Grant = fn(&mut Graph);
        let cases: [(Require, Grant); 2] = [
            (
                |port| port.proof.requires.push("fresh".to_string()),
                |graph| graph.required_proofs = strings(&["fresh"]),
            ),
            (
                |port| port.policy.requires.push("cleared".to_string()),
                |graph| graph.policy = strings(&["cleared"]),
            ),
        ];
        for (require, grant) in cases {
            for initial in PRESET_INITIAL {
                let (mut registry, mut graph) = fresh_loop(initial);
                require(&mut descriptor(&mut registry, "process").inputs[1]);
                // `sink.out` meets the requirement, but on the first invocation
                // `history` holds a value `sink` never produced.
                assert_eq!(
                    Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
                    Err(CompileError::InvalidFeedback(
                        NodeId(1),
                        "history".to_string()
                    ))
                );
                // Bound at invocation, the same port is refused the same way.
                let mut invoked = graph.clone();
                invoked.feedback.clear();
                invoked.invocation_inputs = vec![PortRef {
                    node: NodeId(1),
                    port: "history".to_string(),
                }];
                assert_eq!(
                    Compiler::new(&registry, ExecutionRealm::HostStream).compile(&invoked),
                    Err(CompileError::InvocationContractMismatch(
                        NodeId(1),
                        "history".to_string()
                    ))
                );
                // A graph contract that grants it authorizes both.
                grant(&mut graph);
                grant(&mut invoked);
                for granted in [&graph, &invoked] {
                    assert!(
                        Compiler::new(&registry, ExecutionRealm::HostStream)
                            .compile(granted)
                            .is_ok()
                    );
                }
            }
            // With no initial value nothing arrives before the delay fills, so
            // only `sink.out` reaches `history`.
            let (mut registry, graph) = fresh_loop(crate::DelayInitial::Absent);
            require(&mut descriptor(&mut registry, "process").inputs[1]);
            assert!(
                Compiler::new(&registry, ExecutionRealm::HostStream)
                    .compile(&graph)
                    .is_ok()
            );
        }
    }

    #[test]
    fn a_feedback_initial_value_carries_only_the_graph_contract() {
        for initial in PRESET_INITIAL {
            let (mut registry, mut graph) = fresh_loop(initial);
            descriptor(&mut registry, "process")
                .proof
                .requires
                .push("fresh".to_string());
            // `source` and `sink` both produce "fresh" values, but the value
            // `history` holds on the first invocation is neither.
            assert_eq!(
                Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
                Err(CompileError::ProofMissing(NodeId(1), "fresh".to_string()))
            );
            graph.required_proofs = strings(&["fresh"]);
            assert!(
                Compiler::new(&registry, ExecutionRealm::HostStream)
                    .compile(&graph)
                    .is_ok()
            );
        }
        let (mut registry, graph) = fresh_loop(crate::DelayInitial::Absent);
        descriptor(&mut registry, "process")
            .proof
            .requires
            .push("fresh".to_string());
        assert!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .is_ok()
        );
    }

    #[test]
    fn every_terminal_output_joins_the_propagated_contract() {
        let (mut registry, graph) = fixture(false);
        descriptor(&mut registry, "process")
            .outputs
            .push(PortDescriptor::opaque("aux", "sample.block", 64));
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        // `process.aux` is returned to the caller beside `sink.out`, and it
        // never passed through `sink`.
        let step = plan
            .nodes
            .iter()
            .find(|step| step.semantic_nodes.last() == Some(&NodeId(1)))
            .unwrap();
        let aux = step.output_ports.iter().position(|port| port == "aux");
        assert_eq!(
            aux.map(|index| step.output_bindings[index]),
            Some(crate::OutputBinding::Terminal)
        );
        let result = crate::PlanExecutor::new(&mut SemanticKernels, &mut NoTransactions)
            .execute(&plan, [4; 32], BTreeMap::new())
            .unwrap();
        assert!(result.terminal_values.contains_key(&NodeId(1)));
        assert!(result.terminal_values.contains_key(&NodeId(2)));
        assert_eq!(
            plan.propagated_proofs,
            strings(&["process.verified", "source.verified"])
        );
    }

    #[test]
    fn rejects_cycle_before_lowering() {
        let (registry, mut graph) = fixture(false);
        graph.edges.push(Edge {
            from: PortRef {
                node: NodeId(2),
                port: "out".to_string(),
            },
            to: PortRef {
                node: NodeId(1),
                port: "in".to_string(),
            },
        });
        let error = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap_err();
        assert!(matches!(
            error,
            CompileError::DuplicateInput(..) | CompileError::Cycle
        ));
    }

    fn fanout_graph(graph: &mut Graph) {
        graph.edges.retain(|edge| edge.from.node == NodeId(0));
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
    }

    #[test]
    fn proofs_do_not_leak_between_parallel_branches() {
        let (mut registry, mut graph) = fixture(false);
        fanout_graph(&mut graph);
        registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap()
            .proof
            .provides
            .push("branch-only".to_string());
        registry
            .descriptors
            .get_mut(&("sink".to_string(), 1))
            .unwrap()
            .proof
            .requires
            .push("branch-only".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(
                NodeId(2),
                "branch-only".to_string()
            ))
        );
    }

    #[test]
    fn invalidated_proof_cannot_satisfy_a_downstream_requirement() {
        let (mut registry, graph) = fixture(false);
        registry
            .descriptors
            .get_mut(&("source".to_string(), 1))
            .unwrap()
            .proof
            .provides
            .push("calibrated".to_string());
        registry
            .descriptors
            .get_mut(&("process".to_string(), 1))
            .unwrap()
            .proof
            .invalidates
            .push("calibrated".to_string());
        registry
            .descriptors
            .get_mut(&("sink".to_string(), 1))
            .unwrap()
            .proof
            .requires
            .push("calibrated".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(
                NodeId(2),
                "calibrated".to_string()
            ))
        );
    }

    #[test]
    fn parallel_fidelity_uses_the_worst_branch_not_the_sum() {
        let (mut registry, mut graph) = fixture(false);
        fanout_graph(&mut graph);
        for name in ["process", "sink"] {
            registry
                .descriptors
                .get_mut(&(name.to_string(), 1))
                .unwrap()
                .fidelity
                .maximum_loss = 100;
        }
        graph.minimum_fidelity = u16::MAX - 100;
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        assert_eq!(plan.resulting_fidelity, u16::MAX - 100);
    }
}
