// SPDX-License-Identifier: AGPL-3.0-or-later
//! Semantic passes over the validated graph: topological order and proof,
//! policy and fidelity propagation.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString};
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

/// Every label the semantic pass can meet, sorted: the graph contract's
/// required proofs and policy, and every proof and policy label the nodes'
/// descriptors require, provide, add or invalidate. A set of labels is a
/// bitset over this table ([`LabelSet`]), so the state at a node costs one
/// bit per distinct label however long the labels are, and each label's
/// bytes are held once, here, not copied into every node's state.
struct Labels<'a> {
    names: Vec<&'a str>,
}

impl<'a> Labels<'a> {
    fn new(graph: &'a Graph, descriptors: &BTreeMap<NodeId, &'a NodeDescriptor>) -> Self {
        let mut names: BTreeSet<&'a str> = graph
            .required_proofs
            .iter()
            .chain(&graph.policy)
            .map(String::as_str)
            .collect();
        for descriptor in descriptors.values() {
            names.extend(
                descriptor
                    .proof
                    .requires
                    .iter()
                    .chain(&descriptor.proof.provides)
                    .chain(&descriptor.proof.invalidates)
                    .chain(&descriptor.policy.requires)
                    .chain(&descriptor.policy.adds)
                    .map(String::as_str),
            );
        }
        Self {
            names: names.into_iter().collect(),
        }
    }

    /// The number of a label the table holds.
    fn index(&self, name: &str) -> usize {
        self.names
            .binary_search(&name)
            .expect("the table holds every label the pass meets")
    }

    fn empty(&self) -> LabelSet {
        LabelSet(alloc::vec![0; self.names.len().div_ceil(64)])
    }

    fn set<'n>(&self, names: impl IntoIterator<Item = &'n String>) -> LabelSet {
        let mut set = self.empty();
        for name in names {
            set.insert(self.index(name));
        }
        set
    }

    /// The labels of `set`, in sorted order.
    fn names(&self, set: &LabelSet) -> Vec<String> {
        set.iter()
            .map(|label| self.names[label].to_string())
            .collect()
    }
}

/// A set of labels of one [`Labels`] table, one bit per label.
#[derive(Clone)]
struct LabelSet(Vec<u64>);

impl LabelSet {
    fn contains(&self, label: usize) -> bool {
        self.0[label / 64] & (1 << (label % 64)) != 0
    }

    fn insert(&mut self, label: usize) {
        self.0[label / 64] |= 1 << (label % 64);
    }

    fn remove(&mut self, label: usize) {
        self.0[label / 64] &= !(1 << (label % 64));
    }

    fn union_with(&mut self, other: &Self) {
        for (word, other) in self.0.iter_mut().zip(&other.0) {
            *word |= other;
        }
    }

    fn intersect_with(&mut self, other: &Self) {
        for (word, other) in self.0.iter_mut().zip(&other.0) {
            *word &= other;
        }
    }

    /// The labels in the set, in ascending order.
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, word)| {
            (0..64)
                .filter(move |bit| word & (1 << bit) != 0)
                .map(move |bit| index * 64 + bit)
        })
    }
}

/// What the semantic pass knows about the values at one point in the graph.
#[derive(Clone)]
struct State {
    proofs: LabelSet,
    policy: LabelSet,
    fidelity: u16,
}

impl State {
    /// Fold in another value reaching the same node: a proof holds only if
    /// every value carries it, a policy label on any value applies, and the
    /// weakest fidelity wins.
    fn meet(&mut self, other: &State) {
        self.meet_feedback(other);
        self.policy.union_with(&other.policy);
    }

    /// Fold in a value that arrives over a feedback edge. Its proofs and
    /// fidelity count exactly as an edge's do. Its policy labels are left
    /// out: a label only makes `policy.requires` easier to meet, so leaving it
    /// out is the stricter choice, and the plan's propagated policy (the union
    /// over terminals) already holds every label the feedback source holds,
    /// because that source reaches a terminal along edges.
    fn meet_feedback(&mut self, other: &State) {
        self.proofs.intersect_with(&other.proofs);
        self.fidelity = self.fidelity.min(other.fidelity);
    }

    /// The state of a node's outputs given the state of its inputs.
    fn transfer(&self, descriptor: &NodeDescriptor, labels: &Labels<'_>) -> State {
        let mut state = self.clone();
        state.fidelity = state
            .fidelity
            .saturating_sub(descriptor.fidelity.maximum_loss);
        for invalidated in &descriptor.proof.invalidates {
            state.proofs.remove(labels.index(invalidated));
        }
        for provided in &descriptor.proof.provides {
            state.proofs.insert(labels.index(provided));
        }
        for added in &descriptor.policy.adds {
            state.policy.insert(labels.index(added));
        }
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

pub(super) fn propagate_contracts<'a>(
    graph: &'a Graph,
    order: &[NodeId],
    descriptors: &BTreeMap<NodeId, &'a NodeDescriptor>,
    work: &mut usize,
) -> Result<(Vec<String>, Vec<String>, u16), CompileError> {
    let labels = Labels::new(graph, descriptors);
    let initial = State {
        proofs: labels.set(&graph.required_proofs),
        policy: labels.set(&graph.policy),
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
                &labels,
                &mut inputs,
                &mut outputs,
                work,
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
        outputs.insert(id, state.transfer(descriptors[&id], &labels));
        inputs.insert(id, state);
    }

    for id in order {
        let descriptor = descriptors[id];
        let state = &inputs[id];
        for required in &descriptor.proof.requires {
            if !state.proofs.contains(labels.index(required)) {
                return Err(CompileError::ProofMissing(*id, required.clone()));
            }
        }
        for required in &descriptor.policy.requires {
            if !state.policy.contains(labels.index(required)) {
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
        labels.names(&result.proofs),
        labels.names(&result.policy),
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
#[allow(clippy::too_many_arguments)]
fn solve_cycle(
    component: &[NodeId],
    sources: &Sources,
    initial: &State,
    descriptors: &BTreeMap<NodeId, &NodeDescriptor>,
    labels: &Labels<'_>,
    inputs: &mut BTreeMap<NodeId, State>,
    outputs: &mut BTreeMap<NodeId, State>,
    work: &mut usize,
) {
    // Members are numbered by their place in `component`.
    let member: BTreeMap<NodeId, usize> = component
        .iter()
        .enumerate()
        .map(|(index, id)| (*id, index))
        .collect();
    let edge_sources = |id: &NodeId| sources.edges.get(id).into_iter().flatten();
    let feedback_sources = |id: &NodeId| sources.feedback.get(id).into_iter().flatten();

    // Policy flows along edges only, and edges are acyclic, so one pass in
    // topological order is exact.
    let mut policy_out: Vec<LabelSet> = Vec::with_capacity(component.len());
    let mut policy_in: Vec<LabelSet> = Vec::with_capacity(component.len());
    for id in component {
        let mut policy = labels.empty();
        for predecessor in edge_sources(id) {
            policy.union_with(match member.get(predecessor) {
                Some(index) => &policy_out[*index],
                None => &outputs[predecessor].policy,
            });
        }
        if sources.from_initial.contains(id) {
            policy.union_with(&initial.policy);
        }
        let mut out = policy.clone();
        for added in &descriptors[id].policy.adds {
            out.insert(labels.index(added));
        }
        policy_out.push(out);
        policy_in.push(policy);
    }

    // What reaches each member from outside the component. `None` proofs is
    // the top of the lattice: nothing from outside constrains that member.
    let mut outside_proofs: Vec<Option<LabelSet>> = Vec::with_capacity(component.len());
    let mut outside_fidelity = u16::MAX;
    for id in component {
        let mut proofs: Option<LabelSet> = None;
        let external = edge_sources(id)
            .chain(feedback_sources(id))
            .filter(|predecessor| !member.contains_key(*predecessor))
            .map(|predecessor| &outputs[predecessor])
            .chain(sources.from_initial.contains(id).then_some(initial));
        for state in external {
            match &mut proofs {
                None => proofs = Some(state.proofs.clone()),
                Some(held) => held.intersect_with(&state.proofs),
            }
            outside_fidelity = outside_fidelity.min(state.fidelity);
        }
        outside_proofs.push(proofs);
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
    let mut internal_successors: Vec<Vec<usize>> = alloc::vec![Vec::new(); component.len()];
    for (index, id) in component.iter().enumerate() {
        for predecessor in edge_sources(id).chain(feedback_sources(id)) {
            if let Some(from) = member.get(predecessor) {
                internal_successors[*from].push(index);
            }
        }
    }
    let provides: Vec<LabelSet> = component
        .iter()
        .map(|id| labels.set(&descriptors[id].proof.provides))
        .collect();
    let invalidates: Vec<LabelSet> = component
        .iter()
        .map(|id| labels.set(&descriptors[id].proof.invalidates))
        .collect();
    let mut names = labels.empty();
    for (held, provided) in outside_proofs.iter().zip(&provides) {
        if let Some(held) = held {
            names.union_with(held);
        }
        names.union_with(provided);
    }
    let mut proofs_in: Vec<LabelSet> = alloc::vec![labels.empty(); component.len()];
    let mut missing_in = alloc::vec![false; component.len()];
    let mut missing_out = alloc::vec![false; component.len()];
    let mut queue = Vec::new();
    for name in names.iter() {
        spend(work, component.len());
        for index in 0..component.len() {
            missing_in[index] = outside_proofs[index]
                .as_ref()
                .is_some_and(|held| !held.contains(name));
            missing_out[index] = !provides[index].contains(name)
                && (missing_in[index] || invalidates[index].contains(name));
            if missing_out[index] {
                queue.push(index);
            }
        }
        while let Some(index) = queue.pop() {
            for successor in &internal_successors[index] {
                spend(work, 1);
                if !missing_in[*successor] {
                    missing_in[*successor] = true;
                    if !provides[*successor].contains(name) && !missing_out[*successor] {
                        missing_out[*successor] = true;
                        queue.push(*successor);
                    }
                }
            }
        }
        for (index, proofs) in proofs_in.iter_mut().enumerate() {
            if !missing_in[index] {
                proofs.insert(name);
            }
        }
    }

    for ((id, proofs), policy) in component.iter().zip(proofs_in).zip(policy_in) {
        let state = State {
            proofs,
            policy,
            fidelity,
        };
        outputs.insert(*id, state.transfer(descriptors[id], labels));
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

    /// Label sets are bitsets over the labels the pass meets; a contract of
    /// many labels spans several words of them.
    #[test]
    fn many_contract_labels_propagate_exactly() {
        let (mut registry, mut graph) = fixture(false);
        graph.required_proofs = (0..200).map(|index| format!("p{index:03}")).collect();
        let process = descriptor(&mut registry, "process");
        process.proof.requires.push("p150".to_string());
        process.proof.invalidates.push("p199".to_string());
        let plan = Compiler::new(&registry, ExecutionRealm::HostStream)
            .compile(&graph)
            .unwrap();
        let mut expected: Vec<String> = (0..199).map(|index| format!("p{index:03}")).collect();
        expected.extend(strings(&[
            "process.verified",
            "sink.verified",
            "source.verified",
        ]));
        assert_eq!(plan.propagated_proofs, expected);

        descriptor(&mut registry, "sink")
            .proof
            .requires
            .push("p199".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(NodeId(2), "p199".to_string()))
        );

        // The same labels through a feedback cycle.
        let (mut registry, mut graph) = fixture(false);
        feed_back(&mut registry, &mut graph, NodeId(1), NodeId(0), "source");
        graph.required_proofs = (0..200).map(|index| format!("p{index:03}")).collect();
        descriptor(&mut registry, "source")
            .proof
            .requires
            .push("p130".to_string());
        assert!(
            Compiler::new(&registry, ExecutionRealm::HostStream)
                .compile(&graph)
                .is_ok()
        );
        descriptor(&mut registry, "process")
            .proof
            .invalidates
            .push("p130".to_string());
        assert_eq!(
            Compiler::new(&registry, ExecutionRealm::HostStream).compile(&graph),
            Err(CompileError::ProofMissing(NodeId(0), "p130".to_string()))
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
