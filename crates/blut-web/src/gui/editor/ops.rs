// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Graph edits (docs/GUI.md §3, Edits): typed operations the server applies
//! to a PlanSpec, writing nothing (`POST /api/plan/apply`).
//!
//! Every index is a position in the plan as it stands when the operation
//! runs, so a list of operations applies in order. The list is all or
//! nothing: the first operation that is refused stops it, with every
//! problem of that operation, and the plan is returned unchanged.
//!
//! Edge order matters: it is the tuple order a merge node assembles its
//! inputs in. `add_edge` appends; `move_edge` moves one edge and keeps the
//! others in their order; `remove_node` and `remove_edge` close the gap
//! without reordering.
//!
//! Expansions and condition gates are edited in the raw view. The graph
//! edits keep them consistent: `remove_node` renumbers them and drops a gate
//! that named the removed node, and refuses while an expansion maps over it.

use blut::framework::plan_spec::{PlanSpec, SpecNode};
use serde::{Deserialize, Serialize};

use super::structure::{MAX_DIAGNOSTICS, capped};
use crate::gui::types::Diagnostic;

/// The most edits one `POST /api/plan/apply` carries; more is refused
/// (413). The page sends one for each gesture. An edit can cost time in
/// proportion to the plan (a node removal moves every node after it), so
/// without a cap a request of many edits on a large plan costs their
/// product.
pub const MAX_OPS: usize = 64;

/// The most bytes of JSON one `POST /api/plan/apply`'s edits take together;
/// more is refused (413) before any is parsed. An edit is one gesture on
/// the canvas (a node and its args, a rename, an edge), so this is room for
/// any edit the page makes; a node larger than this is edited in the raw
/// view, which saves the file whole. It bounds what parsing the edits
/// costs beside the buffer's parse
/// ([`MAX_FILE_BYTES`](crate::gui::types::MAX_FILE_BYTES)): a `serde_json`
/// value of nested objects takes about 120 times their text, so the edits
/// of one request take at most about 30 MiB as values.
pub const MAX_EDIT_BYTES: usize = 256 * 1024;

/// One graph edit.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum EditOp {
    /// Rename the plan.
    SetName { name: String },
    /// Append a node; its index is the node count before it.
    AddNode { node: SpecNode },
    /// Replace node `index`: its stage, args and every knob.
    SetNode { index: u32, node: SpecNode },
    /// Remove node `index`, with the edges and condition gates that name
    /// it. Later nodes move down by one, and every edge, gate and expansion
    /// that names one is renumbered. Refused while an expansion maps over
    /// the node.
    RemoveNode { index: u32 },
    /// Append the edge `from -> to`: `to` takes it as its last input.
    AddEdge { from: u32, to: u32 },
    /// Remove the edge at position `index`.
    RemoveEdge { index: u32 },
    /// Move the edge at position `index` to position `position`; the other
    /// edges keep their order.
    MoveEdge { index: u32, position: u32 },
}

impl EditOp {
    /// The operation's wire name.
    pub fn name(&self) -> &'static str {
        match self {
            EditOp::SetName { .. } => "set_name",
            EditOp::AddNode { .. } => "add_node",
            EditOp::SetNode { .. } => "set_node",
            EditOp::RemoveNode { .. } => "remove_node",
            EditOp::AddEdge { .. } => "add_edge",
            EditOp::RemoveEdge { .. } => "remove_edge",
            EditOp::MoveEdge { .. } => "move_edge",
        }
    }
}

/// A plan after its edits, and what the edits removed besides what they
/// named (an edge or gate into a removed node), as warnings.
#[derive(Debug, Clone)]
pub struct Applied {
    pub spec: PlanSpec,
    pub notes: Vec<Diagnostic>,
}

/// Apply `ops` to `spec`, in order. See the module documentation. The notes
/// and the problems are each [`capped`] at [`MAX_DIAGNOSTICS`].
///
/// The edits are taken, not borrowed: a node an edit adds or sets is moved
/// into the plan, so a request's edits are never held twice.
pub fn apply(mut spec: PlanSpec, ops: Vec<EditOp>) -> Result<Applied, Vec<Diagnostic>> {
    let mut notes = Vec::new();
    for (i, op) in ops.into_iter().enumerate() {
        let name = op.name();
        match apply_one(&mut spec, op) {
            Ok(mut more) => {
                // One past the cap is enough for `capped` to say so.
                more.truncate((MAX_DIAGNOSTICS + 1).saturating_sub(notes.len()));
                notes.append(&mut more);
            }
            Err(problems) => {
                return Err(capped(
                    problems
                        .into_iter()
                        .map(|mut d| {
                            d.message = format!("edit {i} ({name}): {}", d.message);
                            d
                        })
                        .collect(),
                ));
            }
        }
    }
    Ok(Applied {
        spec,
        notes: capped(notes),
    })
}

/// Node `index` of a plan with `n` nodes, or why not.
fn node_index(index: u32, n: usize) -> Result<usize, Diagnostic> {
    if (index as usize) < n {
        Ok(index as usize)
    } else {
        Err(Diagnostic::error(format!(
            "there is no node {index}: the plan has {n} node{}",
            if n == 1 { "" } else { "s" }
        )))
    }
}

/// Edge position `index` of a plan with `n` edges, or why not.
fn edge_index(index: u32, n: usize) -> Result<usize, Diagnostic> {
    if (index as usize) < n {
        Ok(index as usize)
    } else {
        Err(Diagnostic::error(format!(
            "there is no edge {index}: the plan has {n} edge{}",
            if n == 1 { "" } else { "s" }
        ))
        .at_field("edges"))
    }
}

fn apply_one(spec: &mut PlanSpec, op: EditOp) -> Result<Vec<Diagnostic>, Vec<Diagnostic>> {
    let n = spec.nodes.len();
    match op {
        EditOp::SetName { name } => {
            spec.name = name;
        }
        EditOp::AddNode { node } => {
            if n >= u32::MAX as usize {
                return Err(vec![Diagnostic::error(
                    "the plan has as many nodes as it can",
                )]);
            }
            spec.nodes.push(node);
        }
        EditOp::SetNode { index, node } => {
            let i = node_index(index, n).map_err(|d| vec![d])?;
            spec.nodes[i] = node;
        }
        EditOp::RemoveNode { index } => return remove_node(spec, index),
        EditOp::AddEdge { from, to } => {
            let mut problems: Vec<Diagnostic> = [from, to]
                .into_iter()
                .filter_map(|end| node_index(end, n).err())
                .collect();
            if from == to && problems.is_empty() {
                problems.push(
                    Diagnostic::error(format!("an edge cannot lead from node {from} to itself"))
                        .at_node(u64::from(from)),
                );
            }
            if !problems.is_empty() {
                return Err(problems);
            }
            spec.edges.push((from, to));
        }
        EditOp::RemoveEdge { index } => {
            let k = edge_index(index, spec.edges.len()).map_err(|d| vec![d])?;
            spec.edges.remove(k);
        }
        EditOp::MoveEdge { index, position } => {
            let len = spec.edges.len();
            let problems: Vec<Diagnostic> = [index, position]
                .into_iter()
                .filter_map(|k| edge_index(k, len).err())
                .collect();
            if !problems.is_empty() {
                return Err(problems);
            }
            let edge = spec.edges.remove(index as usize);
            spec.edges.insert(position as usize, edge);
        }
    }
    Ok(Vec::new())
}

fn remove_node(spec: &mut PlanSpec, index: u32) -> Result<Vec<Diagnostic>, Vec<Diagnostic>> {
    node_index(index, spec.nodes.len()).map_err(|d| vec![d])?;
    let parents: Vec<Diagnostic> = spec
        .expansions
        .iter()
        .enumerate()
        .filter(|(_, map)| map.parent == index)
        .take(MAX_DIAGNOSTICS + 1)
        .map(|(k, map)| {
            let label = map
                .label
                .as_deref()
                .map(|l| format!(" ('{l}')"))
                .unwrap_or_default();
            Diagnostic::error(format!(
                "node {index} is the parent of expansion {k}{label}: remove the expansion or \
                 give it another parent in the raw view first"
            ))
            .at_node(u64::from(index))
            .at_field(format!("expansions[{k}].parent"))
        })
        .collect();
    if !parents.is_empty() {
        return Err(parents);
    }

    // Indices after the removed node move down by one.
    let shift = |i: u32| if i > index { i - 1 } else { i };
    let mut notes = Vec::new();
    spec.nodes.remove(index as usize);

    let mut kept = Vec::with_capacity(spec.edges.len());
    for (k, &(from, to)) in spec.edges.iter().enumerate() {
        if from == index || to == index {
            if notes.len() > MAX_DIAGNOSTICS {
                continue;
            }
            notes.push(
                Diagnostic::warning(format!(
                    "removed edge {k} ({from} -> {to}) with node {index}"
                ))
                .at_field(format!("edges[{k}]")),
            );
        } else {
            kept.push((shift(from), shift(to)));
        }
    }
    spec.edges = kept;

    let mut gates = Vec::with_capacity(spec.condition_gates.len());
    for (k, gate) in spec.condition_gates.iter().enumerate() {
        if gate.condition == index || gate.target == index {
            if notes.len() > MAX_DIAGNOSTICS {
                continue;
            }
            notes.push(
                Diagnostic::warning(format!(
                    "removed condition gate {k} ({} -> {}) with node {index}",
                    gate.condition, gate.target
                ))
                .at_field(format!("condition_gates[{k}]")),
            );
        } else {
            let mut gate = *gate;
            gate.condition = shift(gate.condition);
            gate.target = shift(gate.target);
            gates.push(gate);
        }
    }
    spec.condition_gates = gates;

    for map in &mut spec.expansions {
        map.parent = shift(map.parent);
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut::framework::plan_spec::{ConditionGateSpec, MapSpec};

    fn plan(nodes: usize, edges: &[(u32, u32)]) -> PlanSpec {
        PlanSpec {
            name: "t".into(),
            nodes: (0..nodes)
                .map(|i| SpecNode::new(format!("s{i}"), serde_json::Value::Null))
                .collect(),
            edges: edges.to_vec(),
            expansions: vec![],
            condition_gates: vec![],
            version: 1,
        }
    }

    fn stages(spec: &PlanSpec) -> Vec<&str> {
        spec.nodes.iter().map(|n| n.stage.as_str()).collect()
    }

    fn op(json: serde_json::Value) -> EditOp {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn the_wire_form_is_tagged_and_strict() {
        let e = op(serde_json::json!({"op": "move_edge", "index": 2, "position": 0}));
        assert!(matches!(
            e,
            EditOp::MoveEdge {
                index: 2,
                position: 0
            }
        ));
        let e = op(serde_json::json!({"op": "add_node", "node": {"stage": "a", "retry": null}}));
        assert_eq!(e.name(), "add_node");
        for bad in [
            serde_json::json!({"op": "move_edge", "index": 2, "position": 0, "extra": 1}),
            serde_json::json!({"op": "teleport"}),
            serde_json::json!({"op": "add_node", "node": {"stage": "a", "colour": 1}}),
            serde_json::json!({"index": 2}),
        ] {
            assert!(
                serde_json::from_value::<EditOp>(bad.clone()).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn remove_node_renumbers_edges_and_gates_and_drops_those_into_it() {
        let mut p = plan(5, &[(0, 1), (1, 2), (0, 3), (3, 4), (2, 4)]);
        p.condition_gates = vec![
            ConditionGateSpec {
                condition: 3,
                target: 4,
                when: true,
            },
            ConditionGateSpec {
                condition: 1,
                target: 2,
                when: false,
            },
        ];
        p.expansions = vec![MapSpec {
            parent: 4,
            template: plan(1, &[]),
            label: None,
        }];
        let out = apply(p, vec![EditOp::RemoveNode { index: 1 }]).unwrap();
        assert_eq!(stages(&out.spec), ["s0", "s2", "s3", "s4"]);
        // (0,1) and (1,2) went with node 1; the rest shifted down past it,
        // in their old order.
        assert_eq!(out.spec.edges, [(0, 2), (2, 3), (1, 3)]);
        assert_eq!(
            out.spec.condition_gates,
            [ConditionGateSpec {
                condition: 2,
                target: 3,
                when: true
            }]
        );
        assert_eq!(out.spec.expansions[0].parent, 3);
        let fields: Vec<_> = out
            .notes
            .iter()
            .map(|d| d.field.as_deref().unwrap())
            .collect();
        assert_eq!(fields, ["edges[0]", "edges[1]", "condition_gates[1]"]);
    }

    #[test]
    fn what_a_removal_takes_with_it_is_listed_up_to_the_cap() {
        let fan: Vec<(u32, u32)> = (1..=3000).map(|i| (0, i)).collect();
        let mut p = plan(3001, &fan);
        p.condition_gates = vec![
            ConditionGateSpec {
                condition: 0,
                target: 1,
                when: true,
            };
            3000
        ];
        let out = apply(p, vec![EditOp::RemoveNode { index: 0 }]).unwrap();
        assert!(out.spec.edges.is_empty() && out.spec.condition_gates.is_empty());
        assert_eq!(out.notes.len(), MAX_DIAGNOSTICS + 1);
        assert!(
            out.notes[MAX_DIAGNOSTICS]
                .message
                .starts_with("only the first")
        );

        // So are the expansions that refuse one.
        let mut p = plan(2, &[]);
        p.expansions = (0..3000)
            .map(|_| MapSpec {
                parent: 0,
                template: plan(1, &[]),
                label: None,
            })
            .collect();
        let why = apply(p, vec![EditOp::RemoveNode { index: 0 }]).unwrap_err();
        assert_eq!(why.len(), MAX_DIAGNOSTICS + 1);
        assert!(why[MAX_DIAGNOSTICS].message.starts_with("only the first"));
    }

    #[test]
    fn removing_an_expansion_parent_is_refused_and_changes_nothing() {
        let mut p = plan(2, &[(0, 1)]);
        p.expansions = vec![MapSpec {
            parent: 0,
            template: plan(1, &[]),
            label: Some("fan".into()),
        }];
        let why = apply(p.clone(), vec![EditOp::RemoveNode { index: 0 }]).unwrap_err();
        assert_eq!(why.len(), 1);
        assert_eq!(why[0].node, Some(0));
        assert_eq!(why[0].field.as_deref(), Some("expansions[0].parent"));
        assert!(why[0].message.contains("'fan'"), "{}", why[0].message);
        // Node 1 is no parent.
        apply(p, vec![EditOp::RemoveNode { index: 1 }]).unwrap();
    }

    #[test]
    fn move_edge_moves_one_and_keeps_the_others_in_order() {
        let p = plan(4, &[(0, 3), (1, 3), (2, 3)]);
        let up = apply(
            p.clone(),
            vec![EditOp::MoveEdge {
                index: 2,
                position: 0,
            }],
        )
        .unwrap();
        assert_eq!(up.spec.edges, [(2, 3), (0, 3), (1, 3)]);
        let down = apply(
            p.clone(),
            vec![EditOp::MoveEdge {
                index: 0,
                position: 2,
            }],
        )
        .unwrap();
        assert_eq!(down.spec.edges, [(1, 3), (2, 3), (0, 3)]);
        let same = apply(
            p.clone(),
            vec![EditOp::MoveEdge {
                index: 1,
                position: 1,
            }],
        )
        .unwrap();
        assert_eq!(same.spec.edges, p.edges);
        let why = apply(
            p,
            vec![EditOp::MoveEdge {
                index: 3,
                position: 9,
            }],
        )
        .unwrap_err();
        assert_eq!(why.len(), 2, "both positions are named: {why:?}");
    }

    #[test]
    fn edits_apply_in_order_and_all_or_nothing() {
        let p = plan(1, &[]);
        let out = apply(
            p.clone(),
            vec![
                EditOp::SetName {
                    name: "renamed".into(),
                },
                EditOp::AddNode {
                    node: SpecNode::new("b", serde_json::json!({"k": 1})),
                },
                EditOp::AddEdge { from: 0, to: 1 },
                EditOp::SetNode {
                    index: 0,
                    node: SpecNode::new("a", serde_json::Value::Null),
                },
            ],
        )
        .unwrap();
        assert_eq!(out.spec.name, "renamed");
        assert_eq!(stages(&out.spec), ["a", "b"]);
        assert_eq!(out.spec.edges, [(0, 1)]);
        assert!(out.notes.is_empty());

        // The third edit names a node that is not there: the error says which
        // edit, and the first two are not kept (the caller still has `p`).
        let why = apply(
            p,
            vec![
                EditOp::SetName { name: "x".into() },
                EditOp::AddEdge { from: 0, to: 0 },
            ],
        )
        .unwrap_err();
        assert!(why[0].message.starts_with("edit 1 (add_edge): "), "{why:?}");
    }

    #[test]
    fn bad_indices_are_refused() {
        let p = plan(2, &[(0, 1)]);
        for e in [
            EditOp::SetNode {
                index: 2,
                node: SpecNode::default(),
            },
            EditOp::RemoveNode { index: 7 },
            EditOp::RemoveEdge { index: 1 },
        ] {
            assert!(apply(p.clone(), vec![e.clone()]).is_err(), "{e:?}");
        }
        let why = apply(p, vec![EditOp::AddEdge { from: 5, to: 6 }]).unwrap_err();
        assert_eq!(why.len(), 2, "both ends are named: {why:?}");
    }
}
