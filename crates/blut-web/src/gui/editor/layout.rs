// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Where the editor draws each node (docs/GUI.md §3, Layout).
//!
//! PlanSpec refuses unknown fields, so a position cannot be stored in the
//! file. The layout is computed instead, the same way every time:
//!
//! 1. **Columns.** A node's column (its rank) is the length of the longest
//!    path to it, over the data edges and the condition gates (a gate's
//!    condition runs before its target). Sources are column 0.
//! 2. **Rows.** Column 0 is in node order. Each later column is sorted by
//!    the barycenter of its nodes' predecessors' rows, ties broken by node
//!    index; a node with no placed predecessor goes after those that have
//!    one.
//!
//! A cycle (which the checker refuses) still lays out: the nodes on it are
//! ranked in node order from the predecessors already ranked. Edges and gates
//! that name a node the plan does not have, and self-loops, are ignored here;
//! the structural check reports them.

use std::collections::BTreeSet;

use blut::framework::plan_spec::PlanSpec;
use serde::{Deserialize, Serialize};

/// A node's place: column `rank`, row `row` within it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placed {
    pub rank: u32,
    pub row: u32,
}

/// The layout of a plan: one [`Placed`] per node, in node order, and the
/// size of the grid they fill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    /// Columns: the highest rank plus one (0 for an empty plan).
    pub columns: u32,
    /// Rows: the most nodes in one column.
    pub rows: u32,
    pub nodes: Vec<Placed>,
}

/// The predecessors of every node: the data edges and the gates whose ends
/// are both in `0..n`, without self-loops or repeats.
fn predecessors(n: usize, links: impl IntoIterator<Item = (u32, u32)>) -> Vec<BTreeSet<usize>> {
    let mut preds = vec![BTreeSet::new(); n];
    for (from, to) in links {
        let (from, to) = (from as usize, to as usize);
        if from < n && to < n && from != to {
            preds[to].insert(from);
        }
    }
    preds
}

/// The successors of every node, in node order: `preds` turned around.
fn successors(preds: &[BTreeSet<usize>]) -> Vec<Vec<usize>> {
    let mut succs = vec![Vec::new(); preds.len()];
    for (to, from) in preds.iter().enumerate() {
        for &f in from {
            succs[f].push(to);
        }
    }
    succs
}

/// Kahn's order over `preds`, lowest index first among the ready; the nodes
/// left over lie on or behind a cycle.
fn topological(preds: &[BTreeSet<usize>]) -> (Vec<usize>, Vec<usize>) {
    let n = preds.len();
    let succs = successors(preds);
    let mut waiting: Vec<usize> = preds.iter().map(BTreeSet::len).collect();
    let mut ready: BTreeSet<usize> = (0..n).filter(|&v| waiting[v] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(v) = ready.pop_first() {
        order.push(v);
        for &s in &succs[v] {
            waiting[s] -= 1;
            if waiting[s] == 0 {
                ready.insert(s);
            }
        }
    }
    let left = (0..n).filter(|&v| waiting[v] > 0).collect();
    (order, left)
}

/// The nodes that lie on a cycle among `edges` over `n` nodes, in node
/// order: those whose strongly connected component has more than one node
/// (Kosaraju, in time linear in the graph). A self-loop is not counted here;
/// the structural check reports it on its own. Empty for a DAG.
pub fn cyclic_nodes(n: usize, edges: impl IntoIterator<Item = (u32, u32)>) -> Vec<usize> {
    let preds = predecessors(n, edges);
    let succs = successors(&preds);
    // Finishing order of a depth-first walk along the edges.
    let mut seen = vec![false; n];
    let mut finished = Vec::with_capacity(n);
    for start in 0..n {
        if std::mem::replace(&mut seen[start], true) {
            continue;
        }
        let mut stack = vec![(start, 0usize)];
        while let Some(top) = stack.last_mut() {
            let v = top.0;
            if let Some(&w) = succs[v].get(top.1) {
                top.1 += 1;
                if !std::mem::replace(&mut seen[w], true) {
                    stack.push((w, 0));
                }
            } else {
                finished.push(v);
                stack.pop();
            }
        }
    }
    // Components: walk against the edges, latest finished first.
    let mut component = vec![usize::MAX; n];
    let mut sizes: Vec<usize> = Vec::new();
    for &start in finished.iter().rev() {
        if component[start] != usize::MAX {
            continue;
        }
        let id = sizes.len();
        sizes.push(0);
        component[start] = id;
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            sizes[id] += 1;
            for &p in &preds[v] {
                if component[p] == usize::MAX {
                    component[p] = id;
                    stack.push(p);
                }
            }
        }
    }
    (0..n).filter(|&v| sizes[component[v]] > 1).collect()
}

/// The layout of `spec`. See the module documentation.
pub fn layout(spec: &PlanSpec) -> Layout {
    let n = spec.nodes.len();
    let links = spec
        .edges
        .iter()
        .copied()
        .chain(spec.condition_gates.iter().map(|g| (g.condition, g.target)));
    let preds = predecessors(n, links);
    let (order, left) = topological(&preds);

    let mut rank: Vec<Option<u32>> = vec![None; n];
    for v in order.into_iter().chain(left) {
        let r = preds[v]
            .iter()
            .filter_map(|&p| rank[p])
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        rank[v] = Some(r);
    }
    let rank: Vec<u32> = rank.into_iter().map(|r| r.unwrap_or(0)).collect();
    let columns = rank.iter().max().map_or(0, |r| r + 1);

    // Each column's nodes, in node order.
    let mut by_rank: Vec<Vec<usize>> = vec![Vec::new(); columns as usize];
    for (v, &r) in rank.iter().enumerate() {
        by_rank[r as usize].push(v);
    }

    let mut row: Vec<Option<u32>> = vec![None; n];
    let mut rows = 0u32;
    for (column, nodes) in by_rank.iter().enumerate() {
        // (sum of predecessor rows, how many), or None when none is placed.
        let mut members: Vec<(Option<(u128, u128)>, usize)> = nodes
            .iter()
            .map(|&v| {
                let placed: Vec<u128> = preds[v]
                    .iter()
                    .filter_map(|&p| row[p])
                    .map(u128::from)
                    .collect();
                let key = (!placed.is_empty() && column > 0)
                    .then(|| (placed.iter().sum(), placed.len() as u128));
                (key, v)
            })
            .collect();
        // Barycenters compared exactly, as fractions: a/b < c/d ⇔ a·d < c·b.
        members.sort_by(|(a, va), (b, vb)| match (a, b) {
            (Some((sa, na)), Some((sb, nb))) => (sa * nb).cmp(&(sb * na)).then(va.cmp(vb)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => va.cmp(vb),
        });
        for (i, (_, v)) in members.iter().enumerate() {
            row[*v] = Some(i as u32);
        }
        rows = rows.max(members.len() as u32);
    }

    Layout {
        columns,
        rows,
        nodes: (0..n)
            .map(|v| Placed {
                rank: rank[v],
                row: row[v].unwrap_or(0),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(nodes: usize, edges: &[(u32, u32)]) -> PlanSpec {
        PlanSpec {
            name: "t".into(),
            nodes: (0..nodes)
                .map(|i| {
                    blut::framework::plan_spec::SpecNode::new(
                        format!("s{i}"),
                        serde_json::Value::Null,
                    )
                })
                .collect(),
            edges: edges.to_vec(),
            expansions: vec![],
            condition_gates: vec![],
            version: 1,
        }
    }

    fn placed(l: &Layout) -> Vec<(u32, u32)> {
        l.nodes.iter().map(|p| (p.rank, p.row)).collect()
    }

    #[test]
    fn ranks_are_longest_paths() {
        // 0 -> 1 -> 2, and 0 -> 2 directly: 2 is two steps away.
        let l = layout(&plan(3, &[(0, 1), (1, 2), (0, 2)]));
        assert_eq!(placed(&l), [(0, 0), (1, 0), (2, 0)]);
        assert_eq!((l.columns, l.rows), (3, 1));
        assert_eq!(
            layout(&plan(0, &[])),
            Layout {
                columns: 0,
                rows: 0,
                nodes: vec![]
            }
        );
    }

    #[test]
    fn rows_follow_the_barycenter_then_the_index() {
        // Sources 0, 1, 2. Node 3 hangs off 2, node 4 off 0: 4 goes above 3.
        // Node 5 hangs off 0 and 2 (barycenter 1), node 6 off 1 (also 1):
        // the tie goes to the lower index.
        let l = layout(&plan(7, &[(2, 3), (0, 4), (0, 5), (2, 5), (1, 6)]));
        assert_eq!(
            placed(&l),
            [(0, 0), (0, 1), (0, 2), (1, 3), (1, 0), (1, 1), (1, 2)]
        );
        assert_eq!((l.columns, l.rows), (2, 4));
    }

    #[test]
    fn gates_rank_their_target_after_the_condition() {
        let mut p = plan(2, &[]);
        p.condition_gates = vec![blut::framework::plan_spec::ConditionGateSpec {
            condition: 0,
            target: 1,
            when: true,
        }];
        assert_eq!(placed(&layout(&p)), [(0, 0), (1, 0)]);
    }

    #[test]
    fn a_long_chain_and_a_long_cycle_lay_out_in_linear_time() {
        // Quadratic work on 200 000 nodes would take minutes; this is well
        // under a second.
        let n = 200_000u32;
        let chain: Vec<(u32, u32)> = (1..n).map(|i| (i - 1, i)).collect();
        let started = std::time::Instant::now();
        let l = layout(&plan(n as usize, &chain));
        assert_eq!((l.columns, l.rows), (n, 1));
        assert!(cyclic_nodes(n as usize, chain.iter().copied()).is_empty());
        let mut ring = chain;
        ring.push((n - 1, 0));
        assert_eq!(
            cyclic_nodes(n as usize, ring.iter().copied()).len(),
            n as usize
        );
        assert_eq!(layout(&plan(n as usize, &ring)).nodes.len(), n as usize);
        let took = started.elapsed();
        assert!(took < std::time::Duration::from_secs(20), "took {took:?}");
    }

    #[test]
    fn a_cycle_and_bad_indices_still_lay_out_the_same_way() {
        let p = plan(4, &[(0, 1), (1, 2), (2, 1), (2, 3), (0, 9), (3, 3)]);
        let a = layout(&p);
        assert_eq!(a, layout(&p));
        assert_eq!(a.nodes.len(), 4);
        // Node 3 hangs off the cycle but is not on it.
        assert_eq!(cyclic_nodes(4, p.edges.iter().copied()), [1, 2]);
        assert!(cyclic_nodes(3, [(0, 1), (1, 2)]).is_empty());
    }
}
