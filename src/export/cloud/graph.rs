// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The upstream provenance graph an export shows (`lineage graph`,
//! `GET /api/lineage/graph/{hash}`, docs/EXPORT_BOUNDARY.md §8).
//!
//! Its nodes are admitted hashes. The walk goes upstream from the root
//! along every input edge, and ends at the first hop the boundary
//! withholds: that node is not drawn, nothing upstream of it is walked, and
//! no placeholder takes its place. An edge is drawn only between two shown
//! nodes. The JSON has the shape of the local
//! `blut_types::report::ProvenanceGraph`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use blut_types::cloud::Classified;
use serde::Serialize;

use super::{Judge, Produced, Recorded, Rendered, Term, resolve};
use crate::error::Result;
use crate::export::token::{Hash, Job, Open};
use crate::export::{Found, refused};

/// The upstream provenance graph of an admitted artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Graph {
    /// The artifact asked about.
    pub root: Open<Hash>,
    /// Every shown node, sorted by hash.
    pub nodes: Vec<Node>,
    /// `[from, to]`: `from` was an input that produced `to`. Sorted.
    pub edges: Vec<Edge>,
}

/// One shown artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Node {
    /// Its content hash.
    pub content_hash: Open<Hash>,
    /// The stage that produced it, when its artifact row is indexed and
    /// admitted, and the stage is one word.
    pub stage_name: Option<Term>,
    /// Its kind, likewise.
    pub kind: Option<Term>,
    /// The job that produced it, when the boundary admits that job.
    pub job_id: Option<Open<Job>>,
}

/// `[from, to]`, between two shown nodes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Classified)]
pub struct Edge(pub Open<Hash>, pub Open<Hash>);

impl Graph {
    /// The shown nodes no shown edge leads into: the sources the root was
    /// built from, as far as the export shows them. Sorted.
    pub fn sources(&self) -> Vec<&Open<Hash>> {
        let fed: BTreeSet<&str> = self.edges.iter().map(|e| e.1.as_str()).collect();
        let mut out: Vec<&Open<Hash>> = self
            .nodes
            .iter()
            .map(|n| &n.content_hash)
            .filter(|h| !fed.contains(h.as_str()))
            .collect();
        out.sort();
        out
    }

    /// A Graphviz DOT drawing, deterministic, the root highlighted.
    pub fn to_dot(
        &self,
    ) -> std::result::Result<Rendered, blut_types::cloud::gatekeeper::EmitError> {
        Rendered::of(self, dot)
    }
}

/// The DOT text of `graph`.
fn dot(graph: &Graph) -> String {
    use std::fmt::Write as _;
    let short = |h: &str| h.get(..12).unwrap_or(h).to_string();
    let escape = |s: &str| {
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    };
    let mut s = String::from("digraph provenance {\n  rankdir=LR;\n");
    for n in &graph.nodes {
        let hash = n.content_hash.as_str();
        let label = match &n.stage_name {
            Some(stage) => format!("{}\\n{}", escape(stage.as_str()), short(hash)),
            None => short(hash),
        };
        let shape = if n.content_hash == graph.root {
            ", style=filled, fillcolor=lightblue"
        } else {
            ""
        };
        let _ = writeln!(s, "  \"{}\" [label=\"{label}\"{shape}];", escape(hash));
    }
    for Edge(from, to) in &graph.edges {
        let _ = writeln!(
            s,
            "  \"{}\" -> \"{}\";",
            escape(from.as_str()),
            escape(to.as_str())
        );
    }
    s.push_str("}\n");
    s
}

/// The graph upstream of `root`, an admitted hash, walked with the
/// unfiltered readers of the index and cut at the first hop the boundary
/// withholds. Also whether the index knows `root` (an artifact row, or an
/// edge into it).
pub(crate) fn upstream<J: Judge>(judge: &J, root: &Open<Hash>) -> Result<(Graph, bool)> {
    let db = judge.lineage();
    let mut shown: BTreeMap<String, Node> = BTreeMap::new();
    let mut opened: BTreeMap<String, Open<Hash>> = BTreeMap::new();
    let mut raw_edges: Vec<(String, String)> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    let mut known = false;
    queue.push_back(root.as_str().to_string());
    opened.insert(root.as_str().to_string(), root.clone());
    while let Some(cur) = queue.pop_front() {
        if !seen.insert(cur.clone()) {
            continue;
        }
        let open = match opened.get(&cur) {
            Some(open) => open.clone(),
            None => match judge.admit_hash(&cur)? {
                Some(open) => open,
                // The first withheld hop: not drawn, not walked past.
                None => continue,
            },
        };
        let inputs = db.inputs_for_output(&cur).map_err(refused)?;
        let artifact = db.artifact_by_hash(&cur).map_err(refused)?;
        if cur == root.as_str() {
            known = artifact.is_some() || !inputs.is_empty();
        }
        shown.insert(cur.clone(), described(judge, open.clone(), artifact)?);
        opened.insert(cur.clone(), open);
        for input in inputs {
            raw_edges.push((input.clone(), cur.clone()));
            if !seen.contains(&input) {
                queue.push_back(input);
            }
        }
    }
    let mut edges: Vec<Edge> = raw_edges
        .into_iter()
        .filter_map(|(from, to)| {
            let from = shown.get(&from)?.content_hash.clone();
            let to = shown.get(&to)?.content_hash.clone();
            Some(Edge(from, to))
        })
        .collect();
    edges.sort();
    edges.dedup();
    Ok((
        Graph {
            root: root.clone(),
            nodes: shown.into_values().collect(),
            edges,
        },
        known,
    ))
}

/// The node of the admitted hash `content_hash`: the stage, kind and job
/// of its artifact row, each when there is one and the boundary admits the
/// row and its run ([`Produced::admitted`]).
pub(crate) fn described<J: Judge>(
    judge: &J,
    content_hash: Open<Hash>,
    artifact: Option<crate::lineage_db::ArtifactRow>,
) -> Result<Node> {
    let mut node = Node {
        content_hash,
        stage_name: None,
        kind: None,
        job_id: None,
    };
    let row = match artifact {
        Some(artifact) => Produced::admitted(judge, artifact)?,
        None => None,
    };
    let Some((row, job)) = row else {
        return Ok(node);
    };
    let words = Recorded::of(&row, Produced::words);
    let a = &row.row().0;
    node.stage_name = words.label(&a.stage_name);
    node.kind = words.label(&a.kind);
    node.job_id = Some(job);
    Ok(node)
}

/// The upstream provenance graph of what `q` names: `NotFound` for what
/// the index does not know and for what the boundary withholds alike.
pub fn build<J: Judge>(judge: &J, q: &str) -> Result<Found<Graph>> {
    let root = match resolve(judge, q)? {
        Found::Shown(root) => root,
        Found::Ambiguous(list) => return Ok(Found::Ambiguous(list)),
        Found::NotFound => return Ok(Found::NotFound),
    };
    let (graph, known) = upstream(judge, &root)?;
    Ok(if known {
        Found::Shown(graph)
    } else {
        Found::NotFound
    })
}
