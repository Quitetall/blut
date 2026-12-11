// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Read-side lineage reports (ADR 0099) — the provenance graph over the
//! content-addressed lineage DB. Pure typed rows + a DOT/JSON export (charter:
//! no server; rendering is delegated to a sidecar). Clinical/PHI-tenant rows are
//! fail-closed excluded from any export (ADR 0061).

use serde::{Deserialize, Serialize};

use crate::experiment::CardExperiment;

/// One artifact node in a provenance graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphNode {
    /// The artifact's content hash (lowercased) — its stable identity.
    pub content_hash: String,
    /// The stage that produced it, if the artifact is indexed.
    pub stage_name: Option<String>,
    /// The artifact kind, if indexed.
    pub kind: Option<String>,
    /// The job that produced it, if indexed.
    pub job_id: Option<String>,
}

/// The transitive upstream provenance DAG of an artifact: nodes + `(from → to)`
/// edges (an edge means `from` was an input that produced `to`). Node/edge order
/// is sorted so the DOT/JSON export is byte-stable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceGraph {
    pub root: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<(String, String)>,
}

impl ProvenanceGraph {
    /// Short 12-hex label for a content hash (commit-hash convention).
    fn short(h: &str) -> &str {
        h.get(..12).unwrap_or(h)
    }

    /// Escape a string for a DOT double-quoted label — defense-in-depth so a
    /// stage name containing `"`/`\`/newline can't break out of the label and
    /// inject DOT attributes into an export.
    fn dot_escape(s: &str) -> String {
        s.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    }

    /// A Graphviz DOT export — deterministic (nodes/edges are pre-sorted). The
    /// root is highlighted. Feed to `dot -Tsvg` or a sidecar renderer.
    pub fn to_dot(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::from("digraph provenance {\n  rankdir=LR;\n");
        for n in &self.nodes {
            let label = match &n.stage_name {
                Some(stage) => {
                    format!(
                        "{}\\n{}",
                        Self::dot_escape(stage),
                        Self::short(&n.content_hash)
                    )
                }
                None => Self::short(&n.content_hash).to_string(),
            };
            let shape = if n.content_hash == self.root {
                ", style=filled, fillcolor=lightblue"
            } else {
                ""
            };
            // Escape the node ID too, not just the label: `content_hash` is a
            // `String` on a `pub` type deserialized from the lineage DB / a
            // sidecar, so an unescaped `"` in the ID would close the quoted node
            // and inject DOT — same defense-in-depth as the label.
            let _ = writeln!(
                s,
                "  \"{}\" [label=\"{label}\"{shape}];",
                Self::dot_escape(&n.content_hash)
            );
        }
        for (from, to) in &self.edges {
            let _ = writeln!(
                s,
                "  \"{}\" -> \"{}\";",
                Self::dot_escape(from),
                Self::dot_escape(to)
            );
        }
        s.push_str("}\n");
        s
    }

    /// The set of source artifacts (no inbound edge within the graph) — the
    /// transitive INPUTS the root was built from.
    pub fn sources(&self) -> Vec<&str> {
        let has_input: std::collections::HashSet<&str> =
            self.edges.iter().map(|(_, to)| to.as_str()).collect();
        let mut srcs: Vec<&str> = self
            .nodes
            .iter()
            .map(|n| n.content_hash.as_str())
            .filter(|h| !has_input.contains(h))
            .collect();
        srcs.sort_unstable();
        srcs
    }
}

// ── model card (ADR 0099 capability 2) ─────────────────────────────

/// The content-addressed part of a [`ModelCard`] — everything the `card_hash`
/// digests. Kept separate so the hash is over the CONTENT, not itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CardContent {
    /// The model artifact this card describes.
    pub model_hash: String,
    /// The producing run, if indexed.
    pub job_id: Option<String>,
    /// The recipe that produced it (args identity, part 1).
    pub recipe: Option<String>,
    /// The run's config fingerprint (args + input identity, part 2).
    pub config_fingerprint: Option<String>,
    /// The acceptance/gate outcome recorded for the run.
    pub gate_outcome: Option<String>,
    /// The transitive DATA source artifacts (sorted, content hashes).
    pub data_sources: Vec<String>,
    /// The run's headline metrics (sorted by name).
    pub metrics: Vec<(String, f64)>,
    /// The experiment the model came from. Left out of the JSON, and so out of
    /// the hash, when there is none: those cards keep the hash they had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<CardExperiment>,
}

builders!(CardContent {
    with_job_id(job_id: Option<String>),
    with_recipe(recipe: Option<String>),
    with_config_fingerprint(config_fingerprint: Option<String>),
    with_gate_outcome(gate_outcome: Option<String>),
    with_data_sources(data_sources: Vec<String>),
    with_metrics(metrics: Vec<(String, f64)>),
    with_experiment(experiment: Option<CardExperiment>),
});

impl CardContent {
    /// The card of `model_hash`, about which nothing is known yet.
    pub fn new(model_hash: impl Into<String>) -> Self {
        Self {
            model_hash: model_hash.into(),
            job_id: None,
            recipe: None,
            config_fingerprint: None,
            gate_outcome: None,
            data_sources: Vec::new(),
            metrics: Vec::new(),
            experiment: None,
        }
    }

    /// Deterministic content hash over the canonical JSON of this content —
    /// re-building a card from the same lineage rows yields a byte-identical
    /// `card_hash` (ADR 0099 determinism requirement). Field order is stable
    /// (serde struct order) and every vector is pre-sorted by the builder.
    pub fn content_hash(&self) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(self).expect("CardContent serializes");
        let mut h = Sha256::new();
        h.update(b"blut.model-card.v1");
        h.update(&bytes);
        faster_hex::hex_string(&h.finalize())
    }
}

/// A deterministic, content-addressed model card (ADR 0099): one model's data
/// sources, args, metrics, and gate outcome, plus the `card_hash` that
/// identifies exactly this collation. Clinical/restricted data sources are
/// excluded upstream (the card is an export).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    #[serde(flatten)]
    pub content: CardContent,
    /// Content address of `content` ONLY (never of the whole envelope) — stable
    /// across rebuilds on the same rows. A verifier recomputes
    /// [`CardContent::content_hash`] and compares; it must NOT re-hash the
    /// flattened JSON (which also carries this field). See [`ModelCard::verify`].
    pub card_hash: String,
    /// The aliases that point at the model now, such as
    /// `model://digits@champion`. They move without the model changing, so
    /// `card_hash` does not cover them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pointers: Vec<String>,
}

impl ModelCard {
    pub fn new(content: CardContent) -> Self {
        let card_hash = content.content_hash();
        Self {
            content,
            card_hash,
            pointers: Vec::new(),
        }
    }

    /// Verify the card's content address: recompute the hash over `content` and
    /// compare to the stored `card_hash`. `false` ⇒ the card was tampered with
    /// or built by an incompatible version.
    pub fn verify(&self) -> bool {
        self.content.content_hash() == self.card_hash
    }

    /// Render a human-readable card (the CLI's default, non-JSON output).
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let c = &self.content;
        let mut s = String::new();
        let _ = writeln!(s, "model     : {}", c.model_hash);
        let _ = writeln!(s, "card_hash : {}", self.card_hash);
        if let Some(j) = &c.job_id {
            let _ = writeln!(s, "run       : {j}");
        }
        let _ = writeln!(s, "recipe    : {}", c.recipe.as_deref().unwrap_or("-"));
        let _ = writeln!(
            s,
            "config_fp : {}",
            c.config_fingerprint.as_deref().unwrap_or("-")
        );
        let _ = writeln!(
            s,
            "gate      : {}",
            c.gate_outcome.as_deref().unwrap_or("-")
        );
        let _ = writeln!(s, "data ({}):", c.data_sources.len());
        for d in &c.data_sources {
            let _ = writeln!(s, "  {}", d.get(..12).unwrap_or(d));
        }
        let _ = writeln!(s, "metrics ({}):", c.metrics.len());
        for (k, v) in &c.metrics {
            let _ = writeln!(s, "  {k} = {v}");
        }
        s
    }
}

// ── licences of a model's data ─────────────────────────────────────

/// One licence and the declared sources under it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CardLicence {
    /// The licence, as declared (an SPDX identifier where one exists).
    pub licence: String,
    /// The sources under it, as `<dataset>/<source id>` (sorted).
    pub sources: Vec<String>,
}

impl CardLicence {
    pub fn new(licence: String, sources: Vec<String>) -> Self {
        Self { licence, sources }
    }
}

/// Every licence declared upstream of an artifact, and every upstream input
/// nothing declares.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CardLicences {
    /// One entry per licence, sorted by licence.
    pub licences: Vec<CardLicence>,
    /// Content hashes of upstream inputs reached without passing a
    /// declaration (sorted): their licence is unknown.
    pub undeclared: Vec<String>,
}

impl CardLicences {
    pub fn new(licences: Vec<CardLicence>, undeclared: Vec<String>) -> Self {
        Self {
            licences,
            undeclared,
        }
    }
}

/// A [`ModelCard`] with the licences of the data upstream of the model.
///
/// The card inside is unchanged, so its `card_hash` is the same with or
/// without this section and does not cover it; `licences_hash` does.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LicensedModelCard {
    #[serde(flatten)]
    pub card: ModelCard,
    pub licences: CardLicences,
    /// Content address of `card_hash` and `licences` together.
    pub licences_hash: String,
}

impl LicensedModelCard {
    pub fn new(card: ModelCard, licences: CardLicences) -> Self {
        let licences_hash = Self::hash(&card.card_hash, &licences);
        Self {
            card,
            licences,
            licences_hash,
        }
    }

    fn hash(card_hash: &str, licences: &CardLicences) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(&(card_hash, licences)).expect("CardLicences serializes");
        let mut h = Sha256::new();
        h.update(b"blut.model-card-licences.v1");
        h.update(&bytes);
        faster_hex::hex_string(&h.finalize())
    }

    /// Whether both the card and its licence section match their hashes.
    pub fn verify(&self) -> bool {
        self.card.verify() && Self::hash(&self.card.card_hash, &self.licences) == self.licences_hash
    }

    /// The card's text ([`ModelCard::render`]) followed by the licences.
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let mut s = self.card.render();
        let l = &self.licences;
        let _ = writeln!(s, "licences ({}):", l.licences.len());
        for entry in &l.licences {
            let _ = writeln!(s, "  {}: {}", entry.licence, entry.sources.join(", "));
        }
        let _ = writeln!(s, "undeclared ({}):", l.undeclared.len());
        for h in &l.undeclared {
            let _ = writeln!(s, "  {}", h.get(..12).unwrap_or(h));
        }
        s
    }
}

// ── run diff (ADR 0099 capability 3) ───────────────────────────────

/// One differing recipe-argument leaf. `None` means the path is absent on that
/// side; `Some(null)` remains distinguishable from absence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArgDelta {
    pub path: String,
    pub a: Option<serde_json::Value>,
    pub b: Option<serde_json::Value>,
}

/// The symmetric difference of two runs (ADR 0099): only the fields that
/// DIFFER. A metric present in one and absent in the other shows the missing
/// side as `None`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunDiff {
    pub run_a: String,
    pub run_b: String,
    /// `(a, b)` recipe names, present only if they differ.
    pub recipe: Option<(Option<String>, Option<String>)>,
    /// `(a, b)` config fingerprints (the args + input-artifact identity),
    /// present only if they differ.
    pub config_fingerprint: Option<(Option<String>, Option<String>)>,
    /// Sorted unique input hashes for each run, present only if they differ.
    #[serde(default)]
    pub input_hashes: Option<(Vec<String>, Vec<String>)>,
    /// Leaf-level recipe-argument differences, sorted by JSON path.
    #[serde(default)]
    pub arg_deltas: Vec<ArgDelta>,
    /// `(a, b)` gate outcomes, present only if they differ.
    pub gate_outcome: Option<(Option<String>, Option<String>)>,
    /// Per-metric `(name, a_value, b_value)` for every metric whose value
    /// differs or is missing on one side. Sorted by name.
    pub metric_deltas: Vec<(String, Option<f64>, Option<f64>)>,
}

impl RunDiff {
    /// Whether the two runs are identical across every compared dimension.
    pub fn is_empty(&self) -> bool {
        self.recipe.is_none()
            && self.config_fingerprint.is_none()
            && self.input_hashes.is_none()
            && self.arg_deltas.is_empty()
            && self.gate_outcome.is_none()
            && self.metric_deltas.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(h: &str, stage: &str) -> GraphNode {
        GraphNode {
            content_hash: h.to_string(),
            stage_name: Some(stage.to_string()),
            kind: Some("k".into()),
            job_id: Some("j".into()),
        }
    }

    #[test]
    fn dot_is_deterministic_and_marks_root() {
        let g = ProvenanceGraph {
            root: "bb".into(),
            nodes: vec![node("aa", "src"), node("bb", "train")],
            edges: vec![("aa".into(), "bb".into())],
        };
        let d1 = g.to_dot();
        let d2 = g.to_dot();
        assert_eq!(d1, d2, "DOT export is byte-stable");
        assert!(d1.contains("\"aa\" -> \"bb\""));
        assert!(d1.contains("fillcolor=lightblue")); // root highlighted
    }

    #[test]
    fn dot_label_escapes_injection() {
        // A stage name with a quote must not break out of the DOT label.
        let g = ProvenanceGraph {
            root: "aa".into(),
            nodes: vec![GraphNode {
                content_hash: "aa".into(),
                stage_name: Some("evil\" ]; hack [x=\"y".into()),
                kind: None,
                job_id: None,
            }],
            edges: vec![],
        };
        let dot = g.to_dot();
        assert!(
            dot.contains("evil\\\" ]; hack [x=\\\"y"),
            "quotes are escaped: {dot}"
        );
        // Exactly one node line (no injected statements broke the structure).
        assert_eq!(dot.matches("[label=").count(), 1);
    }

    #[test]
    fn dot_node_id_and_edges_escape_injection() {
        // `content_hash` is a `String` on a `pub`, deserialized type — a `"` in an
        // ID (node or edge endpoint) must be escaped, not just the label.
        let evil = "aa\" ]; hacknode [x=\"y".to_string();
        let g = ProvenanceGraph {
            root: evil.clone(),
            nodes: vec![
                GraphNode {
                    content_hash: evil.clone(),
                    stage_name: None,
                    kind: None,
                    job_id: None,
                },
                GraphNode {
                    content_hash: "bb".into(),
                    stage_name: None,
                    kind: None,
                    job_id: None,
                },
            ],
            edges: vec![(evil.clone(), "bb".into())],
        };
        let dot = g.to_dot();
        // The raw unescaped quote sequence must never appear verbatim.
        assert!(
            !dot.contains("aa\" ]; hacknode"),
            "node ID quote must be escaped: {dot}"
        );
        assert!(
            dot.contains("aa\\\" ]; hacknode"),
            "escaped form present: {dot}"
        );
        // Structure intact: exactly two node lines and one edge line.
        assert_eq!(dot.matches("[label=").count(), 2);
        assert_eq!(dot.matches(" -> ").count(), 1);
    }

    #[test]
    fn sources_are_inputless_nodes() {
        let g = ProvenanceGraph {
            root: "cc".into(),
            nodes: vec![node("aa", "src"), node("bb", "mid"), node("cc", "leaf")],
            edges: vec![("aa".into(), "bb".into()), ("bb".into(), "cc".into())],
        };
        assert_eq!(g.sources(), vec!["aa"]);
    }
}
