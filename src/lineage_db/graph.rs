// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Walking the lineage graph: traces, consumers, upstream and model cards.

use super::*;

/// What a provenance graph, model card, trace or run diff may show.
#[derive(Clone, Copy)]
pub enum Visibility<'a> {
    /// Every indexed artifact, restricted provenance included: a local view
    /// for a reader trusted with every tenant. Never an export.
    All,
    /// The export boundary (ADR 0061), failing closed: everything shown has
    /// passed [`crate::export::ExportBoundary::allows`], which asks every
    /// authority (docs/EXPORT_BOUNDARY.md). A withheld artifact is left out
    /// with every edge touching it and everything upstream of it. A view
    /// refuses a boundary built over another index.
    Export(&'a crate::export::ExportBoundary<'a>),
}

impl Visibility<'_> {
    /// Refuse a boundary that judges another index than `db`.
    pub(crate) fn check(&self, db: &LineageDb) -> Result<()> {
        match self {
            Visibility::Export(boundary) if !std::ptr::eq(boundary.lineage(), db) => Err(
                crate::export::refused("the export boundary judges another lineage index"),
            ),
            _ => Ok(()),
        }
    }

    /// Whether this view shows the hash `hash`.
    pub(crate) fn shows_hash(&self, hash: &str) -> Result<bool> {
        match self {
            Visibility::All => Ok(true),
            Visibility::Export(boundary) => boundary.allows(crate::export::Subject::Hash(hash)),
        }
    }
}

impl LineageDb {
    /// Walk the lineage UPSTREAM from a full content hash: this artifact, then
    /// the input that produced it, recursively, each annotated with its run's
    /// provenance. Cycle-guarded. The first step is the queried artifact.
    ///
    /// SINGLE-INPUT walk: at a fan-in (merge) stage with multiple input edges
    /// this follows ONE (the primary). BLUT plans are predominantly linear
    /// (corpus→train→gate); a full multi-branch `trace_all` is a future add.
    ///
    /// Under [`Visibility::Export`] the walk ends, silently, at the first
    /// artifact the boundary withholds, so a withheld queried artifact gives
    /// an empty chain; every step shown passed the boundary, and so did the
    /// run of each (each producer of a shown artifact is clean). Bytes no
    /// indexed artifact holds end the walk and are never a step. Under
    /// [`Visibility::All`] a step whose run is not indexed has no run.
    pub fn trace(&self, content_hash: &str, visibility: Visibility<'_>) -> Result<Vec<TraceStep>> {
        visibility.check(self)?;
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = content_hash.to_lowercase();
        while seen.insert(current.clone()) {
            // The artifact row this content hash is attributed to.
            let Some(artifact) = self.artifact_by_hash(&current)? else {
                break;
            };
            if !visibility.shows_hash(&current)? {
                break;
            }
            let run = self.get_run(&artifact.job_id)?;
            chain.push(TraceStep { artifact, run });
            match self.inputs_for_output(&current)?.into_iter().next() {
                Some(input) => current = input,
                None => break,
            }
        }
        Ok(chain)
    }

    /// The stage that produced the artifact at `content_hash` (ADR 0100 catalog
    /// lineage neighborhood — "produced_by"). `None` if the hash isn't indexed.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn producing_stage(&self, content_hash: &str) -> Result<Option<String>> {
        Ok(self.artifact_by_hash(content_hash)?.map(|a| a.stage_name))
    }

    /// The DOWNSTREAM consumer artifact hashes of `content_hash` — the outputs of
    /// every edge that took it as an input (ADR 0100 catalog neighborhood).
    /// Distinct, sorted.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn consumers_of(&self, content_hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT output_hash FROM lineage_edges WHERE input_hash = ?1")
            .map_err(|e| TrainError::other(format!("consumers_of prepare: {e}")))?;
        let rows = stmt
            .query_map(params![content_hash.to_lowercase()], |r| {
                r.get::<_, String>(0)
            })
            .map_err(|e| TrainError::other(format!("consumers_of query: {e}")))?;
        let mut out = rows
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("consumers_of collect: {e}")))?;
        out.sort();
        Ok(out)
    }

    /// The row for a content hash, attributed to a job that PRODUCED it (the
    /// newest such), falling back to a job that reused it from cache only when
    /// no producing job is indexed. A cache-hit job also writes a sidecar for
    /// the artifact, and picking the newest row regardless attributed models
    /// to runs that never trained them: `lineage card` showed no metrics.
    ///
    /// One row speaks for a display, never for custody: other runs may have
    /// produced the same bytes ([`producers_of`](Self::producers_of)).
    fn artifact_by_hash(&self, content_hash: &str) -> Result<Option<ArtifactRow>> {
        self.conn
            .query_row(
                "SELECT job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                        sidecar_path, produced_unix
                 FROM artifacts WHERE content_hash = ?1
                 ORDER BY reused ASC, produced_unix DESC LIMIT 1",
                params![content_hash.to_lowercase()],
                row_to_artifact,
            )
            .optional()
            .map_err(|e| TrainError::other(format!("artifact_by_hash: {e}")))
    }

    /// ALL input hashes feeding an output (a fan-in/merge stage has several),
    /// whichever run recorded the edge: what the provenance graph walks
    /// without the export boundary. Distinct, lowercased.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn inputs_for_output(&self, output_hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT lower(input_hash) FROM lineage_edges WHERE output_hash = ?1")
            .map_err(|e| TrainError::other(format!("inputs_for_output prepare: {e}")))?;
        let rows = stmt
            .query_map(params![output_hash.to_lowercase()], |row| {
                row.get::<_, String>(0)
            })
            .map_err(|e| TrainError::other(format!("inputs_for_output query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("inputs_for_output collect: {e}")))
    }

    /// The FULL transitive upstream provenance DAG of `hash` (ADR 0099): every
    /// artifact reachable by walking input edges backward to the source inputs,
    /// plus the edges between them. Unlike [`trace`](Self::trace) (a single-input
    /// linear walk) this follows EVERY input at each fan-in, so a merge node's
    /// whole ancestry is captured. Cycle-guarded (a content-addressed DAG can't
    /// truly cycle, but a corrupt db must not loop). [`Visibility::Export`]
    /// drops every artifact the export boundary withholds, every edge
    /// touching it and everything upstream of it (ADR 0061).
    pub fn graph_upstream(
        &self,
        hash: &str,
        visibility: Visibility<'_>,
    ) -> Result<crate::lineage_report::ProvenanceGraph> {
        use std::collections::VecDeque;
        visibility.check(self)?;
        let mut nodes: Vec<crate::lineage_report::GraphNode> = Vec::new();
        let mut edges: Vec<(String, String)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        queue.push_back(hash.to_lowercase());

        while let Some(cur) = queue.pop_front() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            // A withheld node is dropped entirely, and its inputs are not
            // enqueued, so its whole subtree stays out of the export.
            if !visibility.shows_hash(&cur)? {
                continue;
            }
            let inputs = self.inputs_for_output(&cur)?;
            let artifact = self.artifact_by_hash(&cur)?;
            nodes.push(crate::lineage_report::GraphNode {
                content_hash: cur.clone(),
                stage_name: artifact.as_ref().map(|a| a.stage_name.clone()),
                kind: artifact.as_ref().map(|a| a.kind.clone()),
                job_id: artifact.as_ref().map(|a| a.job_id.clone()),
            });
            for input in inputs {
                edges.push((input.clone(), cur.clone()));
                if !seen.contains(&input) {
                    queue.push_back(input);
                }
            }
        }
        // A restricted node is dropped, but an edge INTO it was recorded while
        // walking its consumer (before the exclusion fired). Drop every edge with
        // an excluded endpoint so no `clinical → …` edge leaks into the export.
        let kept: HashSet<&str> = nodes.iter().map(|n| n.content_hash.as_str()).collect();
        edges.retain(|(from, to)| kept.contains(from.as_str()) && kept.contains(to.as_str()));
        // Deterministic order so a DOT/JSON export is byte-stable across runs.
        nodes.sort_by(|a, b| a.content_hash.cmp(&b.content_hash));
        edges.sort();
        Ok(crate::lineage_report::ProvenanceGraph {
            root: hash.to_lowercase(),
            nodes,
            edges,
        })
    }

    /// Every run that produced `hash`: the job of each artifact row holding
    /// it, cache hits included, and each job that recorded an edge into it.
    /// Content addressing lets runs in different tenants produce the same
    /// bytes, so no single row speaks for the others. Distinct, sorted.
    pub(crate) fn producers_of(&self, hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT job_id FROM artifacts WHERE content_hash = ?1
                 UNION
                 SELECT job_id FROM lineage_edges WHERE output_hash = ?1
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("producers_of prepare: {e}")))?;
        let rows = stmt
            .query_map(params![hash.to_lowercase()], |row| row.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("producers_of query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("producers_of collect: {e}")))
    }

    /// The content hash of the artifact `job` wrote at stage `stage_idx`.
    pub(crate) fn artifact_at(&self, job: &str, stage_idx: i64) -> Result<Option<String>> {
        self.conn
            .prepare_cached(
                "SELECT content_hash FROM artifacts WHERE job_id = ?1 AND stage_idx = ?2",
            )
            .and_then(|mut stmt| {
                stmt.query_row(params![job, stage_idx], |r| r.get::<_, String>(0))
                    .optional()
            })
            .map_err(|e| TrainError::other(format!("artifact_at: {e}")))
    }

    /// Collate a model artifact's card (ADR 0099): its transitive DATA sources,
    /// producing recipe + config fingerprint (args identity), headline metrics,
    /// and gate outcome — a DETERMINISTIC content-addressed card (rebuilding on
    /// the same rows yields a byte-identical `card_hash`). [`Visibility::Export`]
    /// (the export path) leaves out every data source the boundary withholds;
    /// if it withholds the model itself, this returns `None`. `None` also for
    /// an unknown hash.
    pub fn model_card(
        &self,
        hash: &str,
        visibility: Visibility<'_>,
    ) -> Result<Option<crate::lineage_report::ModelCard>> {
        let root = hash.to_lowercase();
        let graph = self.graph_upstream(&root, visibility)?;
        // The model's own node must survive (present + indexed) to build a card.
        let Some(node) = graph.nodes.iter().find(|n| n.content_hash == root) else {
            return Ok(None);
        };
        if node.stage_name.is_none() && graph.edges.is_empty() {
            return Ok(None); // unknown hash (no indexed artifact, no lineage)
        }
        let job_id = node.job_id.clone();
        let run = match &job_id {
            Some(j) => self.get_run(j)?,
            None => None,
        };
        let mut metrics = match &job_id {
            Some(j) => self.final_metrics(j)?,
            None => Vec::new(),
        };
        metrics.sort_by(|a, b| a.0.cmp(&b.0));
        let mut data_sources: Vec<String> = graph
            .sources()
            .into_iter()
            .filter(|s| *s != root) // the model itself isn't its own data source
            .map(|s| s.to_string())
            .collect();
        // `sources()` already returns sorted, but sort explicitly so the card's
        // content hash is provably determined HERE (not by an upstream invariant)
        // — cross-process byte-identical regardless of HashMap iteration order.
        data_sources.sort();
        let content = crate::lineage_report::CardContent::new(root)
            .with_job_id(job_id)
            .with_recipe(run.as_ref().map(|r| r.recipe.clone()))
            .with_config_fingerprint(run.as_ref().and_then(|r| r.config_fingerprint.clone()))
            .with_gate_outcome(run.as_ref().and_then(|r| r.outcome.clone()))
            .with_data_sources(data_sources)
            .with_metrics(metrics);
        Ok(Some(crate::lineage_report::ModelCard::new(content)))
    }
}
