// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Walking the lineage graph: traces, consumers, upstream and model cards.

use super::*;

/// What a provenance graph or model card may show.
#[derive(Clone, Copy)]
pub enum Visibility<'a> {
    /// Every indexed artifact, restricted provenance included: a local view
    /// for a reader trusted with every tenant. Never an export.
    All,
    /// The export boundary (ADR 0061), failing closed. An artifact is
    /// withheld, with every edge touching it and everything upstream of it,
    /// when a run that produced it is restricted, has a tenant that does not
    /// parse, or is missing from the index. Bytes no indexed run produced (a
    /// raw data source) are judged by the dataset registry: the function is
    /// given their content hash and answers whether to withhold them, as
    /// [`crate::dataset_registry::export_withholds`] does. An error from it
    /// refuses the export.
    Export(&'a dyn Fn(&str) -> Result<bool>),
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
    /// Refused, not filtered, wherever [`Visibility::Export`] withholds a
    /// produced artifact: its run is restricted, its tenant does not parse,
    /// or it has no run. Bytes no indexed artifact holds end the walk and are
    /// never a step, so a raw data source, restricted or not, never appears.
    pub fn trace(&self, content_hash: &str) -> Result<Vec<TraceStep>> {
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = content_hash.to_lowercase();
        while seen.insert(current.clone()) {
            // The (most recent) artifact carrying this content hash.
            let Some(artifact) = self.artifact_by_hash(&current)? else {
                break;
            };
            let run = self.get_run(&artifact.job_id)?.ok_or_else(|| {
                TrainError::other(format!(
                    "lineage trace refused: artifact {} has no run custody metadata",
                    artifact.content_hash
                ))
            })?;
            let tenant = crate::tenant::Tenant::parse(&run.tenant).ok_or_else(|| {
                TrainError::other(format!(
                    "lineage trace refused: run {} has invalid tenant metadata",
                    run.job_id
                ))
            })?;
            if tenant.is_restricted() {
                return Err(TrainError::other(
                    "lineage trace refused: Restricted provenance requires an exact tenant-scoped view",
                ));
            }
            chain.push(TraceStep {
                artifact,
                run: Some(run),
            });
            // The input hash of the edge that produced `current`.
            match self.input_hash_for_output(&current)? {
                Some(input) => current = input,
                None => break,
            }
        }
        Ok(chain)
    }

    /// The stage that produced the artifact at `content_hash` (ADR 0100 catalog
    /// lineage neighborhood — "produced_by"). `None` if the hash isn't indexed.
    pub fn producing_stage(&self, content_hash: &str) -> Result<Option<String>> {
        Ok(self
            .artifact_by_hash(&content_hash.to_lowercase())?
            .map(|a| a.stage_name))
    }

    /// The DOWNSTREAM consumer artifact hashes of `content_hash` — the outputs of
    /// every edge that took it as an input (ADR 0100 catalog neighborhood).
    /// Distinct, sorted.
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
    fn artifact_by_hash(&self, content_hash: &str) -> Result<Option<ArtifactRow>> {
        self.conn
            .query_row(
                "SELECT job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                        sidecar_path, produced_unix
                 FROM artifacts WHERE content_hash = ?1
                 ORDER BY reused ASC, produced_unix DESC LIMIT 1",
                params![content_hash],
                row_to_artifact,
            )
            .optional()
            .map_err(|e| TrainError::other(format!("artifact_by_hash: {e}")))
    }

    fn input_hash_for_output(&self, output_hash: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT input_hash FROM lineage_edges WHERE output_hash = ?1 LIMIT 1",
                params![output_hash],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|e| TrainError::other(format!("input_hash_for_output: {e}")))
    }

    /// ALL input hashes feeding an output (a fan-in/merge stage has several) —
    /// the multi-branch generalisation of `input_hash_for_output` the
    /// provenance graph walks. Distinct, lowercased.
    pub fn inputs_for_output(&self, output_hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT input_hash FROM lineage_edges WHERE output_hash = ?1")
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
    /// drops every artifact the export boundary withholds and every edge
    /// touching it (ADR 0061).
    pub fn graph_upstream(
        &self,
        hash: &str,
        visibility: Visibility<'_>,
    ) -> Result<crate::lineage_report::ProvenanceGraph> {
        use std::collections::VecDeque;
        let mut nodes: Vec<crate::lineage_report::GraphNode> = Vec::new();
        let mut edges: Vec<(String, String)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        queue.push_back(hash.to_lowercase());

        while let Some(cur) = queue.pop_front() {
            if !seen.insert(cur.clone()) {
                continue;
            }
            let artifact = self.artifact_by_hash(&cur)?;
            if let Visibility::Export(registry_withholds) = visibility
                && self.export_withholds(&cur, artifact.as_ref(), registry_withholds)?
            {
                // Drop this node entirely — do NOT enqueue its inputs, so
                // its whole subtree stays out of the export.
                continue;
            }
            nodes.push(crate::lineage_report::GraphNode {
                content_hash: cur.clone(),
                stage_name: artifact.as_ref().map(|a| a.stage_name.clone()),
                kind: artifact.as_ref().map(|a| a.kind.clone()),
                job_id: artifact.as_ref().map(|a| a.job_id.clone()),
            });
            for input in self.inputs_for_output(&cur)? {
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

    /// Whether [`Visibility::Export`] withholds `hash`, whose attributed
    /// artifact row is `artifact`. The runs that produced it decide: the
    /// artifact's run, or, with no artifact row, every run that recorded an
    /// edge into it. Each must be indexed and in a tenant that parses and is
    /// not restricted, as [`trace`](Self::trace) requires. Bytes no indexed run
    /// produced go to `registry_withholds`.
    fn export_withholds(
        &self,
        hash: &str,
        artifact: Option<&ArtifactRow>,
        registry_withholds: &dyn Fn(&str) -> Result<bool>,
    ) -> Result<bool> {
        let producers = match artifact {
            Some(a) => vec![a.job_id.clone()],
            None => self.jobs_with_edges_into(hash)?,
        };
        if producers.is_empty() {
            return registry_withholds(hash);
        }
        for job in &producers {
            let Some(run) = self.get_run(job)? else {
                return Ok(true);
            };
            match crate::tenant::Tenant::parse(&run.tenant) {
                Some(tenant) if !tenant.is_restricted() => {}
                _ => return Ok(true),
            }
        }
        Ok(false)
    }

    /// The jobs that recorded an edge whose output is `output_hash`. Distinct.
    fn jobs_with_edges_into(&self, output_hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT DISTINCT job_id FROM lineage_edges WHERE output_hash = ?1")
            .map_err(|e| TrainError::other(format!("jobs_with_edges_into prepare: {e}")))?;
        let rows = stmt
            .query_map(params![output_hash], |row| row.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("jobs_with_edges_into query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("jobs_with_edges_into collect: {e}")))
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
