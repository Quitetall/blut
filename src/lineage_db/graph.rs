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
    /// parse, or is missing from the index. Every run that produced the
    /// bytes counts: the job of each artifact row holding them and each job
    /// that recorded an edge into them, since content addressing lets a
    /// restricted and an unrestricted run produce the same bytes. Bytes no
    /// indexed run produced (a raw data source) are judged by the dataset
    /// registry: the function is given their content hash and answers
    /// whether to withhold them, as
    /// [`crate::dataset_registry::export_withholds`] does. An error from it
    /// refuses the export.
    Export(&'a dyn Fn(&str) -> Result<bool>),
}

/// What [`Visibility::Export`] does with one hash.
enum ExportVerdict {
    /// Leave it out, with every edge touching it and everything upstream.
    Withhold,
    /// Show it, walking only the input edges `producers` recorded: every run
    /// that produced it, each judged exportable. Empty for bytes no indexed
    /// run produced.
    Show { producers: Vec<String> },
}

/// Why the export boundary withholds bytes an indexed run produced.
enum Withheld {
    /// This job produced them and has no run in the index.
    NoRun(String),
    /// This job's run has a tenant that does not parse.
    BadTenant(String),
    /// A restricted run produced them.
    Restricted,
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
    /// produced artifact: a run that produced it is restricted, has a tenant
    /// that does not parse, or is missing from the index. Bytes no indexed
    /// artifact holds end the walk and are never a step, so a raw data
    /// source, restricted or not, never appears. Each hop follows an edge one
    /// of those runs recorded.
    pub fn trace(&self, content_hash: &str) -> Result<Vec<TraceStep>> {
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = content_hash.to_lowercase();
        while seen.insert(current.clone()) {
            // The artifact row this content hash is attributed to.
            let Some(artifact) = self.artifact_by_hash(&current)? else {
                break;
            };
            let producers = self.producers_of(&current)?;
            match self.first_withheld(&producers)? {
                None => {}
                Some(Withheld::NoRun(job)) => {
                    return Err(TrainError::other(format!(
                        "lineage trace refused: artifact {current} has no run custody metadata \
                         (job {job})"
                    )));
                }
                Some(Withheld::BadTenant(job)) => {
                    return Err(TrainError::other(format!(
                        "lineage trace refused: run {job} has invalid tenant metadata"
                    )));
                }
                Some(Withheld::Restricted) => {
                    return Err(TrainError::other(
                        "lineage trace refused: Restricted provenance requires an exact tenant-scoped view",
                    ));
                }
            }
            let run = self.get_run(&artifact.job_id)?.ok_or_else(|| {
                TrainError::other(format!(
                    "lineage trace refused: artifact {current} has no run custody metadata"
                ))
            })?;
            chain.push(TraceStep {
                artifact,
                run: Some(run),
            });
            // The input of an edge one of the runs just judged recorded.
            match self
                .inputs_for_output_by_jobs(&current, &producers)?
                .into_iter()
                .next()
            {
                Some(input) => current = input,
                None => break,
            }
        }
        Ok(chain)
    }

    /// The stage that produced the artifact at `content_hash` (ADR 0100 catalog
    /// lineage neighborhood — "produced_by"). `None` if the hash isn't indexed.
    pub fn producing_stage(&self, content_hash: &str) -> Result<Option<String>> {
        Ok(self.artifact_by_hash(content_hash)?.map(|a| a.stage_name))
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
            let inputs = match visibility {
                Visibility::All => self.inputs_for_output(&cur)?,
                Visibility::Export(registry_withholds) => {
                    match self.export_verdict(&cur, registry_withholds)? {
                        // Drop this node entirely — do NOT enqueue its inputs,
                        // so its whole subtree stays out of the export.
                        ExportVerdict::Withhold => continue,
                        // Only the edges of the runs just judged. Every run
                        // that recorded an edge into `cur` was judged, so this
                        // filters nothing today; it keeps a later change to
                        // the node rule from walking a run nobody judged.
                        ExportVerdict::Show { producers } => {
                            self.inputs_for_output_by_jobs(&cur, &producers)?
                        }
                    }
                }
            };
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

    /// Whether `visibility` shows the bytes `hash`: always under
    /// [`Visibility::All`]; under [`Visibility::Export`], unless the export
    /// boundary withholds them, as [`graph_upstream`](Self::graph_upstream)
    /// does. For a view that lists hashes outside a graph (a catalog's
    /// consumers, a prefix's matches) so it names none the graph would not.
    pub fn shows(&self, hash: &str, visibility: Visibility<'_>) -> Result<bool> {
        match visibility {
            Visibility::All => Ok(true),
            Visibility::Export(registry_withholds) => Ok(matches!(
                self.export_verdict(hash, registry_withholds)?,
                ExportVerdict::Show { .. }
            )),
        }
    }

    /// The verdict of [`Visibility::Export`] on `hash`. Every run that
    /// produced it decides ([`producers_of`](Self::producers_of)): each must
    /// be indexed and in a tenant that parses and is not restricted, as
    /// [`trace`](Self::trace) requires. Bytes no indexed run produced go to
    /// `registry_withholds`.
    fn export_verdict(
        &self,
        hash: &str,
        registry_withholds: &dyn Fn(&str) -> Result<bool>,
    ) -> Result<ExportVerdict> {
        let producers = self.producers_of(hash)?;
        let withhold = if producers.is_empty() {
            registry_withholds(&hash.to_lowercase())?
        } else {
            self.first_withheld(&producers)?.is_some()
        };
        Ok(if withhold {
            ExportVerdict::Withhold
        } else {
            ExportVerdict::Show { producers }
        })
    }

    /// Every run that produced `hash`: the job of each artifact row holding
    /// it, cache hits included, and each job that recorded an edge into it.
    /// Content addressing lets runs in different tenants produce the same
    /// bytes, so no single row speaks for the others. Distinct, sorted.
    fn producers_of(&self, hash: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare(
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

    /// The first of `jobs` whose output the export boundary withholds, and
    /// why; `None` when every one is indexed, in a tenant that parses and is
    /// not restricted.
    fn first_withheld(&self, jobs: &[String]) -> Result<Option<Withheld>> {
        for job in jobs {
            let Some(run) = self.get_run(job)? else {
                return Ok(Some(Withheld::NoRun(job.clone())));
            };
            match crate::tenant::Tenant::parse(&run.tenant) {
                Some(tenant) if !tenant.is_restricted() => {}
                Some(_) => return Ok(Some(Withheld::Restricted)),
                None => return Ok(Some(Withheld::BadTenant(job.clone()))),
            }
        }
        Ok(None)
    }

    /// The input hashes of the edges into `output_hash` that one of `jobs`
    /// recorded, in the order the index returns them. Distinct, lowercased.
    fn inputs_for_output_by_jobs(&self, output_hash: &str, jobs: &[String]) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT job_id, lower(input_hash) FROM lineage_edges WHERE output_hash = ?1")
            .map_err(|e| TrainError::other(format!("inputs_for_output_by_jobs prepare: {e}")))?;
        let rows = stmt
            .query_map(params![output_hash.to_lowercase()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|e| TrainError::other(format!("inputs_for_output_by_jobs query: {e}")))?;
        let mut seen = HashSet::new();
        let mut inputs = Vec::new();
        for row in rows {
            let (job, input) =
                row.map_err(|e| TrainError::other(format!("inputs_for_output_by_jobs row: {e}")))?;
            if jobs.contains(&job) && seen.insert(input.clone()) {
                inputs.push(input);
            }
        }
        Ok(inputs)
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
