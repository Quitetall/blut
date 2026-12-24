// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Walking the lineage graph: traces, consumers, upstream and model cards.

use super::*;

/// The capability to walk the lineage index with no export boundary: what a
/// local view holds (docs/EXPORT_BOUNDARY.md §11). The walkers
/// ([`LineageDb::trace`], [`LineageDb::graph_upstream`],
/// [`LineageDb::model_card`], [`LineageDb::run_diff`]) take one, so code
/// that never makes one never reaches them. Export code makes none: the
/// web sidecar's clippy refuses [`LocalOnly::box_owner`], and the engine's
/// source guard holds it to the local views that name it.
#[derive(Clone, Copy, Debug)]
pub struct LocalOnly(());

impl LocalOnly {
    /// The box owner's capability, for a view that never leaves the box.
    pub fn box_owner() -> Self {
        Self(())
    }
}

/// Where the index holds content ids and digests: each a query for a row
/// whose value begins with `?1` (bare) or `?2` (after `sha256:`), and the
/// table it reads. Every table of the index is either here or listed, with
/// why, as holding none (the test `every_table_is_searched_or_holds_no_hash`),
/// so a table added later cannot be missed (AL-P11).
const HASH_COLUMNS: &[(&str, &str)] = &[
    (
        "artifacts",
        "SELECT 1 FROM artifacts WHERE content_hash LIKE ?1 OR content_hash LIKE ?2 LIMIT 1",
    ),
    (
        "lineage_edges",
        "SELECT 1 FROM lineage_edges WHERE input_hash LIKE ?1 OR input_hash LIKE ?2
                                     OR output_hash LIKE ?1 OR output_hash LIKE ?2 LIMIT 1",
    ),
    (
        "artifact_digests",
        "SELECT 1 FROM artifact_digests WHERE content_hash LIKE ?1 OR content_hash LIKE ?2
                                       OR file_sha256 LIKE ?1 OR file_sha256 LIKE ?2 LIMIT 1",
    ),
    (
        "custody_reads",
        "SELECT 1 FROM custody_reads WHERE kind IN ('hash', 'model')
                                       AND (value LIKE ?1 OR value LIKE ?2) LIMIT 1",
    ),
    (
        "custody_grants",
        "SELECT 1 FROM custody_grants WHERE kind IN ('hash', 'sha256')
                                        AND (value LIKE ?1 OR value LIKE ?2) LIMIT 1",
    ),
    (
        "runs",
        "SELECT 1 FROM runs WHERE config_fingerprint LIKE ?1 OR config_fingerprint LIKE ?2
                     LIMIT 1",
    ),
    (
        "artifact_digests_known",
        "SELECT 1 FROM artifact_digests_known WHERE content_hash LIKE ?1 OR content_hash LIKE ?2
                     LIMIT 1",
    ),
    (
        "partition_status",
        "SELECT 1 FROM partition_status
                     WHERE input_fingerprint LIKE ?1 OR input_fingerprint LIKE ?2 LIMIT 1",
    ),
    (
        "custody_inputs",
        "SELECT 1 FROM custody_inputs, json_each(custody_inputs.reads) AS r
                     WHERE json_extract(r.value, '$[1].kind') IN ('hash', 'model')
                       AND (json_extract(r.value, '$[1].value') LIKE ?1
                            OR json_extract(r.value, '$[1].value') LIKE ?2) LIMIT 1",
    ),
];

impl LineageDb {
    /// Whether `prefix` (hex, any case) begins a content id or digest the
    /// index holds anywhere, bare or after `sha256:`: an artifact, either end
    /// of an edge, a file digest, a hash or model a run read (its custody
    /// record's reads and grants), or a configuration fingerprint. Text that
    /// is not hex begins none. What an export
    /// withholds a token for (docs/EXPORT_BOUNDARY.md §7.2); a table an older
    /// index lacks holds nothing.
    ///
    /// It also searches the hashes and models a job's runtime additions
    /// read, partition input fingerprints and the content ids whose file
    /// lists are known (AL-P11).
    pub(crate) fn names_hash_prefix(&self, prefix: &str) -> Result<bool> {
        let prefix = prefix.to_ascii_lowercase();
        // Hex only, so `LIKE` sees no `%` or `_`.
        if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(false);
        }
        let (bare, tagged) = (format!("{prefix}%"), format!("sha256:{prefix}%"));
        for (table, sql) in HASH_COLUMNS {
            let present = self
                .conn
                .query_row(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
                    params![table],
                    |_| Ok(()),
                )
                .optional()
                .map_err(|e| TrainError::other(format!("hash prefix tables: {e}")))?
                .is_some();
            if !present {
                continue;
            }
            let found = self
                .conn
                .query_row(sql, params![bare, tagged], |_| Ok(()))
                .optional()
                .map_err(|e| TrainError::other(format!("hash prefix in {table}: {e}")))?;
            if found.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Walk the lineage UPSTREAM from a full content hash: this artifact, then
    /// the input that produced it, recursively, each annotated with its run's
    /// provenance. Cycle-guarded. The first step is the queried artifact.
    ///
    /// SINGLE-INPUT walk: at a fan-in (merge) stage with multiple input edges
    /// this follows ONE (the primary). BLUT plans are predominantly linear
    /// (corpus→train→gate); a full multi-branch `trace_all` is a future add.
    ///
    /// Bytes no indexed artifact holds end the walk and are never a step; a
    /// step whose run is not indexed has no run. A local view ([`LocalOnly`]):
    /// the export builds its own ([`crate::export::cloud::trace`]).
    pub fn trace(&self, _: LocalOnly, content_hash: &str) -> Result<Vec<TraceStep>> {
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut current = content_hash.to_lowercase();
        while seen.insert(current.clone()) {
            // The artifact row this content hash is attributed to.
            let Some(artifact) = self.artifact_by_hash(&current)? else {
                break;
            };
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
    pub(crate) fn artifact_by_hash(&self, content_hash: &str) -> Result<Option<ArtifactRow>> {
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
    /// truly cycle, but a corrupt db must not loop). A local view
    /// ([`LocalOnly`]): the export builds its own
    /// ([`crate::export::cloud::graph`]).
    pub fn graph_upstream(
        &self,
        _: LocalOnly,
        hash: &str,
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
    /// the same rows yields a byte-identical `card_hash`). `None` for an
    /// unknown hash. A local view ([`LocalOnly`]): the export builds its own
    /// ([`crate::export::cloud::card`]).
    pub fn model_card(
        &self,
        local: LocalOnly,
        hash: &str,
    ) -> Result<Option<crate::lineage_report::ModelCard>> {
        let root = hash.to_lowercase();
        let graph = self.graph_upstream(local, &root)?;
        // The model's own node must be present and indexed to build a card.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custody::{CustodyRecordV2, Grant, Read, VerdictWord};

    const JOB: &str = "20261224-000000-000000001";

    /// An index holding every table a current binary writes.
    fn full_index() -> (tempfile::TempDir, LineageDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = LineageDb::open_at(dir.path().join("lineage.db")).unwrap();
        db.mirror_custody_inputs(JOB, &[], &[]).unwrap();
        (dir, db)
    }

    /// The tables that hold no content id or digest of data, and why. A
    /// table's free text (a run's own arguments, its parameters) is what an
    /// export judges, not what it judges against: every hex token of an
    /// Open run would match its own arguments.
    const HOLD_NO_HASH: &[(&str, &str)] = &[
        ("metrics", "metric names and values"),
        ("gauges", "host and GPU readings"),
        ("params", "a run's own parameter values, as text"),
        ("node_stages", "stage names"),
        ("run_custody", "scan flags and a class word"),
        (
            "run_reads",
            "no longer written (custody records replaced the scan); its legacy \
             `hex` rows are a run's own argument tokens",
        ),
        (
            "custody_records",
            "digests of a job's own custody files, which no view names",
        ),
        ("custody_pending", "job ids"),
    ];

    /// AL-P11: every table of the index is searched for a hash prefix or
    /// is listed as holding none, and neither list names a table that is
    /// not there.
    #[test]
    fn every_table_is_searched_or_holds_no_hash() {
        let (_dir, db) = full_index();
        let mut stmt = db
            .conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table'
                 AND name NOT LIKE 'sqlite_%' ORDER BY 1",
            )
            .unwrap();
        let tables: Vec<String> = stmt
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect();
        for table in ["custody_inputs", "custody_pending", "runs"] {
            assert!(tables.iter().any(|t| t == table), "{table}: {tables:?}");
        }
        let searched = |table: &str| HASH_COLUMNS.iter().any(|(t, _)| *t == table);
        let none = |table: &str| HOLD_NO_HASH.iter().any(|(t, _)| *t == table);
        let unclassified: Vec<&String> = tables
            .iter()
            .filter(|table| !searched(table) && !none(table))
            .collect();
        assert!(
            unclassified.is_empty(),
            "classify each in HASH_COLUMNS or HOLD_NO_HASH: {unclassified:?}"
        );
        for (table, _) in HASH_COLUMNS.iter().chain(HOLD_NO_HASH) {
            assert!(tables.iter().any(|t| t == table), "{table} is not a table");
            assert!(!(searched(table) && none(table)), "{table} is in both");
        }
    }

    /// AL-P11: a hash or model a custody record reads, one it is granted,
    /// one a runtime addition reads, an input fingerprint and a content id
    /// whose file list is known are each found by a prefix, bare or after
    /// `sha256:`, in any case. A hash spelled only inside a path read is
    /// not one.
    #[test]
    fn the_custody_tables_hashes_are_found_by_their_prefix() {
        let (_dir, db) = full_index();
        let hex = |c: char| c.to_string().repeat(64);
        let record = CustodyRecordV2 {
            schema: crate::custody::CUSTODY_SCHEMA_V2.into(),
            judge: crate::custody::JUDGE_VERSION,
            resolver: crate::custody::RESOLVER_VERSION,
            job_id: JOB.into(),
            tenant: "research/dev".into(),
            minted_unix: 0,
            verdict: VerdictWord::Open,
            reasons: Vec::new(),
            base: Default::default(),
            inputs_digest: "0".repeat(64),
            grants: vec![
                Grant::Record {
                    id: "id-r".into(),
                    sha256: hex('3'),
                },
                Grant::Hash {
                    h: format!("sha256:{}", hex('4')),
                    via_job: String::new(),
                },
            ],
            reads: vec![
                Read::Hash { value: hex('1') },
                Read::Model {
                    value: hex('2').to_ascii_uppercase(),
                },
                Read::Path {
                    value: format!("/srv/{}/x", hex('a')).into(),
                    stat: None,
                },
            ],
            restriction_epoch: 0,
        };
        db.mirror_custody(&record, &hex('0'), VerdictWord::Open)
            .unwrap();
        db.mirror_custody_inputs(
            JOB,
            &[hex('b')],
            &[
                (
                    "spawn-1/0/data/reads/0".into(),
                    Read::Hash { value: hex('5') },
                ),
                (
                    "spawn-1/0/ckpt/reads/0".into(),
                    Read::Model {
                        value: format!("sha256:{}", hex('6')),
                    },
                ),
            ],
        )
        .unwrap();
        db.conn
            .execute(
                "INSERT INTO partition_status (tenant, recipe, partition_set, partition_key, \
                 job_id, outcome, resolved_args_json, input_fingerprint, recorded_unix) \
                 VALUES ('t', 'r', 's', 'k', ?1, 'ok', '{}', ?2, 0)",
                params![JOB, hex('7')],
            )
            .unwrap();
        db.conn
            .execute(
                "INSERT INTO artifact_digests_known (content_hash) VALUES (?1)",
                params![hex('8')],
            )
            .unwrap();
        for c in ['1', '2', '3', '4', '5', '6', '7', '8'] {
            let prefix = &hex(c)[..12];
            assert!(db.names_hash_prefix(prefix).unwrap(), "{c}");
            assert!(
                db.names_hash_prefix(&prefix.to_ascii_uppercase()).unwrap(),
                "{c}"
            );
        }
        for c in ['a', 'b', '9'] {
            assert!(!db.names_hash_prefix(&hex(c)[..12]).unwrap(), "{c}");
        }
    }
}
