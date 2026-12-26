// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading metrics, params and results back out of the index.

use super::*;

impl LineageDb {
    /// The FINAL value of `metric` for a job (max `step`), across all its nodes —
    /// the headline number `blut compare` shows. `None` if the metric was never
    /// recorded for the job.
    pub fn final_metric(&self, job_id: &str, metric: &str) -> Result<Option<f64>> {
        self.conn
            .query_row(
                // `step = -1` is the explicit FINAL marker (NOT the max step — a
                // metric can collapse after its peak, so the largest step value
                // is not the final one).
                "SELECT value FROM metrics WHERE job_id=?1 AND metric=?2 AND step=-1 LIMIT 1",
                params![job_id, metric],
                |r| r.get::<_, f64>(0),
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(TrainError::other(format!("final_metric: {other}"))),
            })
    }

    /// Every metric's FINAL value for a job (`step = -1`), across its nodes —
    /// the `(metric, value)` panel `blut compare` shows. Aggregated MAX per
    /// metric so a multi-node job reports one headline per metric.
    pub fn final_metrics(&self, job_id: &str) -> Result<Vec<(String, f64)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT metric, MAX(value) FROM metrics WHERE job_id=?1 AND step=-1
                 GROUP BY metric ORDER BY metric",
            )
            .map_err(|e| TrainError::other(format!("final_metrics prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| TrainError::other(format!("final_metrics query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("final_metrics collect: {e}")))
    }

    /// [`Self::final_metrics`] drawn only from rows an export may read: none
    /// drawn from a line marked restricted, nor from a track record written
    /// before the engine kept that mark (docs/EXPORT_BOUNDARY.md §9). An
    /// index that has no `restricted` column yet (opened read-only before an
    /// open for writing migrated it) gives none. The local views keep
    /// [`Self::final_metrics`].
    pub fn open_final_metrics(&self, job_id: &str) -> Result<Vec<(String, f64)>> {
        Ok(self
            .open_finals(job_id)?
            .into_iter()
            .fold(
                std::collections::BTreeMap::<String, f64>::new(),
                |mut best, (metric, _, value)| {
                    best.entry(metric)
                        .and_modify(|v| *v = v.max(value))
                        .or_insert(value);
                    best
                },
            )
            .into_iter()
            .collect())
    }

    /// [`Self::headline_metrics`] drawn only from rows an export may read
    /// ([`Self::open_final_metrics`]).
    pub fn open_headline_metrics(&self, job_id: &str) -> Result<Vec<(String, f64)>> {
        let Some((_, nodes)) = crate::hpo::results::job_headline_trial(job_id) else {
            return self.open_final_metrics(job_id);
        };
        let mut best: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        for (metric, node, value) in self.open_finals(job_id)? {
            if !nodes.iter().any(|n| i64::from(*n) == node) {
                continue;
            }
            best.entry(metric)
                .and_modify(|v| *v = v.max(value))
                .or_insert(value);
        }
        Ok(best.into_iter().collect())
    }

    /// Every unrestricted FINAL row of a job, as `(metric, node, value)`.
    fn open_finals(&self, job_id: &str) -> Result<Vec<(String, i64, f64)>> {
        if !self.has_column("metrics", "restricted")? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT metric, node_idx, value FROM metrics
                 WHERE job_id=?1 AND step=-1 AND restricted=0 ORDER BY metric",
            )
            .map_err(|e| TrainError::other(format!("open_finals prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| TrainError::other(format!("open_finals query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("open_finals collect: {e}")))
    }

    /// A run's headline metrics for a comparison. For an ordinary run that is
    /// [`Self::final_metrics`]. For an HPO search it is the final values of the
    /// best completed trial's nodes only: the job-wide aggregate mixes trials
    /// (the max of every trial's loss, the cost of a stopped trial), which is
    /// not a property of the search.
    pub fn headline_metrics(&self, job_id: &str) -> Result<Vec<(String, f64)>> {
        match crate::hpo::results::job_headline_trial(job_id) {
            Some((_, nodes)) => self.final_metrics_for_nodes(job_id, &nodes),
            None => self.final_metrics(job_id),
        }
    }

    /// [`Self::final_metrics`] restricted to the nodes at topo positions
    /// `nodes` (MAX per metric across them).
    pub fn final_metrics_for_nodes(
        &self,
        job_id: &str,
        nodes: &[u32],
    ) -> Result<Vec<(String, f64)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT metric, node_idx, value FROM metrics WHERE job_id=?1 AND step=-1
                 ORDER BY metric",
            )
            .map_err(|e| TrainError::other(format!("final_metrics_for_nodes prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| TrainError::other(format!("final_metrics_for_nodes query: {e}")))?;
        let mut best: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        for row in rows {
            let (metric, node, value) =
                row.map_err(|e| TrainError::other(format!("final_metrics_for_nodes row: {e}")))?;
            if !nodes.iter().any(|n| i64::from(*n) == node) {
                continue;
            }
            best.entry(metric)
                .and_modify(|v| *v = v.max(value))
                .or_insert(value);
        }
        Ok(best.into_iter().collect())
    }

    /// The per-step TRAJECTORY of `metric` for a job (real samples, `step >= 0`),
    /// ordered by step — for `blut results` (ADR 0156 A3). Excludes the `step = -1`
    /// final marker so the series is the live curve, not the headline.
    ///
    /// Job-level aggregate (no `node_idx` filter), consistent with `final_metrics`:
    /// a single train node emits the headline (val_r), so this is the curve as
    /// the run reports it. A future multi-node-per-metric layout would interleave
    /// samples — add a `node_idx` clause then.
    pub fn metric_series(&self, job_id: &str, metric: &str) -> Result<Vec<(i64, f64)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT step, value FROM metrics
                 WHERE job_id=?1 AND metric=?2 AND step>=0 ORDER BY step",
            )
            .map_err(|e| TrainError::other(format!("metric_series prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id, metric], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| TrainError::other(format!("metric_series query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("metric_series collect: {e}")))
    }

    /// [`metric_series`](Self::metric_series) of one plan node. A job whose
    /// nodes report the same metric has one curve per node.
    pub fn metric_series_node(
        &self,
        job_id: &str,
        node_idx: i64,
        metric: &str,
    ) -> Result<Vec<(i64, f64)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT step, value FROM metrics
                 WHERE job_id=?1 AND node_idx=?2 AND metric=?3 AND step>=0 ORDER BY step",
            )
            .map_err(|e| TrainError::other(format!("metric_series_node prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id, node_idx, metric], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| TrainError::other(format!("metric_series_node query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("metric_series_node collect: {e}")))
    }

    /// [`Self::metric_series_node`] drawn only from rows an export may read
    /// ([`Self::open_final_metrics`]).
    pub fn open_metric_series_node(
        &self,
        job_id: &str,
        node_idx: i64,
        metric: &str,
    ) -> Result<Vec<(i64, f64)>> {
        if !self.has_column("metrics", "restricted")? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT step, value FROM metrics WHERE job_id=?1 AND node_idx=?2 AND metric=?3
                 AND step>=0 AND restricted=0 ORDER BY step",
            )
            .map_err(|e| TrainError::other(format!("open_metric_series_node prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id, node_idx, metric], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| TrainError::other(format!("open_metric_series_node query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("open_metric_series_node collect: {e}")))
    }

    /// Idempotent bulk upsert of a job's parameters (EX-track-store) in one
    /// transaction. A later row for the same node, key and origin replaces an
    /// earlier one.
    pub fn record_params(&self, rows: &[ParamRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| TrainError::other(format!("params tx: {e}")))?;
        for p in rows {
            tx.execute(
                "INSERT OR REPLACE INTO params (job_id, node_idx, key, origin, stage, value)
                 VALUES (?1,?2,?3,?4,?5,?6)",
                params![p.job_id, p.node_idx, p.key, p.origin, p.stage, p.value],
            )
            .map_err(|e| TrainError::other(format!("record param {}: {e}", p.key)))?;
        }
        tx.commit()
            .map_err(|e| TrainError::other(format!("params commit: {e}")))?;
        Ok(())
    }

    /// A job's parameters, by node, key and origin. Empty for a job that
    /// recorded none, and for an index written before the params table.
    pub fn params(&self, job_id: &str) -> Result<Vec<ParamRow>> {
        if !self.has_table("params")? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT job_id, node_idx, key, value, origin, stage FROM params
                 WHERE job_id=?1 ORDER BY node_idx, key, origin",
            )
            .map_err(|e| TrainError::other(format!("params prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok(ParamRow {
                    job_id: r.get(0)?,
                    node_idx: r.get(1)?,
                    key: r.get(2)?,
                    value: r.get(3)?,
                    origin: r.get(4)?,
                    stage: r.get(5)?,
                })
            })
            .map_err(|e| TrainError::other(format!("params query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("params collect: {e}")))
    }

    /// Record the stage of each of a job's nodes, `(node_idx, stage)`.
    pub fn record_node_stages(&self, job_id: &str, stages: &[(i64, String)]) -> Result<()> {
        if stages.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| TrainError::other(format!("node_stages tx: {e}")))?;
        for (node_idx, stage) in stages {
            tx.execute(
                "INSERT OR REPLACE INTO node_stages (job_id, node_idx, stage) VALUES (?1,?2,?3)",
                params![job_id, node_idx, stage],
            )
            .map_err(|e| TrainError::other(format!("record node stage {node_idx}: {e}")))?;
        }
        tx.commit()
            .map_err(|e| TrainError::other(format!("node_stages commit: {e}")))?;
        Ok(())
    }

    /// [`metric_series`](Self::metric_series) of the nodes of stage `stage`:
    /// `(node_idx, step, value)`, by node then step. Empty for an index
    /// written before the stage table.
    pub fn metric_series_stage(
        &self,
        job_id: &str,
        stage: &str,
        metric: &str,
    ) -> Result<Vec<(i64, i64, f64)>> {
        if !self.has_table("node_stages")? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT m.node_idx, m.step, m.value FROM metrics m
                 JOIN node_stages s ON s.job_id = m.job_id AND s.node_idx = m.node_idx
                 WHERE m.job_id=?1 AND s.stage=?2 AND m.metric=?3 AND m.step>=0
                 ORDER BY m.node_idx, m.step",
            )
            .map_err(|e| TrainError::other(format!("metric_series_stage prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id, stage, metric], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| TrainError::other(format!("metric_series_stage query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("metric_series_stage collect: {e}")))
    }

    /// [`final_metrics`](Self::final_metrics) of the nodes of stage `stage`
    /// (MAX per metric across them).
    pub fn final_metrics_stage(&self, job_id: &str, stage: &str) -> Result<Vec<(String, f64)>> {
        if !self.has_table("node_stages")? {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT m.metric, MAX(m.value) FROM metrics m
                 JOIN node_stages s ON s.job_id = m.job_id AND s.node_idx = m.node_idx
                 WHERE m.job_id=?1 AND s.stage=?2 AND m.step=-1
                 GROUP BY m.metric ORDER BY m.metric",
            )
            .map_err(|e| TrainError::other(format!("final_metrics_stage prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id, stage], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(|e| TrainError::other(format!("final_metrics_stage query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("final_metrics_stage collect: {e}")))
    }

    /// Whether `table` has `column` (a read-only open is never migrated).
    fn has_column(&self, table: &str, column: &str) -> Result<bool> {
        super::table_has_column(&self.conn, table, column)
    }

    /// Whether the index has table `name` (a read-only open of an older index
    /// may not).
    fn has_table(&self, name: &str) -> Result<bool> {
        self.conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1",
                params![name],
                |_| Ok(()),
            )
            .optional()
            .map(|found| found.is_some())
            .map_err(|e| TrainError::other(format!("find table {name}: {e}")))
    }

    /// The BEST (peak) value of `metric` over the real trajectory (`step >= 0`) —
    /// the best-EVER, distinct from `final_metric`'s ended value (which can collapse
    /// after the peak). `maximize` picks MAX else MIN; ties → earliest step. `None`
    /// if the metric was never sampled. Job-level aggregate (no `node_idx` filter),
    /// consistent with `metric_series` / `final_metrics`.
    pub fn best_metric(
        &self,
        job_id: &str,
        metric: &str,
        maximize: bool,
    ) -> Result<Option<(i64, f64)>> {
        let sql = if maximize {
            "SELECT step, value FROM metrics
             WHERE job_id=?1 AND metric=?2 AND step>=0 ORDER BY value DESC, step ASC LIMIT 1"
        } else {
            "SELECT step, value FROM metrics
             WHERE job_id=?1 AND metric=?2 AND step>=0 ORDER BY value ASC, step ASC LIMIT 1"
        };
        self.conn
            .query_row(sql, params![job_id, metric], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(TrainError::other(format!("best_metric: {other}"))),
            })
    }

    /// The TERMINAL artifact (highest `stage_idx`) for a job — its `sidecar_path`
    /// holds the produced ckpt's location. `None` if no artifacts were recorded.
    pub fn terminal_artifact(&self, job_id: &str) -> Result<Option<ArtifactRow>> {
        self.conn
            .query_row(
                "SELECT job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                        sidecar_path, produced_unix
                 FROM artifacts WHERE job_id=?1 ORDER BY stage_idx DESC LIMIT 1",
                params![job_id],
                |r| {
                    Ok(ArtifactRow {
                        job_id: r.get(0)?,
                        stage_idx: r.get(1)?,
                        stage_name: r.get(2)?,
                        content_hash: r.get(3)?,
                        kind: r.get(4)?,
                        schema_ver: r.get(5)?,
                        sidecar_path: r.get(6)?,
                        produced_unix: r.get(7)?,
                    })
                },
            )
            .map(Some)
            .or_else(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                other => Err(TrainError::other(format!("terminal_artifact: {other}"))),
            })
    }

    /// Newest measured artifact timestamp for a run. SLA freshness uses this
    /// explicit lineage measurement; `None` remains unmeasured and therefore
    /// fails a configured freshness gate instead of being guessed from mtime.
    pub fn freshest_artifact_unix(&self, job_id: &str) -> Result<Option<i64>> {
        self.conn
            .query_row(
                "SELECT MAX(produced_unix) FROM artifacts WHERE job_id=?1",
                params![job_id],
                |row| row.get(0),
            )
            .map_err(|error| TrainError::other(format!("freshest_artifact_unix: {error}")))
    }

    /// Top runs by their FINAL `metric` value (HPO ranking / leaderboard) — the
    /// `step = -1` row per (job, node), so an overfit run that peaked then
    /// collapsed ranks by where it ENDED, not its best-ever intermediate.
    /// Ordered `DESC` when `maximize`, else `ASC`. Returns `(job_id, node_idx,
    /// final_value)` best-first, capped at `limit`.
    pub fn top_runs_by_metric(
        &self,
        metric: &str,
        maximize: bool,
        limit: usize,
    ) -> Result<Vec<(String, i64, f64)>> {
        // Static SQL per direction (no `format!` into a query) — clearer + leaves
        // no injection-shaped pattern to copy.
        let sql = if maximize {
            "SELECT job_id, node_idx, value FROM metrics
             WHERE metric=?1 AND step=-1 ORDER BY value DESC LIMIT ?2"
        } else {
            "SELECT job_id, node_idx, value FROM metrics
             WHERE metric=?1 AND step=-1 ORDER BY value ASC LIMIT ?2"
        };
        let mut stmt = self
            .conn
            .prepare(sql)
            .map_err(|e| TrainError::other(format!("top_runs_by_metric prepare: {e}")))?;
        let rows = stmt
            .query_map(params![metric, limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, f64>(2)?,
                ))
            })
            .map_err(|e| TrainError::other(format!("top_runs_by_metric query: {e}")))?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| TrainError::other(format!("top_runs_by_metric collect: {e}")))
    }

    /// The first-class GPU-saturation summary for a job (owner directive): mean
    /// `gpu_util` + the fraction of samples below `util_floor` (wasted GPU).
    /// `None` if the run recorded no gauge samples with a `gpu_util`.
    pub fn gpu_saturation(&self, job_id: &str, util_floor: f64) -> Result<Option<GpuSaturation>> {
        let row = self
            .conn
            .query_row(
                "SELECT COUNT(*), AVG(gpu_util),
                        AVG(CASE WHEN gpu_util < ?2 THEN 1.0 ELSE 0.0 END)
                 FROM gauges WHERE job_id=?1 AND gpu_util IS NOT NULL",
                params![job_id, util_floor],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, Option<f64>>(1)?,
                        r.get::<_, Option<f64>>(2)?,
                    ))
                },
            )
            .map_err(|e| TrainError::other(format!("gpu_saturation: {e}")))?;
        match row {
            (n, Some(mean), Some(wasted)) if n > 0 => Ok(Some(GpuSaturation {
                samples: n as usize,
                saturation: mean,
                wasted,
            })),
            _ => Ok(None),
        }
    }

    /// Artifacts whose content hash starts with `prefix` (the `trace` key).
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn find_artifacts(&self, prefix: &str) -> Result<Vec<ArtifactRow>> {
        let like = format!("{}%", prefix.to_lowercase());
        let mut stmt = self
            .conn
            .prepare(
                "SELECT job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                        sidecar_path, produced_unix
                 FROM artifacts WHERE content_hash LIKE ?1
                 ORDER BY reused ASC, produced_unix DESC",
            )
            .map_err(|e| TrainError::other(format!("prepare find_artifacts: {e}")))?;
        let rows = stmt
            .query_map(params![like], row_to_artifact)
            .map_err(|e| TrainError::other(format!("query find_artifacts: {e}")))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("collect find_artifacts: {e}")))?;
        Ok(rows)
    }

    /// FRESHNESS (Phase G): was a job built by a different engine commit than
    /// the running binary? Every stage cache key folds in the engine build
    /// commit (`BLUT_GIT_HASH`), so a different commit means a re-run
    /// re-executes every stage. This surfaces that verdict without re-running,
    /// by comparing the build commit recorded at launch (the job's
    /// `provenance.json`) with this binary's.
    ///
    /// It used to compare `git rev-parse HEAD` of the directory the run was
    /// indexed from with that of the current directory. Those are not part of
    /// the cache key, so the verdict depended on where you stood: it reported
    /// `Stale` for a run that a re-run then served entirely from cache.
    pub fn code_freshness(&self, job_id: &str) -> Result<CodeFreshness> {
        let recorded = crate::jobs::read_provenance(job_id)?.map(|p| p.blut_build);
        Ok(freshness_verdict(
            recorded.filter(|h| is_known_build(h)),
            Some(env!("BLUT_GIT_HASH").to_string()).filter(|h| is_known_build(h)),
        ))
    }
}
