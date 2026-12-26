// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Writing runs, artifacts, edges, metrics and gauges into the index.

use super::*;

impl LineageDb {
    /// Idempotent upsert of a run row (re-ingest = no-op-equivalent overwrite).
    pub fn record_run(&self, r: &RunRow) -> Result<()> {
        let incoming_tenant = if r.tenant.is_empty() {
            "default"
        } else {
            r.tenant.as_str()
        };
        if r.experiment
            .as_deref()
            .is_some_and(|name| !crate::experiment_registry::is_safe_experiment_name(name))
        {
            return Err(TrainError::other(format!(
                "record run {}: invalid experiment name",
                r.job_id
            )));
        }
        let incoming_args: Option<serde_json::Value> = r
            .args_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| {
                TrainError::other(format!(
                    "record run {}: incoming args_json is malformed: {e}",
                    r.job_id
                ))
            })?;
        if let Some(existing) = self.get_run(&r.job_id)? {
            let existing_tenant = if existing.tenant.is_empty() {
                "default"
            } else {
                existing.tenant.as_str()
            };
            if existing_tenant != incoming_tenant {
                return Err(TrainError::other(format!(
                    "record run {} refused: tenant is immutable ('{}' != '{}')",
                    r.job_id, existing_tenant, incoming_tenant
                )));
            }
            if existing.recipe != r.recipe {
                return Err(TrainError::other(format!(
                    "record run {} refused: recipe is immutable ('{}' != '{}')",
                    r.job_id, existing.recipe, r.recipe
                )));
            }
            if let (Some(current), Some(incoming)) = (&existing.experiment, &r.experiment)
                && current != incoming
            {
                return Err(TrainError::other(format!(
                    "record run {} refused: experiment is immutable ('{}' != '{}')",
                    r.job_id, current, incoming
                )));
            }
            if let (Some(current), Some(incoming)) = (&existing.args_json, &incoming_args) {
                let current: serde_json::Value = serde_json::from_str(current).map_err(|e| {
                    TrainError::other(format!(
                        "record run {}: stored args_json is malformed: {e}",
                        r.job_id
                    ))
                })?;
                if &current != incoming {
                    return Err(TrainError::other(format!(
                        "record run {} refused: canonical recipe args are immutable",
                        r.job_id
                    )));
                }
            }
        }
        self.conn
            .execute(
                "INSERT INTO runs (job_id, recipe, config_fingerprint, git_sha,
                    started_unix, ended_unix, outcome, host, gpu_name, ram_gib, vram_mib,
                    tenant, experiment, args_json)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)
                 ON CONFLICT(job_id) DO UPDATE SET
                    recipe=runs.recipe,
                    config_fingerprint=COALESCE(excluded.config_fingerprint, runs.config_fingerprint),
                    git_sha=COALESCE(excluded.git_sha, runs.git_sha),
                    started_unix=COALESCE(excluded.started_unix, runs.started_unix),
                    ended_unix=COALESCE(excluded.ended_unix, runs.ended_unix),
                    outcome=COALESCE(excluded.outcome, runs.outcome),
                    host=COALESCE(excluded.host, runs.host),
                    gpu_name=COALESCE(excluded.gpu_name, runs.gpu_name),
                    ram_gib=COALESCE(excluded.ram_gib, runs.ram_gib),
                    vram_mib=COALESCE(excluded.vram_mib, runs.vram_mib),
                    tenant=runs.tenant,
                    experiment=COALESCE(runs.experiment, excluded.experiment),
                    args_json=COALESCE(runs.args_json, excluded.args_json)",
                params![
                    r.job_id, r.recipe, r.config_fingerprint, r.git_sha, r.started_unix,
                    r.ended_unix, r.outcome, r.host, r.gpu_name, r.ram_gib, r.vram_mib,
                    incoming_tenant,
                    r.experiment,
                    r.args_json,
                ],
            )
            .map_err(|e| TrainError::other(format!("record run {}: {e}", r.job_id)))?;
        Ok(())
    }

    /// Idempotent upsert of an artifact row (keyed by job_id+stage_idx).
    /// Always a FULL row (built from the sidecar), so `INSERT OR REPLACE` is a
    /// safe overwrite. `content_hash` is lowercased so `=`/`trace` lookups stay
    /// consistent with the case-insensitive `find_artifacts` LIKE.
    pub fn record_artifact(&self, a: &ArtifactRow) -> Result<()> {
        let content_hash = a.content_hash.to_lowercase();
        self.conn
            .execute(
                "INSERT OR REPLACE INTO artifacts
                    (job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                     sidecar_path, produced_unix)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
                params![
                    a.job_id,
                    a.stage_idx,
                    a.stage_name,
                    content_hash,
                    a.kind,
                    a.schema_ver,
                    a.sidecar_path,
                    a.produced_unix
                ],
            )
            .map_err(|e| TrainError::other(format!("record artifact {}: {e}", a.content_hash)))?;
        Ok(())
    }

    /// Record whether a job served its `stage_idx` artifact from cache (`true`)
    /// or produced it. Call after [`record_artifact`](Self::record_artifact),
    /// whose upsert resets the flag.
    pub(crate) fn mark_artifact_reused(
        &self,
        job_id: &str,
        stage_idx: i64,
        reused: bool,
    ) -> Result<()> {
        self.conn
            .execute(
                "UPDATE artifacts SET reused = ?3 WHERE job_id = ?1 AND stage_idx = ?2",
                params![job_id, stage_idx, i64::from(reused)],
            )
            .map_err(|e| TrainError::other(format!("mark artifact reuse: {e}")))?;
        Ok(())
    }

    /// Idempotent upsert of a lineage edge. Hashes lowercased so the upstream
    /// `trace` walk (which lowercases) matches `artifact_by_hash`'s `=` lookup.
    /// The `input_hash` is a fold of (parent `output_hash`es + data-source
    /// content hashes), so this two-hash edge encodes BOTH the parent edge and
    /// the data dependency; code provenance lives on `runs.git_sha`. See the
    /// `lineage_edges` CREATE comment for the full (data, code, parent) mapping.
    pub fn record_edge(&self, edge: &EdgeRow) -> Result<()> {
        let (input_hash, output_hash) = (
            edge.input_hash.to_lowercase(),
            edge.output_hash.to_lowercase(),
        );
        self.conn
            .execute(
                "INSERT OR REPLACE INTO lineage_edges (job_id, to_idx, input_hash, output_hash)
                 VALUES (?1,?2,?3,?4)",
                params![edge.job_id, edge.to_idx, input_hash, output_hash],
            )
            .map_err(|err| TrainError::other(format!("record edge {}: {err}", edge.job_id)))?;
        Ok(())
    }

    /// Idempotent bulk upsert of metric samples (E1) in one transaction.
    pub fn record_metrics(&self, rows: &[MetricRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| TrainError::other(format!("metrics tx: {e}")))?;
        for m in rows {
            tx.execute(
                "INSERT OR REPLACE INTO metrics
                     (job_id, node_idx, step, metric, value, wall_unix, restricted)
                 VALUES (?1,?2,?3,?4,?5,?6,?7)",
                params![
                    m.job_id,
                    m.node_idx,
                    m.step,
                    m.metric,
                    m.value,
                    m.wall_unix,
                    m.restricted
                ],
            )
            .map_err(|e| TrainError::other(format!("record metric {}: {e}", m.metric)))?;
        }
        tx.commit()
            .map_err(|e| TrainError::other(format!("metrics commit: {e}")))?;
        Ok(())
    }

    /// Idempotent bulk upsert of gauge samples (E2) in one transaction.
    pub fn record_gauges(&self, rows: &[GaugeRow]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| TrainError::other(format!("gauges tx: {e}")))?;
        for g in rows {
            tx.execute(
                "INSERT OR REPLACE INTO gauges
                    (job_id, node_idx, wall_unix, gpu_util, gpu_mem_mib, gpu_temp_c,
                     gpu_power_w, host_ram_mib, host_disk_free_mib)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                params![
                    g.job_id,
                    g.node_idx,
                    g.wall_unix,
                    g.gpu_util,
                    g.gpu_mem_mib,
                    g.gpu_temp_c,
                    g.gpu_power_w,
                    g.host_ram_mib,
                    g.host_disk_free_mib
                ],
            )
            .map_err(|e| TrainError::other(format!("record gauge {}: {e}", g.job_id)))?;
        }
        tx.commit()
            .map_err(|e| TrainError::other(format!("gauges commit: {e}")))?;
        Ok(())
    }
}
