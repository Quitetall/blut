// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The partition-status matrix (ADR 0101).

use super::*;

impl LineageDb {
    /// Upsert the latest derived partition materialization. Older concurrent
    /// completions cannot overwrite a newer row.
    pub fn record_partition_status(&self, row: &PartitionStatusRow) -> Result<()> {
        let args: serde_json::Value =
            serde_json::from_str(&row.resolved_args_json).map_err(|e| {
                TrainError::other(format!(
                    "record partition status {}/{} {}: malformed resolved args: {e}",
                    row.recipe, row.partition_set, row.partition_key
                ))
            })?;
        let canonical_args = serde_json::to_string(&args)
            .map_err(|e| TrainError::other(format!("canonicalize partition args: {e}")))?;
        self.conn
            .execute(
                "INSERT INTO partition_status
                    (tenant, recipe, partition_set, partition_key, job_id, outcome,
                     resolved_args_json, input_fingerprint, recorded_unix)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)
                 ON CONFLICT(tenant, recipe, partition_set, partition_key) DO UPDATE SET
                    job_id=excluded.job_id,
                    outcome=excluded.outcome,
                    resolved_args_json=excluded.resolved_args_json,
                    input_fingerprint=excluded.input_fingerprint,
                    recorded_unix=excluded.recorded_unix
                 WHERE excluded.recorded_unix >= partition_status.recorded_unix",
                params![
                    row.tenant,
                    row.recipe,
                    row.partition_set,
                    row.partition_key,
                    row.job_id,
                    row.outcome,
                    canonical_args,
                    row.input_fingerprint,
                    row.recorded_unix,
                ],
            )
            .map_err(|e| TrainError::other(format!("record partition status: {e}")))?;
        Ok(())
    }

    /// Replace one disposable projection row from the canonical append-only
    /// partition log. Unlike [`Self::record_partition_status`], this does not
    /// compare timestamps: an index row can be corrupt or clock-skewed into
    /// the future, but it must never outrank canonical JSONL history.
    pub(crate) fn reconcile_partition_status(&self, row: &PartitionStatusRow) -> Result<()> {
        let args: serde_json::Value =
            serde_json::from_str(&row.resolved_args_json).map_err(|e| {
                TrainError::other(format!(
                    "reconcile partition status {}/{} {}: malformed resolved args: {e}",
                    row.recipe, row.partition_set, row.partition_key
                ))
            })?;
        let canonical_args = serde_json::to_string(&args)
            .map_err(|e| TrainError::other(format!("canonicalize partition args: {e}")))?;
        self.conn
            .execute(
                "INSERT INTO partition_status
                    (tenant, recipe, partition_set, partition_key, job_id, outcome,
                     resolved_args_json, input_fingerprint, recorded_unix)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)
                 ON CONFLICT(tenant, recipe, partition_set, partition_key) DO UPDATE SET
                    job_id=excluded.job_id,
                    outcome=excluded.outcome,
                    resolved_args_json=excluded.resolved_args_json,
                    input_fingerprint=excluded.input_fingerprint,
                    recorded_unix=excluded.recorded_unix",
                params![
                    row.tenant,
                    row.recipe,
                    row.partition_set,
                    row.partition_key,
                    row.job_id,
                    row.outcome,
                    canonical_args,
                    row.input_fingerprint,
                    row.recorded_unix,
                ],
            )
            .map_err(|e| TrainError::other(format!("reconcile partition status: {e}")))?;
        Ok(())
    }

    /// Latest indexed rows for exactly one tenant and named partition set.
    pub fn partition_statuses(
        &self,
        tenant: &str,
        recipe: &str,
        partition_set: &str,
    ) -> Result<std::collections::BTreeMap<String, PartitionStatusRow>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT tenant, recipe, partition_set, partition_key, job_id, outcome,
                        resolved_args_json, input_fingerprint, recorded_unix
                 FROM partition_status
                 WHERE tenant=?1 AND recipe=?2 AND partition_set=?3
                 ORDER BY partition_key",
            )
            .map_err(|e| TrainError::other(format!("prepare partition statuses: {e}")))?;
        let rows = stmt
            .query_map(params![tenant, recipe, partition_set], |row| {
                Ok(PartitionStatusRow {
                    tenant: row.get(0)?,
                    recipe: row.get(1)?,
                    partition_set: row.get(2)?,
                    partition_key: row.get(3)?,
                    job_id: row.get(4)?,
                    outcome: row.get(5)?,
                    resolved_args_json: row.get(6)?,
                    input_fingerprint: row.get(7)?,
                    recorded_unix: row.get(8)?,
                })
            })
            .map_err(|e| TrainError::other(format!("query partition statuses: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("collect partition statuses: {e}")))
            .map(|rows| {
                rows.into_iter()
                    .map(|row| (row.partition_key.clone(), row))
                    .collect()
            })
    }

    /// Derive the operator-visible matrix state from the indexed cell record,
    /// its owning run, and live content-addressed output. Any missing or
    /// contradictory lineage is stale, never silently materialized.
    pub fn derive_partition_status(
        &self,
        row: Option<&PartitionStatusRow>,
        tenant: &str,
        recipe: &str,
        current_resolved_args: &serde_json::Value,
        current_input_fingerprint: &str,
        restricted: bool,
    ) -> Result<crate::config::partition::CellStatus> {
        use crate::config::partition::CellStatus;
        if restricted {
            return Ok(CellStatus::Restricted);
        }
        let Some(row) = row else {
            return Ok(CellStatus::Missing);
        };
        if row.outcome != "done" {
            return Ok(CellStatus::Failed);
        }
        let recorded_args: serde_json::Value = match serde_json::from_str(&row.resolved_args_json) {
            Ok(args) => args,
            Err(_) => return Ok(CellStatus::Stale),
        };
        if row.tenant != tenant || row.recipe != recipe || recorded_args != *current_resolved_args {
            return Ok(CellStatus::Stale);
        }
        if row.input_fingerprint != current_input_fingerprint {
            return Ok(CellStatus::Stale);
        }
        let Some(run) = self.get_run(&row.job_id)? else {
            return Ok(CellStatus::Stale);
        };
        let run_args = run
            .args_json
            .as_deref()
            .and_then(|args| serde_json::from_str::<serde_json::Value>(args).ok());
        if run.tenant != tenant
            || run.recipe != recipe
            || run.outcome.as_deref() != Some("done")
            || run_args.as_ref() != Some(current_resolved_args)
        {
            return Ok(CellStatus::Stale);
        }
        if matches!(
            self.code_freshness(&row.job_id)?,
            CodeFreshness::Stale { .. }
        ) {
            return Ok(CellStatus::Stale);
        }
        let live = self
            .terminal_artifact(&row.job_id)?
            .is_some_and(|artifact| {
                let Some(path) = artifact.sidecar_path else {
                    return false;
                };
                let path = Path::new(&path);
                let metadata_live = crate::framework::ArtifactMetadata::read_from(path)
                    .map(|metadata| {
                        metadata
                            .content_id()
                            .is_some_and(|content_id| content_id.to_hex() == artifact.content_hash)
                    })
                    .unwrap_or(false);
                let cache_live = path
                    .parent()
                    .and_then(|parent| {
                        crate::framework::cache::CacheProof::read_from(
                            &parent.join("cache-proof.json"),
                        )
                        .ok()
                    })
                    .is_some_and(|proof| proof.is_live());
                metadata_live && cache_live
            });
        Ok(if live {
            CellStatus::Materialized
        } else {
            CellStatus::Stale
        })
    }
}
