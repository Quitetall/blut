// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Indexing a finished job's sidecars into the lineage DB.

use super::*;

/// Ingest a COMPLETED job into the index: run provenance (git SHA, hardware,
/// outcome, timestamp) + its artifacts (from the sidecars) + its lineage edges
/// (from `status.jsonl`). Idempotent — re-ingesting (a `reindex`) is safe.
/// Reads the content-addressed filesystem; the DB is the derived index.
pub fn ingest_job(job_id: &str, recipe: &str, outcome: &str) -> Result<()> {
    let db = LineageDb::open()?;
    let snap = crate::broker::ResourceSnapshot::probe();
    let tenant = crate::jobs::read_tenant(job_id)?;
    let experiment = crate::jobs::read_experiment(job_id)?.unwrap_or_else(|| recipe.to_string());
    let args_path = crate::paths::job_dir(job_id)?.join("args.json");
    let args_json = match std::fs::read_to_string(&args_path) {
        Ok(body) => {
            serde_json::from_str::<serde_json::Value>(&body).map_err(|e| {
                TrainError::other(format!("parse persisted args {}: {e}", args_path.display()))
            })?;
            Some(body)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(TrainError::Io {
                path: args_path,
                source: e,
            });
        }
    };
    // Provenance comes from the job directory, never from the indexing
    // process: a reindex from another checkout must not rewrite history.
    let provenance = crate::jobs::read_provenance(job_id)?;
    db.record_run(&RunRow {
        job_id: job_id.to_string(),
        recipe: recipe.to_string(),
        config_fingerprint: None, // (sweep/config path supplies this when present)
        git_sha: provenance.as_ref().and_then(|p| p.git_sha.clone()),
        started_unix: provenance
            .as_ref()
            .map(|p| p.started_unix)
            .or_else(|| crate::jobs::job_id_unix(job_id)),
        ended_unix: crate::jobs::terminal_state_unix(job_id),
        outcome: Some(outcome.to_string()),
        host: read_hostname(),
        gpu_name: None,
        ram_gib: Some(snap.mem_total_gb as i64),
        vram_mib: snap.vram_total_mib.map(|v| v as i64),
        tenant: tenant.to_string(),
        experiment: Some(experiment),
        args_json,
    })?;
    let reused = crate::framework::lineage::reused_nodes(job_id)?;
    for rec in crate::framework::lineage::scan_artifacts(job_id)?.into_iter() {
        let Some(content_id) = rec.meta.content_id() else {
            continue;
        };
        let stage_idx = stage_idx_of(&rec.sidecar_path);
        db.record_artifact(&ArtifactRow {
            job_id: job_id.to_string(),
            stage_idx: stage_idx as i64,
            stage_name: rec.meta.produced_by_stage.clone().unwrap_or_default(),
            content_hash: content_id.to_hex(),
            kind: rec.meta.kind.clone(),
            schema_ver: rec.meta.schema as i64,
            sidecar_path: Some(rec.sidecar_path.display().to_string()),
            produced_unix: Some(rec.meta.produced_at_unix_secs as i64),
        })?;
        db.mark_artifact_reused(job_id, stage_idx as i64, reused.contains(&stage_idx))?;
        // The hash bridge: each file of the artifact by its plain SHA-256,
        // the domain the dataset registry keys records by. A sidecar written
        // before sidecars recorded them is bridged from the files still in
        // its stage directory. A cache hit's artifact is in the cache (the
        // job that produced it records them), and a sidecar written since
        // with no files is of an output that was not persisted: its stage
        // directory is not the artifact, so its files stay unknown.
        let derivable =
            !reused.contains(&stage_idx) && crate::export::minted_before_cutover(job_id);
        let files = match &rec.meta.files {
            Some(files) => Some(
                files
                    .iter()
                    .map(|f| super::FileDigestRow::new(f.rel.clone(), f.sha256.clone()))
                    .collect(),
            ),
            None if derivable => rec
                .sidecar_path
                .parent()
                .and_then(super::bridge::hash_stage_files),
            None => None,
        };
        if let Some(files) = files {
            db.record_artifact_digests(&content_id.to_hex(), &files)?;
        }
    }
    let mut stages: std::collections::BTreeMap<i64, String> = std::collections::BTreeMap::new();
    for node in crate::framework::lineage::job_lineage(job_id)?.into_iter() {
        stages.insert(i64::from(node.node_idx), node.stage.clone());
        let Some(output) = node.output_content_id else {
            continue;
        };
        // Legacy `input_hash` values belong to the logical invocation domain,
        // not the portable content domain. Missing content identities remain
        // unknown: manufacturing an edge would defeat A09 type separation.
        for input in node.input_content_ids {
            db.record_edge(&EdgeRow {
                job_id: job_id.to_string(),
                to_idx: node.node_idx as i64,
                input_hash: input.to_hex(),
                output_hash: output.to_hex(),
            })?;
        }
    }
    // E1: fold this run's StageStep metrics into the queryable store so
    // `final_metric` / `top_runs_by_metric` / `blut compare` see it.
    db.record_metrics(&crate::framework::lineage::fold_metrics(job_id)?)?;
    // E2: fold the GPU sampler's `gpu_gauge` samples into the gauges
    // table so `gpu_saturation` / `gpu_wasted` are queryable — the
    // first-class "GPU not wasted" number (owner directive).
    db.record_gauges(&crate::framework::lineage::fold_gauges(job_id)?)?;
    // EX-track-store: the parameters of the track file, and each node's stage
    // for the stage-filtered queries.
    let job_dir = crate::paths::job_dir(job_id)?;
    db.record_params(&crate::framework::lineage::fold_params_at(&job_dir))?;
    for (node_idx, stage) in crate::framework::lineage::track_node_stages(&job_dir) {
        stages.entry(i64::from(node_idx)).or_insert(stage);
    }
    db.record_node_stages(job_id, &stages.into_iter().collect::<Vec<_>>())?;
    // The job's custody record (docs/EXPORT_BOUNDARY.md §5.6), mirrored so
    // the allow predicate still judges the job once its directory is pruned.
    mirror_job_custody(&db, &job_dir);
    Ok(())
}

/// Mirror the custody record of the job in `job_dir` into `db`, with its
/// effective custody from its log, and the strings and runtime reads of
/// its custody inputs, which the sweep's name rule and the predicate read
/// once the directory is pruned (§9). A job with no v2 record (a legacy
/// job) has nothing to mirror. A record that cannot be read or trusted, or
/// that the index already holds with another digest, is not mirrored and is
/// logged: the predicate withholds that job whatever the index holds.
/// Inputs that cannot be read are not mirrored either; once the directory
/// is pruned, a sweep that must check them withholds the job.
pub(crate) fn mirror_job_custody(db: &LineageDb, job_dir: &Path) {
    let mirrored = (|| -> Result<()> {
        let Some(record) = crate::custody::record::read_record(job_dir)? else {
            return Ok(());
        };
        let path = job_dir.join(crate::custody::CUSTODY_RECORD);
        let bytes = std::fs::read(&path).map_err(|source| TrainError::Io { path, source })?;
        let digest = faster_hex::hex_string(&<sha2::Sha256 as sha2::Digest>::digest(&bytes));
        let effective = match crate::custody::record::read_log(job_dir) {
            Ok(log) => crate::custody::effective(Some(&record), &log),
            Err(_) => crate::custody::VerdictWord::Restricted,
        };
        db.mirror_custody(&record, &digest, effective)?;
        let texts = crate::custody::sweep::input_strings(job_dir)?;
        let reads = crate::custody::sweep::runtime_reads(job_dir)?;
        let env = crate::custody::sweep::env_names(job_dir)?;
        db.mirror_custody_inputs(&record.job_id, &texts, &reads, &env)
    })();
    if let Err(error) = mirrored {
        tracing::warn!(
            "custody record of {} not mirrored: {error}",
            job_dir.display()
        );
    }
}

/// Best-effort `git rev-parse HEAD` of the working tree (None if not a repo).
/// Recorded once at launch (see [`crate::jobs::LaunchProvenance`]).
pub(crate) fn git_head_sha() -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!sha.is_empty()).then_some(sha)
}

/// Best-effort hostname for hardware provenance (None if unreadable).
fn read_hostname() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
}

/// Numeric stage index from a sidecar path whose parent dir is `<idx>-<name>`.
pub(super) fn stage_idx_of(sidecar: &Path) -> u32 {
    sidecar
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .and_then(|n| n.split('-').next())
        .and_then(|d| d.parse::<u32>().ok())
        .unwrap_or(0)
}
