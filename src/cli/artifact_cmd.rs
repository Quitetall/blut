// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut artifact`: inspect and list recorded artifacts.

use super::*;

pub(super) fn run_artifact_cmd(cmd: ArtifactCommand) -> Result<()> {
    use crate::framework::lineage;
    match cmd {
        ArtifactCommand::Ls { id, json } => {
            let recs = lineage::scan_artifacts(&id).map_err(|e| anyhow!("{e}"))?;
            if json {
                json_out::emit_list("blut.artifacts/v1", "artifacts", &recs)?;
                return Ok(());
            }
            if recs.is_empty() {
                println!("no artifacts (job has no materialized ingredient outputs).");
                return Ok(());
            }
            println!("{:<24} {:<14} {:<10} ingredient", "kind", "hash", "schema");
            for r in &recs {
                let hash = r
                    .meta
                    .content_id()
                    .map(|id| id.to_hex().chars().take(12).collect())
                    .or_else(|| {
                        r.meta.legacy_content_hash.map(|hash| {
                            format!(
                                "legacy:{}",
                                hash.to_hex().chars().take(12).collect::<String>()
                            )
                        })
                    })
                    .unwrap_or_else(|| "unknown".into());
                let stage = r.meta.produced_by_stage.as_deref().unwrap_or("-");
                println!(
                    "{:<24} {:<14} v{:<9} {stage}",
                    r.meta.kind, hash, r.meta.schema
                );
            }
            Ok(())
        }
        ArtifactCommand::Inspect { hash, json } => {
            if hash.len() < 4 {
                return Err(anyhow!("hash prefix too short — give at least 4 hex chars"));
            }
            let recs = lineage::find_by_hash_prefix(&hash).map_err(|e| anyhow!("{e}"))?;
            match inspect_target(&recs) {
                InspectTarget::None => {
                    Err(anyhow!("no artifact with content hash prefix '{hash}'"))
                }
                InspectTarget::One { record: r, also_in } => {
                    if json {
                        json_out::emit("blut.artifact/v1", r)?;
                        return Ok(());
                    }
                    println!("sidecar: {}", r.sidecar_path.display());
                    println!("job:     {}", r.job_id);
                    if !also_in.is_empty() {
                        println!(
                            "also in: {} other job(s) (the same content, e.g. a cache hit): {}",
                            also_in.len(),
                            also_in.join(", ")
                        );
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&r.meta)
                            .map_err(|e| anyhow!("serialize the artifact's metadata: {e}"))?
                    );
                    Ok(())
                }
                InspectTarget::Ambiguous(many) => {
                    eprintln!("ambiguous prefix '{hash}' — {} matches:", many.len());
                    for r in many {
                        let hash = r
                            .meta
                            .content_id()
                            .map(|id| id.to_hex())
                            .or_else(|| {
                                r.meta
                                    .legacy_content_hash
                                    .map(|hash| format!("legacy:{}", hash.to_hex()))
                            })
                            .unwrap_or_else(|| "unknown".into());
                        eprintln!("  {hash} ({})", r.job_id);
                    }
                    Err(anyhow!("give a longer prefix"))
                }
            }
        }
    }
}

/// What `artifact inspect <prefix>` resolved to.
pub(super) enum InspectTarget<'a> {
    None,
    /// One artifact. A content-addressed artifact reused by a cache hit has a
    /// sidecar in every job that used it; `also_in` names the other jobs.
    One {
        record: &'a crate::framework::lineage::ArtifactRecord,
        also_in: Vec<&'a str>,
    },
    /// The prefix matches more than one distinct content hash.
    Ambiguous(&'a [crate::framework::lineage::ArtifactRecord]),
}

/// Resolve `artifact inspect` matches. Matches that all carry the SAME hash
/// are one artifact, not an ambiguity: it used to demand "a longer prefix"
/// even for the full 64-hex hash of any artifact a later run had reused.
/// Shows the newest job's sidecar.
pub(super) fn inspect_target(
    recs: &[crate::framework::lineage::ArtifactRecord],
) -> InspectTarget<'_> {
    let hash_of = |r: &crate::framework::lineage::ArtifactRecord| r.meta.display_hash();
    match recs {
        [] => InspectTarget::None,
        [first, rest @ ..] if rest.iter().all(|r| hash_of(r) == hash_of(first)) => {
            let newest = recs
                .iter()
                .max_by(|a, b| a.job_id.cmp(&b.job_id))
                .unwrap_or(first);
            let mut also_in: Vec<&str> = recs
                .iter()
                .filter(|r| r.job_id != newest.job_id)
                .map(|r| r.job_id.as_str())
                .collect();
            also_in.sort_unstable();
            InspectTarget::One {
                record: newest,
                also_in,
            }
        }
        many => InspectTarget::Ambiguous(many),
    }
}

#[cfg(test)]
mod artifact_inspect_tests {
    use super::{InspectTarget, inspect_target};
    use crate::framework::lineage::ArtifactRecord;

    fn rec(job: &str, byte: u8) -> ArtifactRecord {
        let meta = serde_json::from_value(serde_json::json!({
            "kind": "k",
            "schema": 1,
            "content_id": format!("{byte:02x}").repeat(32),
            "identity_scheme": "abir-content-id-v1",
            "produced_by_stage": "s",
            "produced_at_unix_secs": 0,
        }))
        .unwrap();
        ArtifactRecord {
            meta,
            sidecar_path: std::path::PathBuf::from(format!(
                "/j/{job}/stages/0-s/output.metadata.json"
            )),
            job_id: job.into(),
        }
    }

    /// An artifact reused by later cache-hit jobs has one sidecar per job;
    /// `inspect` refused it as ambiguous even when given the full hash.
    #[test]
    fn the_same_content_in_several_jobs_is_one_artifact() {
        let recs = [
            rec("20261023-000001-0", 7),
            rec("20261023-000003-0", 7),
            rec("20261023-000002-0", 7),
        ];
        match inspect_target(&recs) {
            InspectTarget::One { record, also_in } => {
                assert_eq!(record.job_id, "20261023-000003-0", "newest job");
                assert_eq!(also_in, ["20261023-000001-0", "20261023-000002-0"]);
            }
            _ => panic!("same hash must resolve to one artifact"),
        }
        let mixed = [rec("a", 7), rec("b", 8)];
        assert!(matches!(
            inspect_target(&mixed),
            InspectTarget::Ambiguous(_)
        ));
        assert!(matches!(inspect_target(&[]), InspectTarget::None));
    }
}
