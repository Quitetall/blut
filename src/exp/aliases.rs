// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Points `arm.<arm>` aliases at trained checkpoints, and says how far a
//! checkpoint has come.
//!
//! [`on_train_end`] runs when a trial's train job ends: it registers the
//! output of the node `trial.json` names as the model
//! ([`crate::model_registry::register_arm_model`]), so `@arm.<arm>.s<seed>`
//! can be used at once, flagged unverified. [`model_status`] derives the
//! status a listing shows from the registry and `exp-ledger.jsonl`; nothing
//! stores it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use blut_types::cookbook::NODE_OUTPUT_FILE;
use blut_types::experiment::{CHAMPION_ALIAS, Decision, ExpRecord, TrialRole};
use rusqlite::Connection;

use crate::error::{Result, TrainError};
use crate::exp::ledger::ExpLedgerRead;
use crate::exp::marker::read_trial_marker;
use crate::framework::artifact::ArtifactMetadata;
use crate::model_registry::{self as mr, ArmRegistration, ModelOrigin};

/// The sidecar of a node's output in its stage directory.
const OUTPUT_SIDECAR: &str = "output.metadata.json";
/// Where a cache hit restores its output inside the stage directory.
const IMPORT_DIR: &str = ".artifact-import";

/// Register the model of train job `job_id` and point its arm aliases at it.
///
/// `None` when the job belongs to no trial, or its role is not `train`. The
/// model is the output of the node `trial.json` names in `model_node` (EX-trial
/// sets it from `model_stage`); it is never guessed from an artifact kind, so
/// a marker without one is an error, as is a node that left no output.
pub fn on_train_end(job_id: &str) -> Result<Option<ArmRegistration>> {
    let job_dir = existing_job_dir(job_id)?;
    let mut registry = mr::open()?;
    on_train_end_in(&mut registry, &job_dir, now_unix())
}

/// [`on_train_end`] for the job at `job_dir`, against `registry`.
pub fn on_train_end_in(
    registry: &mut Connection,
    job_dir: &Path,
    now_unix: i64,
) -> Result<Option<ArmRegistration>> {
    let job_id = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| TrainError::other(format!("{} is not a job", job_dir.display())))?;
    let Some(marker) = read_trial_marker(job_dir)? else {
        return Ok(None);
    };
    if marker.role != TrialRole::Train {
        return Ok(None);
    }
    let node = marker.model_node.ok_or_else(|| {
        TrainError::other(format!(
            "trial.json of job {job_id} names no model_node, so its model is unknown"
        ))
    })?;
    let output = node_output(job_dir, node)?;
    let name = mr::claimed_name(registry, &marker.tenant, &marker.exp)?.ok_or_else(|| {
        TrainError::other(format!(
            "experiment '{}' has claimed no model name; its trial {} cannot register a model",
            marker.exp, marker.trial_id
        ))
    })?;
    let location = output.location.to_str().ok_or_else(|| {
        TrainError::other(format!(
            "{} is not valid UTF-8 and cannot be recorded",
            output.location.display()
        ))
    })?;
    let config = Some(marker.config_fingerprint.clone()).filter(|fp| !fp.is_empty());
    let origin = ModelOrigin::new(output.content_id, &marker.tenant, name, job_id)
        .with_trial(&marker.exp, &marker.arm, marker.seed, marker.seed_index)
        .with_node_idx(Some(node))
        .with_artifact_kind(Some(output.kind))
        .with_location(Some(location.to_string()))
        .with_host(Some(crate::host_identity::hostname()))
        .with_config_fingerprint(config);
    mr::register_arm_model(registry, &origin, now_unix).map(Some)
}

/// The directory of an existing job. Never created: a typo must not leave an
/// empty job behind.
fn existing_job_dir(job_id: &str) -> Result<PathBuf> {
    let plain =
        !job_id.is_empty() && job_id != "." && job_id != ".." && !job_id.contains(['/', '\\']);
    let dir = crate::paths::jobs_dir()?.join(job_id);
    if !plain || !dir.is_dir() {
        return Err(TrainError::other(format!("no job '{job_id}'")));
    }
    Ok(dir)
}

/// What a node left behind.
struct NodeOutput {
    /// Its `ArtifactContentId`, as hex.
    content_id: String,
    /// Its artifact kind.
    kind: String,
    /// The directory that holds it: the stage directory, or the directory a
    /// cache hit restored it to inside that; its `out/` for a script node.
    location: PathBuf,
}

/// The output of node `node` of the job at `job_dir`, from the sidecar in
/// `stages/<node>-<stage>/`.
fn node_output(job_dir: &Path, node: u32) -> Result<NodeOutput> {
    let stages = job_dir.join("stages");
    let entries = std::fs::read_dir(&stages).map_err(|source| TrainError::Io {
        path: stages.clone(),
        source,
    })?;
    let mut dirs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| TrainError::Io {
            path: stages.clone(),
            source,
        })?;
        let file_name = entry.file_name();
        let Some(dir_name) = file_name.to_str() else {
            continue;
        };
        // `.tmp-…` attempt directories are not outputs.
        let idx = dir_name
            .split_once('-')
            .filter(|_| !dir_name.starts_with('.'))
            .and_then(|(idx, _)| idx.parse::<u32>().ok());
        if idx == Some(node) {
            dirs.push(entry.path());
        }
    }
    let stage_dir = match dirs.as_slice() {
        [one] => one.clone(),
        [] => {
            return Err(TrainError::other(format!(
                "node {node} of job {} left no output",
                job_dir.display()
            )));
        }
        _ => {
            return Err(TrainError::other(format!(
                "node {node} of job {} has {} stage directories",
                job_dir.display(),
                dirs.len()
            )));
        }
    };
    let sidecar = stage_dir.join(OUTPUT_SIDECAR);
    let meta = ArtifactMetadata::read_from(&sidecar).map_err(|source| TrainError::Io {
        path: sidecar.clone(),
        source,
    })?;
    let content_id = meta
        .content_id()
        .ok_or_else(|| {
            TrainError::other(format!(
                "{} has no portable content id, so the model has no identity",
                sidecar.display()
            ))
        })?
        .to_hex();
    let restored = stage_dir.join(IMPORT_DIR).join(&content_id);
    let base = if restored.is_dir() {
        restored
    } else {
        stage_dir
    };
    // A script node writes its outputs, and the `blut-node.json` that
    // describes them, into `out/`; that folder is the model's location.
    let out = base.join("out");
    let location = if !base.join(NODE_OUTPUT_FILE).is_file() && out.join(NODE_OUTPUT_FILE).is_file()
    {
        out
    } else {
        base
    };
    Ok(NodeOutput {
        content_id,
        kind: meta.kind,
        location,
    })
}

/// How far a checkpoint has come. Derived, never stored.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelStatus {
    /// Trained in an experiment, not yet scored.
    Unverified,
    /// Scored, with no verdict on its arm yet.
    Scored,
    /// Its arm has a verdict; the newest one.
    Verdict(Decision),
    /// It is the champion.
    Champion,
    /// It was the champion and is no longer.
    Archived,
    /// Not from an experiment: registered by hand, or a champion moved outside
    /// `blut exp` (D2), or not registered at all.
    External,
}

impl ModelStatus {
    /// Whether it has been judged: a verdict, or it is or was champion. An
    /// experiment with `use_policy.allow_unverified = false` lets only these
    /// be used through an arm alias.
    pub fn is_verified(&self) -> bool {
        matches!(
            self,
            ModelStatus::Verdict(_) | ModelStatus::Champion | ModelStatus::Archived
        )
    }
}

impl std::fmt::Display for ModelStatus {
    /// `unverified`, `scored`, `verdict:<decision>`, `champion`, `archived`
    /// or `external`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelStatus::Unverified => f.write_str("unverified"),
            ModelStatus::Scored => f.write_str("scored"),
            ModelStatus::Verdict(decision) => write!(f, "verdict:{}", decision_word(decision)),
            ModelStatus::Champion => f.write_str("champion"),
            ModelStatus::Archived => f.write_str("archived"),
            ModelStatus::External => f.write_str("external"),
        }
    }
}

/// The JSON tag of a decision.
fn decision_word(decision: &Decision) -> &'static str {
    match decision {
        Decision::Promote => "promote",
        Decision::Reject { .. } => "reject",
        Decision::Indeterminate { .. } => "indeterminate",
        Decision::NotComparable { .. } => "not_comparable",
        Decision::Reported => "reported",
        _ => "unknown",
    }
}

/// The status of checkpoint `model_hash`, from the registry and the ledger:
///
/// 1. the champion of its model is `Champion`, or `External` when the
///    champion's last move has no evidence;
/// 2. a former champion is `Archived`;
/// 3. a checkpoint whose scorecard a verdict counted on the challenger's side
///    has the newest such verdict;
/// 4. one with a scorecard is `Scored`;
/// 5. one with an origin in an experiment is `Unverified`;
/// 6. anything else, unregistered hashes included, is `External`.
pub fn model_status(
    registry: &Connection,
    ledger: &ExpLedgerRead,
    model_hash: &str,
) -> Result<ModelStatus> {
    let Some(model) = mr::get_model(registry, model_hash)? else {
        return Ok(ModelStatus::External);
    };
    if let Some(champion) = mr::current_champion(registry, &model.tenant, &model.name)?
        && champion.model_hash == model_hash
    {
        return Ok(if champion.external {
            ModelStatus::External
        } else {
            ModelStatus::Champion
        });
    }
    if mr::history_records(registry, &model.tenant, &model.name, CHAMPION_ALIAS)?
        .iter()
        .any(|row| row.model_hash == model_hash)
    {
        return Ok(ModelStatus::Archived);
    }
    let scorecards: BTreeSet<&str> = ledger
        .records
        .iter()
        .filter_map(|record| match record {
            ExpRecord::ScorecardRecorded(s)
                if s.tenant == model.tenant && s.scorecard.subject.model_id() == model_hash =>
            {
                Some(s.scorecard_id.as_str())
            }
            _ => None,
        })
        .collect();
    let verdict = ledger.records.iter().rev().find_map(|record| match record {
        ExpRecord::VerdictRecorded(v)
            if v.tenant == model.tenant
                && v.verdict
                    .challenger_scorecards
                    .iter()
                    .any(|id| scorecards.contains(id.as_str())) =>
        {
            Some(v.verdict.decision.clone())
        }
        _ => None,
    });
    if let Some(decision) = verdict {
        return Ok(ModelStatus::Verdict(decision));
    }
    if !scorecards.is_empty() {
        return Ok(ModelStatus::Scored);
    }
    if mr::origins(registry, model_hash)?
        .iter()
        .any(|origin| origin.experiment.is_some())
    {
        return Ok(ModelStatus::Unverified);
    }
    Ok(ModelStatus::External)
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
