// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Mid-stage checkpoint slots: prepare, report and finish.

use super::*;

/// Fail an attempt whose checkpoint slot [`prepare_checkpoint_slot`] refused.
pub(super) fn checkpoint_busy(
    env: &NodeEnv,
    idx: u32,
    stage_name: String,
    detail: String,
) -> NodeFailure {
    // `CheckpointBusy` displays as "resume checkpoint busy: …", so the detail
    // names the stage and the holder only.
    let source = StageError::CheckpointBusy {
        detail: format!("stage '{stage_name}': {detail}"),
    };
    env.status.emit(StageEvent::StageFailed {
        node_idx: idx,
        stage_name: stage_name.clone(),
        error: source.to_string(),
        failure: None,
    });
    NodeFailure::Stage {
        idx,
        stage: stage_name,
        source,
    }
}

/// Take (or keep) the node's checkpoint slot lease and decide whether this
/// attempt resumes.
///
/// * `Ok(Some(slot))` — hand the slot to the stage.
/// * `Ok(None)` — the slot could not be set up (an I/O error, logged): the
///   attempt runs without one and restarts from step 0, as it would without
///   checkpoint support. A storage problem must not stop training.
/// * `Err(why)` — another process holds the slot, or a trainer from an earlier
///   attempt may still be writing to it. Running now could put two trainers on
///   one checkpoint directory, so the attempt is refused.
pub(super) fn prepare_checkpoint_slot(
    env: &NodeEnv,
    task: &NodeTask,
    stage_name: &str,
    idx: u32,
    attempt: u32,
    lease: &mut Option<crate::framework::stage_checkpoint::SlotLease>,
) -> Result<Option<crate::framework::stage_checkpoint::CheckpointSlot>, String> {
    use crate::framework::stage_checkpoint as sc;
    let Some(root) = env.checkpoint_root.as_ref() else {
        return Ok(None);
    };
    let dir = sc::slot_dir(root, &env.tenant, stage_name, &task.key);
    let unavailable = |what: &str, e: &dyn std::fmt::Display| {
        tracing::warn!(
            "checkpoint: node {idx} ({stage_name}) attempt {attempt} runs without a slot: \
             {what} {}: {e}",
            dir.display()
        );
        Ok(None)
    };
    if lease.is_none() {
        match sc::SlotLease::try_acquire(&dir) {
            Ok(Some(l)) => *lease = Some(l),
            Ok(None) => {
                return Err(format!(
                    "{} is locked by another BLUT process running the same stage",
                    dir.display()
                ));
            }
            Err(e) => return unavailable("lock", &e),
        }
    }
    let Some(held) = lease.as_ref() else {
        return Ok(None);
    };
    let run_id = env
        .job_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let me = sc::SlotOwner::current(&run_id, &env.invocation, attempt);
    let decision = sc::decide_slot(
        sc::SlotMarker::read(&dir).as_ref(),
        sc::SlotOwner::read(&dir).as_ref(),
        &me,
        sc::now_unix(),
        crate::framework::resume::DEFAULT_STALE_AFTER_SECS,
        &sc::pid_alive,
    );
    let offered = match decision {
        sc::SlotDecision::Resume { step } => Some(step),
        sc::SlotDecision::Fresh => {
            if let Err(e) = held.clear() {
                return unavailable("clear", &e);
            }
            None
        }
        sc::SlotDecision::Busy { reason } => return Err(reason),
    };
    if let Err(e) = me.write(&dir) {
        return unavailable("write the owner record in", &e);
    }
    let mut slot = sc::CheckpointSlot::new(dir.clone(), offered.is_some(), run_id, me.attempt_id);
    slot.offered_step = offered;
    match offered {
        Some(step) => tracing::info!(
            "checkpoint: node {idx} ({stage_name}) attempt {attempt} resumes from step {step} in {}",
            dir.display()
        ),
        None => tracing::info!(
            "checkpoint: node {idx} ({stage_name}) attempt {attempt} starts fresh in {}",
            dir.display()
        ),
    }
    env.status.emit(StageEvent::StageCheckpoint {
        node_idx: idx,
        stage_name: stage_name.to_string(),
        attempt,
        action: if offered.is_some() {
            sc::CheckpointAction::ResumeOffered
        } else {
            sc::CheckpointAction::Fresh
        },
        step: offered,
        detail: Some(dir.to_string_lossy().into_owned()),
    });
    Ok(Some(slot))
}

/// After an attempt ran, record whether its trainer actually resumed (the
/// trainer writes `resumed_from_step` into its marker once it has loaded a
/// checkpoint).
pub(super) fn report_checkpoint_outcome(
    env: &NodeEnv,
    idx: u32,
    stage_name: &str,
    attempt: u32,
    slot: &crate::framework::stage_checkpoint::CheckpointSlot,
) {
    use crate::framework::stage_checkpoint as sc;
    if !slot.resume {
        return;
    }
    let marker = sc::SlotMarker::read(&slot.dir)
        .filter(|m| m.attempt_id.as_deref() == Some(slot.attempt_id.as_str()));
    let (action, step, detail) = match marker.and_then(|m| m.resumed_from_step) {
        Some(step) => {
            tracing::info!(
                "checkpoint: node {idx} ({stage_name}) attempt {attempt} resumed from step {step}"
            );
            (sc::CheckpointAction::Resumed, Some(step), None)
        }
        None => (
            sc::CheckpointAction::Fresh,
            None,
            Some("offered a checkpoint, but the trainer recorded no resume".to_string()),
        ),
    };
    env.status.emit(StageEvent::StageCheckpoint {
        node_idx: idx,
        stage_name: stage_name.to_string(),
        attempt,
        action,
        step,
        detail,
    });
}

/// Delete a finished stage's slot, or keep it when its output did not reach
/// the cache.
pub(super) fn finish_checkpoint_slot(
    env: &NodeEnv,
    idx: u32,
    stage_name: &str,
    attempt: u32,
    lease: crate::framework::stage_checkpoint::SlotLease,
    keep: Option<String>,
) {
    use crate::framework::stage_checkpoint::CheckpointAction;
    let dir = lease.dir().to_path_buf();
    let (action, detail) = match keep {
        Some(why) => (CheckpointAction::Kept, why),
        None => match lease.remove() {
            Ok(()) => (
                CheckpointAction::Cleaned,
                dir.to_string_lossy().into_owned(),
            ),
            Err(e) => {
                tracing::warn!("checkpoint: could not delete {}: {e}", dir.display());
                (
                    CheckpointAction::Kept,
                    format!("delete {} failed: {e}", dir.display()),
                )
            }
        },
    };
    env.status.emit(StageEvent::StageCheckpoint {
        node_idx: idx,
        stage_name: stage_name.to_string(),
        attempt,
        action,
        step: None,
        detail: Some(detail),
    });
}
