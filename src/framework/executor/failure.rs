// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `NodeFailure`, cancellation/kill messages, control-policy kills and the
//! mapping from node failures to `PlanError`.

use super::*;

/// How a node run failed. The coordinator maps this to a `PlanError`;
/// the `StageFailed`/cancel status event is already emitted by
/// `run_node` before it returns.
pub(super) enum NodeFailure {
    /// The plan token fired (before or during the stage). Output, if
    /// any, was discarded; nothing was cached.
    Cancelled,
    /// Plan-wide wall-clock budget elapsed while node queued or running.
    DeadlineExceeded { elapsed: std::time::Duration },
    /// This node's OWN token fired while the plan token did NOT (#4): a
    /// targeted KILL-on-NaN, not a plan-wide cancel. The coordinator prunes
    /// this node's descendants and continues other branches — it is NOT a
    /// plan failure. Carries the node id so the coordinator knows which
    /// subtree to prune. Output discarded, nothing cached (FW-2 cleanup).
    Killed { node_id: NodeId },
    /// The stage (or its promote) failed.
    Stage {
        idx: u32,
        stage: String,
        source: StageError,
    },
    /// A plan-level stop or coordinator invariant detected inside a grouped
    /// execution boundary. Preserve its exact public classification when the
    /// grouped task rejoins the coordinator.
    Plan(PlanError),
    /// An executor-internal failure (e.g. a closed semaphore).
    Other(String),
    /// Optional work could not restore its private scratch boundary. This is
    /// fatal even when the computation itself was disposable: returning plan
    /// success with observable residue would violate discard equivalence.
    SpeculationCleanup {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A selected result was renamed into its canonical stage path, then a
    /// publication hook failed and that incomplete path could not be removed.
    SpeculationRollback {
        path: PathBuf,
        source: std::io::Error,
        cause: String,
    },
}

pub(super) fn deadline_failure(env: &NodeEnv) -> NodeFailure {
    NodeFailure::DeadlineExceeded {
        elapsed: env.started_at.elapsed(),
    }
}

pub(super) fn deadline_unix_ms(deadline: Option<Instant>) -> u64 {
    let now_instant = Instant::now();
    let now_system = std::time::SystemTime::now();
    let deadline_system = match deadline {
        Some(deadline) if deadline >= now_instant => now_system
            .checked_add(deadline.duration_since(now_instant))
            .unwrap_or(now_system),
        Some(deadline) => now_system
            .checked_sub(now_instant.duration_since(deadline))
            .unwrap_or(std::time::UNIX_EPOCH),
        None => now_system,
    };
    deadline_system
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .try_into()
        .unwrap_or(u64::MAX)
}

/// Classify a cancel observed inside `run_node`: a targeted KILL (this
/// node's token fired but the plan token did NOT) vs a plan-wide cancel.
/// The distinction is what lets the coordinator prune one branch on a kill
/// instead of failing the whole plan.
pub(super) fn cancel_failure(
    node_id: NodeId,
    node_cancel: &KillSlot,
    plan_cancel: &CancellationToken,
) -> NodeFailure {
    if node_cancel.is_cancelled() && !plan_cancel.is_cancelled() {
        NodeFailure::Killed { node_id }
    } else {
        NodeFailure::Cancelled
    }
}

/// The `StageFailed` error text of a node stopped by a policy's `KillBranch`
/// prune (HPO early stopping). It keeps the word "cancelled", which every
/// status reader already treats as a deliberate stop rather than a crash, and
/// adds "by the control policy" so a reader can tell an early-stopped branch
/// from a cancelled plan.
pub(crate) const CONTROL_PRUNE_MESSAGE: &str = "cancelled by the control policy (branch pruned)";

/// The status text for a cancelled node: [`CONTROL_PRUNE_MESSAGE`] for a
/// targeted prune, `plain` for a plan cancel.
pub(super) fn cancel_message(failure: &NodeFailure, plain: &str) -> String {
    match failure {
        NodeFailure::Killed { .. } => CONTROL_PRUNE_MESSAGE.to_string(),
        _ => plain.to_string(),
    }
}

/// Coordinator-side DIVERGENCE kill (S1 / ADR 0044 P7). Records the offending
/// step's detail in the divergence registry under the emitting node's id
/// (`env.diverged`) BEFORE cancelling its token, so `run_node` — unwinding on
/// the cancel — reads the entry and routes the kill to a retryable
/// `StageError::Diverged` (auto-resume) instead of a permanent branch prune.
///
/// PER-ATTEMPT KILL LATCH (S1 race fix). A REAL diverging trainer emits MANY
/// `{"loss":"nan"}` `StageStep` lines before its `killpg` teardown reaps the
/// subprocess — those stale steps buffer in the coordinator's lossy `broadcast`
/// receiver and arrive AFTER `run_node` has already promoted the kill to
/// `Diverged`, re-armed the slot with a FRESH un-cancelled token, and started
/// attempt 2. A stale step would then find `tok.is_cancelled() == false` (the
/// fresh token), slip past the idempotency guard below, and CANCEL the fresh
/// token — spuriously killing attempt 2 before it even diverged on its own. The
/// `kill_flagged` latch closes that window: once this coordinator has issued a
/// divergence kill for `nid`, it refuses to re-issue one until the node's
/// `StageEvent::StageRetrying` (the new-attempt boundary) clears the latch.
/// Because the single broadcast preserves emission order and `run_node` joins
/// the stage's stdout reader BEFORE emitting `StageRetrying`, ALL of attempt-1's
/// stale NaN steps precede that `StageRetrying` in the stream — so they are all
/// consumed-and-skipped here before the latch clears.
///
/// Idempotent: a no-op if `nid` is already kill-flagged this attempt, or if the
/// token already fired (the `is_cancelled` guard is kept as defense-in-depth for
/// the single-step-per-attempt path). Holds the registry `Mutex` only for a tiny
/// insert — never across an `.await`.
pub(super) fn record_divergence_and_kill(
    nid: Option<NodeId>,
    node_idx: u32,
    stage_name: &str,
    update: &serde_json::Value,
    node_tokens: &HashMap<NodeId, KillSlot>,
    kill_flagged: &mut HashSet<NodeId>,
    env: &NodeEnv,
) {
    let Some(nid) = nid else { return };
    // Already kill-flagged this attempt: a stale buffered step from the SAME
    // (still-in-flight) attempt must not re-fire the kill — and crucially must
    // not cancel a fresh token a divergence retry just re-armed. Cleared at the
    // node's `StageRetrying` (attempt boundary) or on node removal.
    if kill_flagged.contains(&nid) {
        return;
    }
    let Some(tok) = node_tokens.get(&nid) else {
        return;
    };
    if tok.is_cancelled() {
        return;
    }
    // Short, human-readable detail: stage name + the offending step payload (so
    // the surfaced `Diverged` error / status line names WHAT diverged). A step
    // payload can be large, and this string flows into the `Diverged` error +
    // status events + logs, so cap it (a truncated tail is still diagnostic).
    const MAX_DETAIL: usize = 240;
    let mut step = update.to_string();
    if step.len() > MAX_DETAIL {
        // Truncate on a char boundary so the `String` stays valid UTF-8.
        let mut cut = MAX_DETAIL;
        while !step.is_char_boundary(cut) {
            cut -= 1;
        }
        step.truncate(cut);
        step.push('…');
    }
    let detail = format!("{stage_name}: divergence on step {step}");
    {
        let mut reg = env.diverged.lock().unwrap_or_else(|p| p.into_inner());
        reg.insert(nid, detail);
    }
    tracing::warn!(
        "divergence KILL on node {node_idx} ({stage_name}): retryable (auto-resume on retry)"
    );
    // Latch BEFORE cancel: any stale buffered NaN step for this node that the
    // coordinator processes before the node's `StageRetrying` boundary now
    // short-circuits at the `kill_flagged` guard above (so it can't re-fire on
    // the fresh, re-armed token of the next attempt).
    kill_flagged.insert(nid);
    tok.cancel();
}

/// Coordinator-side PRUNE kill: a policy's `KillBranch` on a step that did NOT
/// diverge (HPO early stopping). Cancels the emitting node's token without a
/// divergence-registry entry, so `run_node` unwinds to `NodeFailure::Killed`
/// and the coordinator prunes the branch while the rest of the plan keeps
/// running. A no-op when the node is already kill-flagged for a divergence
/// this attempt, or its token already fired.
pub(super) fn prune_kill(
    nid: Option<NodeId>,
    node_tokens: &HashMap<NodeId, KillSlot>,
    kill_flagged: &HashSet<NodeId>,
) {
    let Some(nid) = nid else { return };
    if kill_flagged.contains(&nid) {
        return;
    }
    if let Some(tok) = node_tokens.get(&nid)
        && !tok.is_cancelled()
    {
        tok.cancel();
    }
}

/// Return the plan-level stop reason that forbids another node launch.
/// Deadline dominates cancellation when both become observable together,
/// matching the coordinator's outer-loop and cache-probe `select!` ordering.
pub(super) fn plan_stop_error(
    deadline: Option<Instant>,
    started: Instant,
    cancel: &CancellationToken,
) -> Option<PlanError> {
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        Some(PlanError::DeadlineExceeded {
            elapsed: started.elapsed(),
        })
    } else if cancel.is_cancelled() {
        Some(PlanError::Cancelled)
    } else {
        None
    }
}

/// Map a `NodeFailure` to a `PlanError`.
pub(super) fn plan_error_of(f: NodeFailure) -> PlanError {
    match f {
        NodeFailure::Cancelled => PlanError::Cancelled,
        NodeFailure::DeadlineExceeded { elapsed } => PlanError::DeadlineExceeded { elapsed },
        // A `Killed` reaching here means a control policy fired on a path
        // that doesn't special-case it (the sequential executor, which wires
        // no policy, so this is unreachable there). Map to Cancelled — a
        // pruned branch is a caller-requested stop, never a stage error.
        NodeFailure::Killed { .. } => PlanError::Cancelled,
        NodeFailure::Stage { idx, stage, source } => PlanError::StageFailed { idx, stage, source },
        NodeFailure::Plan(error) => error,
        NodeFailure::Other(s) => PlanError::Other(s),
        NodeFailure::SpeculationCleanup { path, source } => PlanError::Other(format!(
            "failed to remove private speculation scratch {}: {source}",
            path.display()
        )),
        NodeFailure::SpeculationRollback {
            path,
            source,
            cause,
        } => PlanError::Other(format!(
            "{cause}; failed to roll back speculative publication {}: {source}",
            path.display()
        )),
    }
}
