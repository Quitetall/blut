// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The classifier: what a job's end means for the trial, and the facts it
//! reads from a job's error and resource use.

use super::*;

// ── the classifier ──────────────────────────────────────────────────

/// What a finished launch says, before the retry policy decides.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JobFact {
    /// It finished.
    Ok,
    /// The host had no room: exit 75, `PlanError::NotAdmitted`, or a held
    /// scheduler lock.
    NotAdmitted,
    /// The host's scheduler configuration refuses it.
    HostConfig(String),
    /// Somebody cancelled it.
    Cancelled,
    /// The early-stopping policy stopped it.
    EarlyStopped(StopDecision),
    /// Its loss stopped being a number (`KillOnNaN`).
    Diverged,
    /// It passed its unit's own memory limit (an `oom_kill` in the unit's
    /// `memory.events`).
    OwnOom {
        /// Its peak memory, when measured.
        peak_bytes: Option<u64>,
    },
    /// It was killed under host memory pressure, with no OOM of its own.
    HostKill,
    /// Another process held its checkpoint slot.
    CheckpointBusy,
    /// The transport to where it ran failed.
    Transport,
    /// Node `node` (topological index) reached its hard timeout.
    Timeout {
        /// The node.
        node: u32,
    },
    /// The plan's deadline passed.
    Deadline,
    /// A node exited with this code.
    Exit(i32),
    /// Anything else.
    Other,
}

/// What the driver does after a job.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Next {
    /// Nothing more for this phase.
    Stop,
    /// Try again after `after`, with the RAM need grown when `grow_ram`.
    Retry { after: Duration, grow_ram: bool },
    /// Not an attempt: ask the host again after `after`.
    Again { after: Duration },
    /// Refuse the trial. Not an attempt.
    Refuse(TrialRefusal),
}

/// How a job ended, and what comes next.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Classified {
    pub(crate) outcome: TrialOutcome,
    pub(crate) next: Next,
    pub(crate) stop: Option<StopDecision>,
}

/// What the classifier needs besides the fact.
#[derive(Debug, Clone)]
pub(crate) struct ClassifyCtx<'a> {
    pub(crate) retry: &'a RetrySpec,
    /// A RAM need was declared for the job.
    pub(crate) ram_declared: bool,
    /// What bound each node's hard ceiling, by topological index.
    pub(crate) ceilings: &'a BTreeMap<u32, CeilingSource>,
    /// The launch waited for admission itself: it was not a held
    /// `scheduler.lock`, which fails at once.
    pub(crate) waited: bool,
}

/// The classifier table of docs/EXPERIMENTS.md §9, "EX-driver": the first
/// match wins.
pub(crate) fn classify(fact: &JobFact, ctx: &ClassifyCtx<'_>) -> Classified {
    let on = |cause| ctx.retry.on.contains(&cause);
    let backoff = Duration::from_secs(ctx.retry.backoff_secs);
    let done = |outcome| Classified {
        outcome,
        next: Next::Stop,
        stop: None,
    };
    let retry = |outcome, yes: bool, grow_ram: bool| Classified {
        outcome,
        next: if yes {
            Next::Retry {
                after: backoff,
                grow_ram,
            }
        } else {
            Next::Stop
        },
        stop: None,
    };
    match fact {
        JobFact::Ok => done(TrialOutcome::Completed),
        JobFact::NotAdmitted => Classified {
            outcome: TrialOutcome::NotAdmitted,
            next: Next::Again {
                after: if ctx.waited {
                    Duration::ZERO
                } else {
                    NOT_ADMITTED_RETRY
                },
            },
            stop: None,
        },
        JobFact::HostConfig(reason) => Classified {
            outcome: TrialOutcome::Refused,
            next: Next::Refuse(TrialRefusal::HostConfig {
                reason: reason.clone(),
            }),
            stop: None,
        },
        JobFact::Cancelled => done(TrialOutcome::Cancelled),
        JobFact::EarlyStopped(decision) => Classified {
            outcome: TrialOutcome::EarlyStopped,
            next: Next::Stop,
            stop: Some(decision.clone()),
        },
        JobFact::Diverged => done(TrialOutcome::Diverged),
        // Without a declared need the cap is already the launcher's, which a
        // need can only lower: a retry would die the same way.
        JobFact::OwnOom { .. } if ctx.ram_declared => {
            retry(TrialOutcome::Oom, on(RetryCause::Oom), true)
        }
        JobFact::OwnOom { .. } => done(TrialOutcome::Failed),
        // Batch work is first in line under host pressure; growing its RAM
        // would be wrong, so the same needs go again.
        JobFact::HostKill => retry(TrialOutcome::Preempted, on(RetryCause::Preempted), false),
        JobFact::CheckpointBusy => {
            retry(TrialOutcome::Failed, on(RetryCause::CheckpointBusy), false)
        }
        JobFact::Transport => retry(TrialOutcome::Lost, on(RetryCause::HostLost), false),
        JobFact::Timeout { node } => {
            let source = ctx
                .ceilings
                .get(node)
                .copied()
                .unwrap_or(CeilingSource::Declared);
            done(budget::outcome_for_timeout(source))
        }
        JobFact::Deadline => done(TrialOutcome::TimedOut),
        JobFact::Exit(code) => retry(
            TrialOutcome::Failed,
            ctx.retry.exit_codes.contains(code),
            false,
        ),
        JobFact::Other => done(TrialOutcome::Failed),
    }
}

/// What `result`, the launch of job `job_id`, says. `stopped` is the
/// early-stopping decision: a prune, never a failure.
pub(super) fn fact_of(
    result: &Result<String>,
    job_id: &str,
    stopped: Option<StopDecision>,
) -> JobFact {
    let err = match result {
        Ok(_) => return stopped.map_or(JobFact::Ok, JobFact::EarlyStopped),
        Err(err) => err,
    };
    error_fact(err, stopped, |idx, stage| {
        crate::paths::job_dir(job_id)
            .ok()
            .and_then(|dir| last_usage(&dir, idx, stage))
    })
}

/// [`fact_of`] for a failed launch, with `usage` reading a node's newest
/// `usage.json`.
pub(crate) fn error_fact(
    err: &anyhow::Error,
    stopped: Option<StopDecision>,
    usage: impl Fn(u32, &str) -> Option<Usage>,
) -> JobFact {
    if let Some(refusal) = err
        .chain()
        .find_map(|c| c.downcast_ref::<crate::broker::HostConfigRefusal>())
    {
        return JobFact::HostConfig(refusal.reason.clone());
    }
    let plan = err.chain().find_map(|c| c.downcast_ref::<PlanError>());
    match plan {
        Some(PlanError::NotAdmitted { .. }) => return JobFact::NotAdmitted,
        Some(PlanError::Cancelled) => return JobFact::Cancelled,
        _ => {}
    }
    if let Some(decision) = stopped {
        return JobFact::EarlyStopped(decision);
    }
    match plan {
        Some(PlanError::DeadlineExceeded { .. }) => JobFact::Deadline,
        Some(PlanError::StageFailed { idx, stage, source }) => match source {
            StageError::Cancelled => JobFact::Cancelled,
            StageError::Diverged { .. } => JobFact::Diverged,
            StageError::OutOfMemory { .. } => JobFact::OwnOom {
                peak_bytes: usage(*idx, stage).and_then(|u| u.peak_ram_bytes),
            },
            StageError::CheckpointBusy { .. } => JobFact::CheckpointBusy,
            StageError::Timeout { .. } => JobFact::Timeout { node: *idx },
            StageError::Execution(failure)
                if matches!(
                    failure.kind,
                    crate::framework::execution::ExecutionFailureKind::Transport
                        | crate::framework::execution::ExecutionFailureKind::Disconnected
                ) =>
            {
                JobFact::Transport
            }
            _ => usage(*idx, stage).map_or(JobFact::Other, |u| usage_fact(&u)),
        },
        _ => JobFact::Other,
    }
}

/// `usage.json` of a command's attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub(crate) struct Usage {
    #[serde(default)]
    pub(crate) peak_ram_bytes: Option<u64>,
    #[serde(default)]
    pub(crate) oom_kills: Option<u64>,
    #[serde(default)]
    pub(crate) exit_code: Option<i32>,
}

/// What a failed node's last `usage.json` says.
pub(crate) fn usage_fact(usage: &Usage) -> JobFact {
    if usage.oom_kills.unwrap_or(0) > 0 {
        return JobFact::OwnOom {
            peak_bytes: usage.peak_ram_bytes,
        };
    }
    match usage.exit_code {
        Some(EXIT_TEMPFAIL) => JobFact::NotAdmitted,
        // SIGKILL with no OOM of its own: the kernel or systemd-oomd under
        // host memory pressure.
        Some(137 | -9) => JobFact::HostKill,
        Some(code) => JobFact::Exit(code),
        None => JobFact::Other,
    }
}

/// The newest attempt's `usage.json` of node `idx`.
fn last_usage(job_dir: &Path, idx: u32, stage: &str) -> Option<Usage> {
    let logs = job_dir.join("logs").join(format!("{idx}-{stage}"));
    let newest = std::fs::read_dir(&logs)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let n: u32 = name.strip_prefix("attempt-")?.parse().ok()?;
            Some((n, e.path()))
        })
        .max_by_key(|(n, _)| *n)?
        .1;
    let body = std::fs::read(newest.join("usage.json")).ok()?;
    serde_json::from_slice(&body).ok()
}
