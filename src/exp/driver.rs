// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Runs one trial to its end: the body of its systemd unit, and of
//! `blut exp submit --foreground`. Written by package EX-driver
//! (docs/EXPERIMENTS.md §9, "EX-driver").
//!
//! There is no daemon. A driver is a transient process that reads the
//! experiment ledger, launches the next job the trial needs, records how it
//! ended and exits. It resumes by phase from the ledger and never runs
//! finished work again:
//!
//! 1. **Lock.** A non-blocking `flock` on
//!    `<exp state>/<exp>/trials/<trial>.lock`. A second driver of the same
//!    trial exits 0.
//! 2. **Startup.** `exp::reconcile`, then every job of the trial that was
//!    started and never ended: a finished one is recorded from its directory
//!    (an eval job is scored), a running one, whose driver was lost, is
//!    stopped and recorded `lost`.
//! 3. **Phases.** Train once, then one eval job per subject (D4). Attempts
//!    are counted per role, and per subject for eval; a job that was not
//!    admitted, refused by the host's configuration or lost before admission
//!    is not an attempt.
//! 4. **Gates** before each launch, in order: cancelled or paused, approval,
//!    attempts, preflight, the first champion, the deadline, an external
//!    champion, and the budget, which appends the `TrialStarted`.
//! 5. **Bookkeeping.** The arm's verdict (rescoring what a config-level one
//!    lacks), the promotion policy, the first champion or its repin, and
//!    verdicts that waited for the champion's seeds. The policy is applied
//!    to a verdict on record too, so a driver killed between recording a
//!    verdict and applying it leaves the move to the next one; the champion
//!    still moves once.
//! 6. **Chain.** A detached driver starts the next approved trials while
//!    fewer than `max_parallel` run.
//!
//! The process exits 0 once it recorded a terminal outcome, and non-zero
//! only when it could record nothing, so systemd starts it again.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use blut_types::admission::QueueClass;
use blut_types::experiment::{
    ApprovalRule, ApprovalState, ArmCreated, CHAMPION_ALIAS, ChangeCause, Decision, Direction,
    EvalSubject, ExpRecord, ExpVerdict, ExperimentDeclared, ExperimentSpec, FindingLevel, Needs,
    PreflightOutcome, PreflightRecord, RescoreChampion, RetryCause, RetrySpec, ScoredSubject,
    StateChange, StopDecision, SuitePins, TrialEnded, TrialMarker, TrialOutcome, TrialPurpose,
    TrialQueued, TrialRefusal, TrialRefused, TrialRole, TrialSpec, TrialStarted, VerdictAction,
    VerdictRecorded, arm_seed_alias,
};
use serde::{Deserialize, Serialize};

use super::budget::{self, CeilingSource, NodeEstimateInput, ProjectionRequest};
use super::champion::{self, Folded, PolicyOutcome};
use super::ledger::{ExpLedger, ExpLedgerRead};
use super::preflight::{FrozenArm, GpuWait, PreflightRequest};
use super::verdict::{self, RescoreNeed, Side, VerdictRecord};
use crate::framework::error::StageError;
use crate::framework::plan::CompiledPlan;
use crate::framework::resource::Resource;
use crate::framework::retry::StageTimeout;
use crate::framework::{Catalog, PlanError};
use crate::run_facts::RunFacts;

/// How long a driver waits before asking again when the host had no room
/// and the launch did not wait itself (a held `scheduler.lock` fails at
/// once).
pub(crate) const NOT_ADMITTED_RETRY: Duration = Duration::from_secs(30);

/// Rounds of config-level rescoring while the eval code digest keeps moving.
const RESCORE_ROUNDS: u32 = 2;

/// Rounds of rescoring a new champion after a stale verdict.
const STALE_ROUNDS: u32 = 3;

/// The arm whose trials train the first champion (`exp champion set --train`).
pub(crate) const BOOTSTRAP_ARM: &str = "champion-0";

/// How long the startup waits for a lost job's processes to stop.
const ORPHAN_GRACE: Duration = Duration::from_secs(10);

/// RAM is grown by this factor, as num / den, after an own-limit OOM.
const RAM_GROWTH: (u64, u64) = (3, 2);

// `EX_TEMPFAIL`: the host had no room.
use crate::cli::exit::EXIT_NOT_ADMITTED as EXIT_TEMPFAIL;

// ── the entry points ────────────────────────────────────────────────

/// Run the jobs trial `trial_id` of `exp` still needs, record how each ended
/// and reach a verdict when it was the last one. In this process, with no
/// chain of further drivers (`blut exp submit --foreground`).
///
/// A trial another driver holds, or one that waits (paused, or for an
/// approval), returns [`TrialOutcome::Refused`] without recording anything;
/// a refused one returns the same after its `trial_refused` line.
#[allow(dead_code)] // read by EX-submit
pub(crate) async fn run_trial(
    reg: &Catalog,
    exp: &str,
    trial_id: &str,
) -> anyhow::Result<TrialOutcome> {
    run_trial_with(reg, exp, trial_id, &HostPromoter).await
}

/// Drive trial `trial_id` of `exp` in this process, with no chain of
/// further drivers, as `exp submit --foreground` does, with `promoter`
/// applying the promotion policy to the verdicts it records. The seam the
/// tests stop or steer a driver at (tests/exp_driver_policy.rs);
/// [`HostPromoter`] is the real policy.
pub async fn run_trial_with(
    reg: &Catalog,
    exp: &str,
    trial_id: &str,
    promoter: &dyn Promoter,
) -> anyhow::Result<TrialOutcome> {
    let opts = DriveOptions::new(exp, trial_id);
    let driven = drive_with(reg, &opts, &HostPreflight, promoter).await?;
    Ok(match driven {
        Driven::Ended(outcome) => outcome,
        Driven::Busy | Driven::Waiting(_) | Driven::Refused(_) => TrialOutcome::Refused,
    })
}

/// How [`drive`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DriveOptions {
    /// The experiment.
    pub(crate) exp: String,
    /// The trial.
    pub(crate) trial_id: String,
    /// The experiment's tenant, when its name is in several.
    pub(crate) tenant: Option<String>,
    /// Running as the trial's unit: its `TrialStarted` names the unit, and
    /// the next queued trials are started when it ends.
    pub(crate) detached: bool,
}

impl DriveOptions {
    /// Trial `trial_id` of `exp`, in the foreground.
    pub(crate) fn new(exp: impl Into<String>, trial_id: impl Into<String>) -> Self {
        Self {
            exp: exp.into(),
            trial_id: trial_id.into(),
            tenant: None,
            detached: false,
        }
    }
}

/// How a driver run ended.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Driven {
    /// Another driver holds the trial. Nothing was done.
    Busy,
    /// The trial may not start now: paused, cancelled, refused before, or
    /// waiting for an approval or for the first champion. Nothing was
    /// recorded.
    Waiting(String),
    /// The trial was refused; its `trial_refused` line is written.
    Refused(TrialRefusal),
    /// The trial's last job ended so.
    Ended(TrialOutcome),
}

/// Runs a preflight. [`HostPreflight`] runs the real one; tests pass their
/// own.
#[async_trait::async_trait(?Send)]
pub(crate) trait Preflighter {
    /// Check `arm` of `exp` as `req` says.
    async fn run(
        &self,
        reg: &Catalog,
        exp: &str,
        arm: &str,
        req: PreflightRequest,
    ) -> Result<PreflightRecord>;
}

/// [`super::preflight::run`].
pub(crate) struct HostPreflight;

#[async_trait::async_trait(?Send)]
impl Preflighter for HostPreflight {
    async fn run(
        &self,
        reg: &Catalog,
        exp: &str,
        arm: &str,
        req: PreflightRequest,
    ) -> Result<PreflightRecord> {
        super::preflight::run(reg, exp, arm, req).await
    }
}

/// Applies the experiment's promotion policy to a recorded verdict.
/// [`HostPromoter`] applies the real one; tests pass their own, to stop a
/// driver between recording a verdict and applying it, or to move the
/// champion first.
#[async_trait::async_trait(?Send)]
pub trait Promoter {
    /// Do what the policy says with `recorded` ([`champion::apply_policy`]).
    async fn apply(
        &self,
        src: &champion::Sources,
        recorded: &VerdictRecorded,
    ) -> Result<PolicyOutcome>;
}

/// [`champion::apply_policy`].
pub struct HostPromoter;

#[async_trait::async_trait(?Send)]
impl Promoter for HostPromoter {
    async fn apply(
        &self,
        src: &champion::Sources,
        recorded: &VerdictRecorded,
    ) -> Result<PolicyOutcome> {
        champion::apply_policy(src, recorded).await
    }
}

/// Lock the trial, drive it to its end, and, detached, start the next
/// queued trials.
pub(crate) async fn drive(
    reg: &Catalog,
    opts: &DriveOptions,
    preflight: &dyn Preflighter,
) -> Result<Driven> {
    drive_with(reg, opts, preflight, &HostPromoter).await
}

/// [`drive`], with `promoter` applying the promotion policy.
pub(crate) async fn drive_with(
    reg: &Catalog,
    opts: &DriveOptions,
    preflight: &dyn Preflighter,
    promoter: &dyn Promoter,
) -> Result<Driven> {
    let state_dir = crate::paths::exp_state_dir()?;
    let Some(_lock) = lock_trial(&state_dir, &opts.exp, &opts.trial_id)? else {
        eprintln!("trial {} has a driver already", opts.trial_id);
        return Ok(Driven::Busy);
    };
    let mut driver = Driver::new(reg, opts, preflight, promoter, state_dir)?;
    driver.startup().await?;
    let driven = driver.run().await?;
    if opts.detached
        && let Err(error) = driver.chain()
    {
        eprintln!("start the next trials of {}: {error:#}", opts.exp);
    }
    Ok(driven)
}

/// Take `<state>/<exp>/trials/<trial>.lock`; `None` when another process
/// holds it.
fn lock_trial(state_dir: &Path, exp: &str, trial: &str) -> Result<Option<crate::fslock::Guard>> {
    let dir = trials_dir(state_dir, exp);
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let path = dir.join(format!("{trial}.lock"));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    crate::fslock::try_lock_exclusive(file).with_context(|| format!("lock {}", path.display()))
}

fn trials_dir(state_dir: &Path, exp: &str) -> PathBuf {
    state_dir.join(exp).join("trials")
}

// ── what the ledger says about one trial ────────────────────────────

/// The records a trial's jobs are built from, read again before each step.
struct Trial {
    tenant: String,
    queued: TrialQueued,
    /// The `trial_queued` line's place in the ledger.
    queued_pos: usize,
    /// The `arm_created` line of the trial's config fingerprint.
    arm: ArmCreated,
    /// The newest declaration: budget, promotion and approval as they are now.
    declared: ExperimentDeclared,
    /// The pins of the declaration of the trial's suite hash. A later
    /// declaration never re-points a queued trial.
    pins: Option<SuitePins>,
    suite_hash: String,
    spec_dir: PathBuf,
}

impl Trial {
    /// The trial in `read`, or why it cannot run.
    fn of(read: &ExpLedgerRead, opts: &DriveOptions) -> Result<Self> {
        let tenant = opts.tenant.as_deref().map(super::spec::tenant_key);
        let (queued_pos, queued) = read
            .records
            .iter()
            .enumerate()
            .rev()
            .find_map(|(pos, record)| match record {
                ExpRecord::TrialQueued(q)
                    if q.experiment == opts.exp
                        && q.trial_id == opts.trial_id
                        && tenant
                            .as_deref()
                            .is_none_or(|t| super::spec::tenant_key(&q.tenant) == t) =>
                {
                    Some((pos, q))
                }
                _ => None,
            })
            .ok_or_else(|| {
                anyhow!(
                    "experiment `{}` has queued no trial `{}`",
                    opts.exp,
                    opts.trial_id
                )
            })?;
        let declared = champion::find(read, Some(&queued.tenant), &queued.experiment)?.clone();
        let arm = read
            .records
            .iter()
            .rev()
            .find_map(|record| match record {
                ExpRecord::ArmCreated(a)
                    if a.experiment == queued.experiment
                        && a.tenant == queued.tenant
                        && a.arm == queued.arm
                        && a.config_fingerprint == queued.config_fingerprint =>
                {
                    Some(a.clone())
                }
                _ => None,
            })
            .ok_or_else(|| {
                anyhow!(
                    "arm `{}` of `{}` has no config {}",
                    queued.arm,
                    queued.experiment,
                    queued.config_fingerprint
                )
            })?;
        let declarations = || {
            read.records.iter().rev().filter_map(|record| match record {
                ExpRecord::ExperimentDeclared(d)
                    if d.experiment == queued.experiment && d.tenant == queued.tenant =>
                {
                    Some(d)
                }
                _ => None,
            })
        };
        let of_suite = match &queued.suite_hash {
            Some(hash) => declarations().find(|d| d.suite_hash == *hash),
            None => declarations().next(),
        }
        .unwrap_or(&declared);
        let spec_dir = if of_suite.spec_dir.is_empty() {
            let search = super::spec::SpecSearch::from_env(None)?;
            super::spec::find_spec_dir(&queued.experiment, &queued.tenant, &search)?.dir
        } else {
            PathBuf::from(&of_suite.spec_dir)
        };
        Ok(Self {
            tenant: queued.tenant.clone(),
            queued_pos,
            pins: of_suite.suite_pins.clone(),
            suite_hash: queued
                .suite_hash
                .clone()
                .unwrap_or_else(|| of_suite.suite_hash.clone()),
            arm,
            declared,
            spec_dir,
            queued: queued.clone(),
        })
    }

    fn exp(&self) -> &str {
        &self.queued.experiment
    }

    fn id(&self) -> &str {
        &self.queued.trial_id
    }

    /// Whether this trial trains. A rescore scores checkpoints that exist.
    fn trains(&self) -> bool {
        !matches!(
            self.queued.purpose,
            TrialPurpose::ChampionRescore | TrialPurpose::ConfigRescore
        )
    }

    /// The trial's jobs since its newest `trial_queued` line.
    fn jobs<'a>(&self, read: &'a ExpLedgerRead) -> Jobs<'a> {
        Jobs::of(read, self.queued_pos, &self.tenant, self.exp(), self.id())
    }

    /// The trial's spec, from its declared spec directory: the trial keys,
    /// the suite, the retry policy and the queue class are not in the ledger.
    fn spec(&self) -> Result<ExperimentSpec> {
        super::spec::load_experiment(&self.spec_dir)
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("the spec of experiment {}", self.exp()))
    }
}

/// A trial's jobs since it was queued.
struct Jobs<'a> {
    starts: Vec<&'a TrialStarted>,
    ends: BTreeMap<&'a str, &'a TrialEnded>,
    approved: bool,
    refused: bool,
}

impl<'a> Jobs<'a> {
    fn of(read: &'a ExpLedgerRead, from: usize, tenant: &str, exp: &str, trial: &str) -> Self {
        let mut jobs = Jobs {
            starts: Vec::new(),
            ends: BTreeMap::new(),
            approved: false,
            refused: false,
        };
        for record in read.records.iter().skip(from + 1) {
            if record.tenant() != tenant || record.experiment() != Some(exp) {
                continue;
            }
            match record {
                ExpRecord::TrialStarted(s) if s.trial_id == trial => jobs.starts.push(s),
                ExpRecord::TrialEnded(e) if e.trial_id == trial => {
                    jobs.ends.insert(e.job_id.as_str(), e);
                }
                ExpRecord::TrialApproved(a) if a.trial_id == trial => jobs.approved = true,
                ExpRecord::TrialRefused(r) if r.trial_id == trial => jobs.refused = true,
                _ => {}
            }
        }
        jobs
    }

    fn end(&self, job_id: &str) -> Option<&'a TrialEnded> {
        self.ends.get(job_id).copied()
    }

    /// Started jobs with no end.
    fn open(&self) -> Vec<&'a TrialStarted> {
        self.starts
            .iter()
            .copied()
            .filter(|s| !self.ends.contains_key(s.job_id.as_str()))
            .collect()
    }

    /// The jobs of `role`, oldest first, with their ends.
    fn of_role(&self, role: TrialRole) -> Vec<(&'a TrialStarted, Option<&'a TrialEnded>)> {
        self.starts
            .iter()
            .copied()
            .filter(|s| s.role == role)
            .map(|s| (s, self.end(&s.job_id)))
            .collect()
    }

    /// The newest train job that left a model, when one did.
    fn trained(&self) -> Option<(&'a TrialStarted, &'a TrialEnded)> {
        self.of_role(TrialRole::Train)
            .into_iter()
            .rev()
            .find_map(|(s, e)| e.filter(|e| left_a_model(e.outcome)).map(|e| (s, e)))
    }
}

/// A train job that ended so has a checkpoint: completed, stopped early or
/// diverged. Only a completed one is scored.
fn left_a_model(outcome: TrialOutcome) -> bool {
    matches!(
        outcome,
        TrialOutcome::Completed | TrialOutcome::EarlyStopped | TrialOutcome::Diverged
    )
}

/// Whether a job counts as an attempt. Not admitted never does, and neither
/// does a job lost before any node was admitted (`admitted`).
pub(crate) fn counts(end: Option<&TrialEnded>, admitted: impl Fn(&str) -> bool) -> bool {
    match end {
        None => true,
        Some(end) => match end.outcome {
            TrialOutcome::NotAdmitted | TrialOutcome::Refused => false,
            TrialOutcome::Lost => admitted(&end.job_id),
            _ => true,
        },
    }
}

/// Whether job `job_id` had a node admitted: a `stage_admitted` line in its
/// `status.jsonl`, or a `stage_begin` one, since without a host layer a node
/// that never waited reports no admission and only begins.
fn was_admitted(job_id: &str) -> bool {
    let Ok(dir) = crate::paths::job_dir(job_id) else {
        return false;
    };
    crate::jobs::read_status_lines_at(&dir)
        .unwrap_or_default()
        .iter()
        .any(|line| line.contains("\"stage_admitted\"") || line.contains("\"stage_begin\""))
}

/// Whether a job that ended `outcome` is tried again by a later driver.
/// Exit-code retries and a busy checkpoint are decided by the driver that saw
/// the job end, since the ledger does not keep their cause.
pub(crate) fn retried_later(outcome: TrialOutcome, retry: &RetrySpec, ram_declared: bool) -> bool {
    let on = |cause| retry.on.contains(&cause);
    match outcome {
        TrialOutcome::NotAdmitted => true,
        TrialOutcome::Lost => on(RetryCause::DriverLost) || on(RetryCause::HostLost),
        TrialOutcome::Oom => on(RetryCause::Oom) && ram_declared,
        TrialOutcome::Preempted => on(RetryCause::Preempted),
        _ => false,
    }
}

// ── which checkpoints an eval phase scores ──────────────────────────

/// One eval job's checkpoint.
#[derive(Debug, Clone, PartialEq)]
struct Subject {
    role: TrialRole,
    purpose: TrialPurpose,
    scored: ScoredSubject,
    location: EvalSubject,
}

impl Subject {
    fn model_id(&self) -> &str {
        self.scored.model_id()
    }
}

/// A line of `trials/<trial>.jobs.jsonl`: which checkpoint an eval job
/// scores. `TrialStarted` does not name it, and a job lost before it ended
/// would leave it unknown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct JobNote {
    job_id: String,
    role: TrialRole,
    model_id: String,
}

fn notes_path(state_dir: &Path, exp: &str, trial: &str) -> PathBuf {
    trials_dir(state_dir, exp).join(format!("{trial}.jobs.jsonl"))
}

fn read_notes(path: &Path) -> BTreeMap<String, JobNote> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<JobNote>(line).ok())
        .map(|note| (note.job_id.clone(), note))
        .collect()
}

fn append_note(path: &Path, note: &JobNote) -> Result<()> {
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("open {}", path.display()))?;
    writeln!(file, "{}", serde_json::to_string(note)?)
        .with_context(|| format!("write {}", path.display()))
}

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
fn fact_of(result: &Result<String>, job_id: &str, stopped: Option<StopDecision>) -> JobFact {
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

// ── the driver ──────────────────────────────────────────────────────

/// What a driver does next.
enum Step {
    Launch(Box<NextJob>),
    Refuse(TrialRefusal),
    Wait(String),
    /// Every phase is done.
    Finished,
    /// The last job ended so and is not tried again.
    Failed(TrialOutcome),
}

struct NextJob {
    role: TrialRole,
    attempt: u32,
    subject: Option<Subject>,
}

struct Driver<'r> {
    reg: &'r Catalog,
    opts: &'r DriveOptions,
    preflight: &'r dyn Preflighter,
    promoter: &'r dyn Promoter,
    state_dir: PathBuf,
    ledger: ExpLedger,
    /// Jobs the classifier of this process said to try again, whatever
    /// their recorded outcome.
    retry_jobs: BTreeSet<String>,
    /// How many own-limit OOMs grew the RAM need.
    ram_growth: u32,
    /// The trial's last terminal outcome.
    last: Option<TrialOutcome>,
}

impl<'r> Driver<'r> {
    fn new(
        reg: &'r Catalog,
        opts: &'r DriveOptions,
        preflight: &'r dyn Preflighter,
        promoter: &'r dyn Promoter,
        state_dir: PathBuf,
    ) -> Result<Self> {
        Ok(Self {
            reg,
            opts,
            preflight,
            promoter,
            state_dir,
            ledger: ExpLedger::at(crate::paths::exp_ledger_path()?),
            retry_jobs: BTreeSet::new(),
            ram_growth: 0,
            last: None,
        })
    }

    fn read(&self) -> Result<ExpLedgerRead> {
        self.ledger
            .read()
            .with_context(|| format!("read {}", self.ledger.path().display()))
    }

    fn notes(&self) -> PathBuf {
        notes_path(&self.state_dir, &self.opts.exp, &self.opts.trial_id)
    }

    // ── startup ─────────────────────────────────────────────────────

    /// Reconcile the champion, then end every job a lost driver left open.
    async fn startup(&mut self) -> Result<()> {
        let sources = champion::Sources::from_env()?;
        if let Err(error) = super::reconcile::reconcile(&sources, None, Some(&self.opts.exp)) {
            eprintln!("reconcile {}: {error:#}", self.opts.exp);
        }
        let read = self.read()?;
        let trial = Trial::of(&read, self.opts)?;
        let open: Vec<TrialStarted> = trial.jobs(&read).open().into_iter().cloned().collect();
        drop(read);
        for started in open {
            self.end_orphan(&trial, &started).await?;
        }
        Ok(())
    }

    /// End a job the previous driver left: a finished one from its directory
    /// (an eval job is scored, a train job registered), a running one is
    /// stopped and lost.
    async fn end_orphan(&mut self, trial: &Trial, started: &TrialStarted) -> Result<()> {
        let job = started.job_id.as_str();
        let exists = crate::paths::job_dir(job).is_ok_and(|d| d.is_dir());
        let outcome = match crate::jobs::read_state(job).ok() {
            Some(crate::jobs::JobState::Done) => TrialOutcome::Completed,
            Some(crate::jobs::JobState::Cancelled) => TrialOutcome::Cancelled,
            _ => {
                // Its node units may outlive the driver: stop them first.
                if exists && let Err(error) = crate::jobs::cancel_job(job, ORPHAN_GRACE).await {
                    eprintln!("stop the units of lost job {job}: {error}");
                }
                TrialOutcome::Lost
            }
        };
        eprintln!(
            "trial {}: {} job {job} of the previous driver ended {outcome:?}",
            trial.id(),
            role_name(started.role)
        );
        let mut ended =
            TrialEnded::new(started, champion::now_unix(), outcome).with_gpu_ms(gpu_ms_of(job));
        if let Ok(dir) = crate::paths::job_dir(job)
            && exists
        {
            ended = ended.with_findings(super::diagnose::findings(&dir));
        }
        if outcome == TrialOutcome::Completed {
            if started.role == TrialRole::Train {
                if let Err(error) = super::aliases::on_train_end(job) {
                    eprintln!("register the model of train job {job}: {error}");
                }
            } else {
                let note = read_notes(&self.notes()).get(job).cloned();
                match self.score_orphan(trial, job, note.as_ref()) {
                    Ok(id) => ended = ended.with_scorecard_id(Some(id)),
                    Err(error) => {
                        eprintln!("score eval job {job}: {error:#}");
                        ended.outcome = TrialOutcome::Failed;
                    }
                }
            }
        }
        Ok(self.ledger.append(&ended.into())?)
    }

    // ── the phases ──────────────────────────────────────────────────

    async fn run(&mut self) -> Result<Driven> {
        loop {
            let read = self.read()?;
            let trial = Trial::of(&read, self.opts)?;
            if let Some(waiting) = waits(&read, &trial) {
                return Ok(waiting);
            }
            let spec = trial.spec()?;
            let step = self.next_step(&read, &trial, &spec)?;
            drop(read);
            match step {
                Step::Launch(job) => {
                    if let Some(driven) = self.launch(&trial, &spec, *job).await? {
                        return Ok(driven);
                    }
                }
                Step::Refuse(refusal) => return self.refuse(&trial, refusal),
                Step::Wait(why) => {
                    eprintln!("{why}");
                    return Ok(Driven::Waiting(why));
                }
                Step::Finished => {
                    self.bookkeeping(&trial, &spec).await?;
                    return Ok(Driven::Ended(self.last.unwrap_or(TrialOutcome::Completed)));
                }
                Step::Failed(outcome) => {
                    self.bookkeeping(&trial, &spec).await?;
                    return Ok(Driven::Ended(outcome));
                }
            }
        }
    }

    /// What the trial needs next.
    fn next_step(
        &self,
        read: &ExpLedgerRead,
        trial: &Trial,
        spec: &ExperimentSpec,
    ) -> Result<Step> {
        let jobs = trial.jobs(read);
        let folded = Folded::of(read, &trial.declared);
        if trial.queued.arm != BOOTSTRAP_ARM && !folded.is_open(&trial.queued.arm) {
            return Ok(Step::Refuse(TrialRefusal::ArmClosed));
        }

        // The train phase. A lost eval job never trains again.
        if trial.trains() {
            match jobs.trained() {
                Some((_, end)) if end.outcome != TrialOutcome::Completed => {
                    return Ok(Step::Finished);
                }
                Some(_) => {}
                None => {
                    let trains = jobs.of_role(TrialRole::Train);
                    if let Some((s, Some(end))) = trains.last()
                        && !self.retry_jobs.contains(&s.job_id)
                        && !retried_later(end.outcome, &spec.retry, ram_need_declared(spec, trial))
                    {
                        return Ok(Step::Failed(end.outcome));
                    }
                    let attempts = trains
                        .iter()
                        .filter(|(_, e)| counts(*e, was_admitted))
                        .count();
                    return gate_launch(
                        read,
                        trial,
                        spec,
                        &folded,
                        TrialRole::Train,
                        attempts,
                        None,
                    );
                }
            }
        }

        // The eval phase: one job per subject.
        let notes = read_notes(&self.notes());
        for subject in self.subjects(read, trial, spec, &folded)? {
            let starts = subject_jobs(read, &jobs, &subject, &notes);
            if starts
                .iter()
                .any(|(_, e)| e.is_some_and(|e| e.scorecard_id.is_some()))
            {
                continue;
            }
            if let Some((s, Some(end))) = starts.last()
                && !self.retry_jobs.contains(&s.job_id)
                && !retried_later(end.outcome, &spec.retry, false)
            {
                return Ok(Step::Failed(end.outcome));
            }
            let attempts = starts
                .iter()
                .filter(|(_, e)| counts(*e, was_admitted))
                .count();
            return gate_launch(
                read,
                trial,
                spec,
                &folded,
                subject.role,
                attempts,
                Some(subject),
            );
        }
        Ok(Step::Finished)
    }

    /// The checkpoints this trial's eval phase scores, in order: its own,
    /// then the champion's when it is scored beside every trial; for a
    /// config rescore, what the arm's verdict lacks.
    fn subjects(
        &self,
        read: &ExpLedgerRead,
        trial: &Trial,
        spec: &ExperimentSpec,
        folded: &Folded<'_>,
    ) -> Result<Vec<Subject>> {
        let q = &trial.queued;
        let mut out = Vec::new();
        if trial.trains() {
            let jobs = trial.jobs(read);
            let Some((started, end)) = jobs.trained() else {
                return Ok(out);
            };
            if end.outcome != TrialOutcome::Completed {
                return Ok(out);
            }
            let alias = arm_seed_alias(&q.arm, q.seed);
            let label = format!("{}.s{}", q.arm, q.seed);
            let location = registry_subject(trial, &alias, &label)?.ok_or_else(|| {
                anyhow!(
                    "`{alias}` points at no checkpoint with a known location after train job {}",
                    started.job_id
                )
            })?;
            out.push(Subject {
                role: TrialRole::Eval,
                purpose: q.purpose,
                scored: ScoredSubject::Trial {
                    arm: q.arm.clone(),
                    trial_id: q.trial_id.clone(),
                    seed: q.seed,
                    seed_index: q.seed_index,
                    run_uid: started.job_id.clone(),
                    model_id: location.model_id.clone(),
                    config_fingerprint: q.config_fingerprint.clone(),
                },
                location,
            });
        }
        let scores_champion = match q.purpose {
            TrialPurpose::ChampionRescore => true,
            TrialPurpose::ChampionBootstrap | TrialPurpose::ConfigRescore => false,
            _ => spec.suite.rescore_champion == RescoreChampion::PerTrial,
        };
        if scores_champion
            && let Some((_, champion)) = folded.moves.last()
            && out.iter().all(|s| s.model_id() != champion.to.model_id)
            && let Some(location) = registry_subject(trial, CHAMPION_ALIAS, CHAMPION_ALIAS)?
        {
            out.push(Subject {
                role: TrialRole::ChampionEval,
                purpose: q.purpose,
                scored: ScoredSubject::Champion {
                    model_id: location.model_id.clone(),
                    config_fingerprint: champion
                        .pins
                        .as_ref()
                        .map(|p| p.config_fingerprint.clone())
                        .unwrap_or_default(),
                },
                location,
            });
        }
        if q.purpose == TrialPurpose::ConfigRescore {
            let src = verdict::Sources::from_env()?;
            for need in verdict::missing(&src, Some(&trial.tenant), trial.exp(), &q.arm)? {
                out.extend(rescore_subject(&need));
            }
        }
        Ok(out)
    }

    /// Gate 3a, then build, reserve (gate 6), launch and record one job.
    /// `Some` ends the driver run.
    async fn launch(
        &mut self,
        trial: &Trial,
        spec: &ExperimentSpec,
        job: NextJob,
    ) -> Result<Option<Driven>> {
        if job.role == TrialRole::Train
            && let Some(refusal) = self.preflight_gate(trial, spec).await?
        {
            return self.refuse(trial, refusal).map(Some);
        }
        if job.role == TrialRole::Train && trial.queued.purpose == TrialPurpose::ChampionBootstrap {
            self.claim_model_name(trial)?;
        }
        let purpose = job
            .subject
            .as_ref()
            .map_or(trial.queued.purpose, |s| s.purpose);
        let marker = TrialMarker::new(
            trial.exp(),
            &trial.tenant,
            &trial.queued.arm,
            trial.queued.seed,
            trial.queued.seed_index,
            job.role,
            purpose,
        )
        .with_config_fingerprint(trial.queued.config_fingerprint.clone());
        let tspec =
            super::trial::trial_spec(spec, &trial.arm.resolved, &marker, trial.pins.clone());
        let tenant = crate::tenant::Tenant::parse(&trial.tenant)
            .ok_or_else(|| anyhow!("`{}` is not a valid tenant", trial.tenant))?;
        let job_id = crate::jobs::new_job_id();
        let read = self.read()?;

        // The plan.
        let (name, mut plan, model_node, workloads) = match &job.subject {
            None => {
                let mut inputs = super::trial::TrainInputs::from_host(&tspec)?;
                let script = trial
                    .arm
                    .resolved
                    .target
                    .as_ref()
                    .is_some_and(|t| t.decl.is_some());
                if script && tspec.timeout_secs.is_none() {
                    let estimate = budget::preflight_estimate_ms(
                        &read,
                        &trial.tenant,
                        trial.exp(),
                        &trial.queued.config_fingerprint,
                    );
                    let ms = budget::script_timeout_ms(None, &trial.declared.budget, estimate);
                    inputs = inputs.with_default_timeout_secs(Some(ms.div_ceil(1000)));
                }
                let built = super::trial::build_train_plan_with(self.reg, &tspec, &inputs)?;
                let workloads: Vec<NodeEstimateInput> = built
                    .workloads
                    .iter()
                    .map(|w| {
                        NodeEstimateInput::new(w.workload.clone(), w.gpu_count).with_timeout_ms(
                            w.timeout
                                .map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX)),
                        )
                    })
                    .collect();
                (
                    tspec.recipe.clone(),
                    built.plan,
                    Some(built.model_node),
                    workloads,
                )
            }
            Some(subject) => {
                let plan = super::trial::build_eval_plan(
                    self.reg,
                    spec,
                    trial.pins.as_ref(),
                    &subject.location,
                    None,
                )?;
                let workloads = workloads_of(&plan)?;
                (plan.name.clone(), plan, None, workloads)
            }
        };
        if job.role == TrialRole::Train && self.ram_growth > 0 {
            grow_ram(&mut plan, model_node, self.ram_growth);
        }

        // Gate 6: the projection, the reservation and the ceilings.
        let folded = Folded::of(&read, &trial.declared);
        let champion_arm = folded
            .moves
            .last()
            .and_then(|(_, c)| c.pins.as_ref().and_then(|p| p.arm.clone()));
        let state = budget::BudgetState::from_ledger(&read, &trial.tenant, trial.exp());
        let request =
            ProjectionRequest::new(&trial.tenant, trial.exp(), &trial.queued.arm, job.role)
                .with_fingerprint(Some(&trial.queued.config_fingerprint))
                .with_champion_arm(champion_arm.as_deref())
                .with_remaining_gpu_ms(
                    state
                        .clone()
                        .excluding_trial(trial.id())
                        .remaining_gpu_ms(&trial.declared.budget),
                );
        let history = budget::host_history(history_repo(&read, trial));
        let projection = match budget::project(&workloads, &read, &request, &history) {
            Ok(projection) => projection,
            Err(refusal) => {
                if let Some(hint) = &refusal.hint {
                    eprintln!("{hint}");
                }
                return self.refuse(trial, refusal.reason).map(Some);
            }
        };
        let others = state.excluding_job(&job_id);
        let mut ceilings: BTreeMap<u32, CeilingSource> = BTreeMap::new();
        let mut ceiling_ms = 0u64;
        let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
        for (idx, node_id) in order.iter().enumerate() {
            let Some(input) = workloads.get(idx).filter(|w| w.gpu_count > 0) else {
                continue;
            };
            let p80 = match history(&input.workload) {
                blut_types::queue::Estimate::Known { p80_ms, .. } => Some(p80_ms),
                _ => None,
            };
            let ceiling = budget::node_ceiling(&trial.declared.budget, &others, input, p80);
            ceilings.insert(u32::try_from(idx).unwrap_or(u32::MAX), ceiling.source);
            if let Some(wall) = ceiling.wall_ms {
                ceiling_ms = ceiling_ms.max(wall);
                let node = &mut plan.nodes[*node_id as usize];
                let current = node.timeout.unwrap_or_else(|| node.stage.timeout());
                let hard = Duration::from_millis(wall);
                node.timeout = Some(StageTimeout {
                    soft: current.soft,
                    hard: Some(current.hard.map_or(hard, |h| h.min(hard))),
                });
            }
        }
        let deadline = deadline_left(&read, trial);
        drop(read);

        // Early stopping, for a challenger's training.
        let (control, cell, disabled) = if job.role == TrialRole::Train {
            self.early_stop(trial, &tspec, model_node)?
        } else {
            (None, None, None)
        };

        let unit = if self.opts.detached && std::env::var_os("INVOCATION_ID").is_some() {
            super::unit::driver_unit_name(trial.exp(), trial.id())
        } else {
            String::new()
        };
        let started = TrialStarted::new(
            &trial.tenant,
            trial.exp(),
            champion::now_unix(),
            trial.id(),
            job.role,
            job.attempt,
            &job_id,
        )
        .with_unit(unit)
        .with_host(crate::host_identity::hostname())
        .with_reserved_gpu_ms(projection.gpu_ms)
        .with_ceiling_ms(ceiling_ms)
        .with_early_stop_disabled(disabled);
        if let Some(subject) = &job.subject {
            append_note(
                &self.notes(),
                &JobNote {
                    job_id: job_id.clone(),
                    role: job.role,
                    model_id: subject.model_id().to_string(),
                },
            )?;
        }
        if let Err(refusal) = budget::reserve(&self.ledger, &started, &trial.declared.budget)? {
            return self.refuse(trial, refusal).map(Some);
        }

        // The launch, under the trial ticket contract.
        let facts = RunFacts {
            intent: Some(crate::run_ledger::Intent::Campaign),
            experiment: Some(trial.exp().to_string()),
            arm: Some(trial.queued.arm.clone()),
            trial_id: Some(trial.id().to_string()),
            seed: Some(trial.queued.seed),
            seed_index: Some(trial.queued.seed_index),
            role: Some(job.role),
            purpose: Some(purpose),
            trial_attempt: Some(job.attempt),
            config_fingerprint: Some(trial.queued.config_fingerprint.clone()),
            track: Some(tspec.track.clone()),
            champion: trial.queued.champion.clone(),
            model_node,
            ..RunFacts::default()
        };
        let launch = trial_launch(spec, &job_id, facts, control, deadline)?;
        eprintln!(
            "trial {}: {} job {job_id}, attempt {}",
            trial.id(),
            role_name(job.role),
            job.attempt
        );
        let began = Instant::now();
        let result = crate::cli::launch_trial_plan(
            self.reg,
            &name,
            plan,
            tenant,
            Some(trial.exp().to_string()),
            launch,
        )
        .await;
        let wall_ms = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
        if let Err(error) = &result {
            eprintln!("job {job_id} of trial {}: {error:#}", trial.id());
        }

        // How it ended.
        let fact = fact_of(&result, &job_id, cell.as_ref().and_then(|c| c.get()));
        let classified = classify(
            &fact,
            &ClassifyCtx {
                retry: &spec.retry,
                ram_declared: ram_need_declared(spec, trial),
                ceilings: &ceilings,
                waited: !matches!(&result, Err(e) if lock_refusal(e)),
            },
        );
        let recorded = self.record_end(
            &started,
            &classified,
            wall_ms,
            model_node,
            job.subject.as_ref(),
        )?;
        Ok(match classified.next {
            Next::Stop => {
                self.last = Some(recorded);
                None
            }
            Next::Retry { after, grow_ram } => {
                self.retry_jobs.insert(job_id);
                if grow_ram {
                    self.ram_growth += 1;
                }
                tokio::time::sleep(after).await;
                None
            }
            Next::Again { after } => {
                tokio::time::sleep(after).await;
                None
            }
            Next::Refuse(refusal) => Some(self.refuse(trial, refusal)?),
        })
    }

    /// Append the job's `TrialEnded`: a completed train job after
    /// registering its model, a completed eval job with its scorecard.
    /// Returns the outcome recorded.
    fn record_end(
        &self,
        started: &TrialStarted,
        classified: &Classified,
        wall_ms: u64,
        model_node: Option<u32>,
        subject: Option<&Subject>,
    ) -> Result<TrialOutcome> {
        let job = started.job_id.as_str();
        let job_dir = crate::paths::job_dir(job).ok().filter(|d| d.is_dir());
        let mut ended = TrialEnded::new(started, champion::now_unix(), classified.outcome)
            .with_wall_ms(wall_ms)
            .with_stop(classified.stop.clone());
        if classified.outcome != TrialOutcome::NotAdmitted {
            ended = ended.with_gpu_ms(gpu_ms_of(job));
        }
        if let Some(dir) = &job_dir {
            ended = ended
                .with_findings(super::diagnose::findings(dir))
                .with_measured(super::diagnose::measured(dir, model_node.unwrap_or(0)));
        }
        if classified.outcome == TrialOutcome::Completed {
            match subject {
                None => {
                    if let Err(error) = super::aliases::on_train_end(job) {
                        eprintln!("register the model of train job {job}: {error}");
                    }
                }
                Some(subject) => match self.score(job, &subject.scored) {
                    Ok(id) => ended = ended.with_scorecard_id(Some(id)),
                    Err(error) => {
                        eprintln!("score eval job {job}: {error:#}");
                        ended.outcome = TrialOutcome::Failed;
                    }
                },
            }
        }
        let outcome = ended.outcome;
        self.ledger.append(&ended.into())?;
        Ok(outcome)
    }

    /// Score an eval job a lost driver left finished: its subject is what
    /// the driver noted before launching it.
    fn score_orphan(&self, trial: &Trial, job: &str, note: Option<&JobNote>) -> Result<String> {
        let dir = crate::paths::job_dir(job)?;
        let marker = super::marker::read_trial_marker(&dir)?;
        if let Some(subject) = marker.and_then(|m| m.subject) {
            return self.score(job, &subject);
        }
        let note = note.ok_or_else(|| anyhow!("no record says what eval job {job} scored"))?;
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let spec = trial.spec()?;
        let subject = self
            .subjects(&read, trial, &spec, &folded)?
            .into_iter()
            .find(|s| s.role == note.role && s.model_id() == note.model_id)
            .ok_or_else(|| anyhow!("what eval job {job} scored ({}) is gone", note.model_id))?;
        self.score(job, &subject.scored)
    }

    /// Name the job's subject in its `trial.json`, then record its scorecard.
    /// The id is the one that counts: recorded now, there already, or the
    /// earlier measurement a different one conflicts with (D13).
    fn score(&self, job: &str, scored: &ScoredSubject) -> Result<String> {
        let dir = crate::paths::job_dir(job)?;
        let marker = super::marker::read_trial_marker(&dir)?
            .ok_or_else(|| anyhow!("eval job {job} has no trial.json"))?;
        if marker.subject.is_none() {
            super::marker::write_trial_marker(&dir, &marker.with_subject(Some(scored.clone())))?;
        }
        let card = super::scorecard::from_eval_job(job)?;
        Ok(super::scorecard::record(&self.ledger, &card)?
            .scorecard_id()
            .to_string())
    }

    /// Claim the experiment's model name before the first champion trains,
    /// so its train job can register the checkpoint under it (D3). Nothing
    /// when the experiment has a name, or another experiment owns this one.
    fn claim_model_name(&self, trial: &Trial) -> Result<()> {
        let registry = crate::model_registry::open().map_err(|e| anyhow!("{e}"))?;
        let tenant = trial.tenant.as_str();
        let name = trial.declared.model.as_str();
        let claimed = crate::model_registry::claimed_name(&registry, tenant, trial.exp())
            .map_err(|e| anyhow!("{e}"))?;
        let owner = crate::model_registry::name_owner(&registry, tenant, name)
            .map_err(|e| anyhow!("{e}"))?;
        if claimed.is_some() || owner.is_some() {
            return Ok(());
        }
        let now = champion::now_unix();
        crate::model_registry::claim_name(&registry, tenant, name, trial.exp(), now)
            .map_err(|e| anyhow!("{e}"))?;
        let line = blut_types::experiment::ModelClaimed::new(
            tenant,
            trial.exp(),
            now,
            name,
            super::actor::acting_user(),
        );
        Ok(self.ledger.append(&line.into())?)
    }

    /// Gate 3a: the preflight of a script arm, on the arm as it was
    /// submitted. A failed one refuses this trial, and every other seed of
    /// the arm finds the same record.
    async fn preflight_gate(
        &self,
        trial: &Trial,
        spec: &ExperimentSpec,
    ) -> Result<Option<TrialRefusal>> {
        let script = trial
            .arm
            .resolved
            .target
            .as_ref()
            .is_some_and(|t| t.decl.is_some());
        if !script || !spec.preflight.enabled || trial.queued.preflight_skipped.is_some() {
            return Ok(None);
        }
        let host = crate::host_identity::hostname();
        let on_file = {
            let read = self.read()?;
            super::preflight::latest(
                &read,
                trial.exp(),
                &trial.queued.config_fingerprint,
                &trial.suite_hash,
                &host,
            )
            .cloned()
        };
        let record = match on_file {
            Some(found) if !matches!(found.outcome, PreflightOutcome::Skipped { .. }) => found,
            _ => {
                let req = PreflightRequest {
                    wait: GpuWait::Unlimited,
                    force: false,
                    run_secs: None,
                    frozen: Some(FrozenArm {
                        resolved: trial.arm.resolved.clone(),
                        suite_pins: trial.pins.clone(),
                    }),
                };
                self.preflight
                    .run(self.reg, trial.exp(), &trial.queued.arm, req)
                    .await?
            }
        };
        Ok(preflight_refusal(&record))
    }

    /// The early-stopping policy of a challenger's train job, its decision
    /// cell, and why it is off when it was asked for.
    #[allow(clippy::type_complexity)]
    fn early_stop(
        &self,
        trial: &Trial,
        tspec: &TrialSpec,
        model_node: Option<u32>,
    ) -> Result<(
        Option<Arc<dyn crate::framework::control::ControlPolicy>>,
        Option<super::stop::DecisionCell>,
        Option<String>,
    )> {
        let Some(early) = tspec.early_stop.as_ref() else {
            return Ok((None, None, None));
        };
        if trial.queued.purpose != TrialPurpose::Challenger {
            return Ok((None, None, None));
        }
        let Some(direction) = direction_of(&trial.declared, &early.metric) else {
            return Ok((
                None,
                None,
                Some(format!(
                    "the experiment declares no direction for `{}`",
                    early.metric
                )),
            ));
        };
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let curve = reference_curve(&folded, &early.metric, &early.budget_key)?;
        if let Some(reason) =
            super::stop::disabled_reason(tspec, &trial.arm.resolved.deltas, curve.as_ref())
        {
            return Ok((None, None, Some(reason)));
        }
        let Some(curve) = curve else {
            return Ok((None, None, None));
        };
        let stop = super::stop::ChampionStop::new(early, direction, curve, model_node);
        let cell = stop.decision_cell();
        Ok((Some(Arc::new(stop)), Some(cell), None))
    }

    fn refuse(&self, trial: &Trial, refusal: TrialRefusal) -> Result<Driven> {
        eprintln!("trial {} refused: {refusal:?}", trial.id());
        let line = TrialRefused::new(
            &trial.tenant,
            trial.exp(),
            champion::now_unix(),
            trial.id(),
            refusal.clone(),
        );
        self.ledger.append(&line.into())?;
        Ok(Driven::Refused(refusal))
    }

    // ── bookkeeping ─────────────────────────────────────────────────

    async fn bookkeeping(&mut self, trial: &Trial, spec: &ExperimentSpec) -> Result<()> {
        let q = trial.queued.clone();
        let csrc = champion::Sources::from_env()?;
        let actor = super::actor::acting_user();
        let tenant = Some(trial.tenant.as_str());
        let read = self.read()?;
        let jobs = trial.jobs(&read);
        let newest_card = |role| {
            jobs.of_role(role)
                .iter()
                .rev()
                .find_map(|(_, e)| e.and_then(|e| e.scorecard_id.clone()))
        };
        let own_card = newest_card(TrialRole::Eval);
        let champion_card = newest_card(TrialRole::ChampionEval);
        let trained = jobs.trained().map(|(s, _)| s.job_id.clone());
        let folded = Folded::of(&read, &trial.declared);
        let pins = folded.moves.last().and_then(|(_, c)| c.pins.clone());
        let has_champion = !folded.moves.is_empty();
        drop(read);

        match q.purpose {
            TrialPurpose::ChampionBootstrap => {
                if !has_champion && let (Some(job), Some(card)) = (&trained, &own_card) {
                    let moved = champion::bootstrap(
                        &csrc,
                        tenant,
                        trial.exp(),
                        &format!("job:{job}"),
                        card,
                        &actor,
                        &format!("trained by trial {}", q.trial_id),
                    )
                    .await?;
                    eprintln!("the champion of {} is now {}", trial.exp(), moved.to);
                }
                return Ok(());
            }
            TrialPurpose::ChampionRescore => {
                if let Some(card) = &champion_card
                    && let Err(error) = champion::repin(
                        &csrc,
                        tenant,
                        trial.exp(),
                        card,
                        &actor,
                        &format!("rescored by trial {}", q.trial_id),
                    )
                    .await
                {
                    eprintln!("repin the champion of {}: {error:#}", trial.exp());
                }
                return Ok(());
            }
            _ => {}
        }

        let of_champion = |arm: &str, fp: &str| {
            arm == BOOTSTRAP_ARM
                || pins.as_ref().is_some_and(|p| {
                    p.arm.as_deref() == Some(arm)
                        || (!p.config_fingerprint.is_empty() && p.config_fingerprint == fp)
                })
        };
        if !of_champion(&q.arm, &q.config_fingerprint) {
            return self.verdict_of(trial, spec, &q.arm).await;
        }
        // The arm that is the champion gets no verdict, but other arms may
        // have waited for its seeds.
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        let arms: Vec<String> = folded
            .open_arms()
            .into_iter()
            .filter(|arm| {
                let fp = folded
                    .arm(arm)
                    .map(|a| a.config_fingerprint.as_str())
                    .unwrap_or("");
                !of_champion(arm, fp)
            })
            .map(str::to_string)
            .collect();
        drop(read);
        for arm in arms {
            if let Err(error) = self.verdict_of(trial, spec, &arm).await {
                eprintln!("verdict on arm {arm}: {error:#}");
            }
        }
        Ok(())
    }

    /// Record the verdict on `arm` once its evidence is complete, rescoring
    /// what a config-level verdict lacks, then apply the promotion policy.
    ///
    /// A verdict on this evidence that is on record already gets the policy
    /// too: the driver that recorded it may have died before applying it.
    /// Applying the policy to a verdict again changes nothing
    /// ([`champion::apply_policy`] finds the move it made), so the champion
    /// moves once.
    async fn verdict_of(&mut self, trial: &Trial, spec: &ExperimentSpec, arm: &str) -> Result<()> {
        let vsrc = verdict::Sources::from_env()?;
        let csrc = champion::Sources::from_env()?;
        let tenant = Some(trial.tenant.as_str());
        let exp = trial.exp();
        let mut round = 0;
        loop {
            match verdict::record_if_complete(&vsrc, tenant, exp, arm)? {
                VerdictRecord::Recorded { .. } | VerdictRecord::Existing { .. } => break,
                VerdictRecord::NotReady { reason } => {
                    // Only the arm's last trial rescores what the verdict
                    // lacks; earlier ones leave it to that one.
                    let needs = if arm == trial.queued.arm && self.arm_trials_done(trial, arm)? {
                        verdict::missing(&vsrc, tenant, exp, arm)?
                    } else {
                        Vec::new()
                    };
                    let subjects: Vec<Subject> = needs.iter().filter_map(rescore_subject).collect();
                    if subjects.is_empty() {
                        eprintln!("no verdict on {arm} yet: {reason}");
                        return Ok(());
                    }
                    if round >= RESCORE_ROUNDS {
                        return self.record_indeterminate(&vsrc, trial, arm, "stable eval code");
                    }
                    round += 1;
                    for subject in subjects {
                        self.rescore(trial, spec, subject).await?;
                    }
                }
            }
        }
        for stale_round in 0..=STALE_ROUNDS {
            let Some(line) = verdict::latest_recorded(&vsrc, tenant, exp, arm)? else {
                return Ok(());
            };
            match self.promoter.apply(&csrc, &line).await? {
                PolicyOutcome::Promoted(moved) => {
                    eprintln!("@champion of {exp} is {} by the verdict on {arm}", moved.to);
                    return Ok(());
                }
                PolicyOutcome::StaleVerdict(why) => {
                    if stale_round == STALE_ROUNDS {
                        return self.record_indeterminate(&vsrc, trial, arm, "champion moved");
                    }
                    eprintln!("the verdict on {arm} is stale: {why}");
                    // The new champion's evidence: its scorecard under the
                    // challenger's digest, else one champion eval for it.
                    for need in verdict::missing(&vsrc, tenant, exp, arm)?
                        .iter()
                        .filter(|n| n.side == Side::Champion)
                    {
                        if let Some(subject) = rescore_subject(need) {
                            self.rescore(trial, spec, subject).await?;
                        }
                    }
                    if !matches!(
                        verdict::record_if_complete(&vsrc, tenant, exp, arm)?,
                        VerdictRecord::Recorded { .. }
                    ) {
                        return Ok(());
                    }
                }
                _ => return Ok(()),
            }
        }
        Ok(())
    }

    /// Whether every trial of `arm` other than this one has ended.
    fn arm_trials_done(&self, trial: &Trial, arm: &str) -> Result<bool> {
        let read = self.read()?;
        let folded = Folded::of(&read, &trial.declared);
        Ok(!folded
            .live_trials()
            .iter()
            .any(|q| q.arm == arm && q.trial_id != trial.id()))
    }

    /// Score `subject` (a config rescore, or a new champion) with one eval
    /// job under this trial, through the gates and attempts of any eval job.
    async fn rescore(
        &mut self,
        trial: &Trial,
        spec: &ExperimentSpec,
        subject: Subject,
    ) -> Result<()> {
        let limit = spec.retry.attempts.max(1).saturating_mul(4);
        for _ in 0..limit {
            let read = self.read()?;
            let jobs = trial.jobs(&read);
            let notes = read_notes(&self.notes());
            let starts = subject_jobs(&read, &jobs, &subject, &notes);
            if starts
                .iter()
                .any(|(_, e)| e.is_some_and(|e| e.scorecard_id.is_some()))
            {
                return Ok(());
            }
            let attempts = starts
                .iter()
                .filter(|(_, e)| counts(*e, was_admitted))
                .count();
            let folded = Folded::of(&read, &trial.declared);
            let step = gate_launch(
                &read,
                trial,
                spec,
                &folded,
                subject.role,
                attempts,
                Some(subject.clone()),
            )?;
            drop(read);
            let Step::Launch(job) = step else {
                return Ok(());
            };
            if self.launch(trial, spec, *job).await?.is_some() {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Record an indeterminate verdict on `arm` that needs `what`.
    fn record_indeterminate(
        &self,
        vsrc: &verdict::Sources,
        trial: &Trial,
        arm: &str,
        what: &str,
    ) -> Result<()> {
        let mut v: ExpVerdict = verdict::evaluate(vsrc, Some(&trial.tenant), trial.exp(), arm)?;
        v.decision = Decision::Indeterminate {
            needs: Needs::new().with_note(Some(what.to_string())),
        };
        let id = super::ids::verdict_id(&v);
        eprintln!("the verdict on {arm} is indeterminate: needs {what}");
        let line = VerdictRecorded::new(
            champion::now_unix(),
            id,
            v,
            VerdictAction::None,
            super::actor::acting_user(),
        );
        Ok(self.ledger.append(&line.into())?)
    }

    // ── the chain ───────────────────────────────────────────────────

    /// Start the next approved trials while fewer than `max_parallel` run.
    fn chain(&self) -> Result<()> {
        let read = self.read()?;
        let trial = Trial::of(&read, self.opts)?;
        let spec = trial.spec()?;
        let folded = Folded::of(&read, &trial.declared);
        let max = spec.max_parallel.unwrap_or(1).max(1) as usize;
        let (mut live, pending) = chain_candidates(&read, &folded, &self.opts.trial_id);
        let class = spec.class.unwrap_or(QueueClass::Batch);
        for queued in pending {
            if live >= max {
                break;
            }
            match super::unit::spawn_driver(
                &queued.experiment,
                &queued.trial_id,
                spec.retry.attempts.max(1),
                class,
            ) {
                Ok(started) => {
                    eprintln!("started the driver of {}: {started:?}", queued.trial_id);
                    live += 1;
                }
                Err(error) => eprintln!("start the driver of {}: {error:#}", queued.trial_id),
            }
        }
        Ok(())
    }
}

// ── gates and helpers ───────────────────────────────────────────────

/// Gates 1 and 2, and a trial refused before: the trial may not start at
/// all now. `None` when it may.
fn waits(read: &ExpLedgerRead, trial: &Trial) -> Option<Driven> {
    let jobs = trial.jobs(read);
    if jobs.refused {
        return Some(Driven::Waiting(format!("trial {} was refused", trial.id())));
    }
    match state_of(read, trial) {
        Some(StateChange::Cancelled) => {
            return Some(Driven::Waiting(format!(
                "experiment {} is cancelled",
                trial.exp()
            )));
        }
        Some(StateChange::Paused) => {
            return Some(Driven::Waiting(format!(
                "experiment {} is paused",
                trial.exp()
            )));
        }
        _ => {}
    }
    // An approval covers the first launch; automatic retries are not gated
    // again.
    let needs_approval = trial.queued.approval == ApprovalState::Pending
        || trial.declared.approval == ApprovalRule::EachLaunch;
    if needs_approval && !jobs.approved && jobs.starts.is_empty() {
        return Some(Driven::Waiting(format!(
            "trial {} waits for `blut exp approve`",
            trial.id()
        )));
    }
    None
}

/// Gates 3, 3b, 4 and 5 for a job of `role` (scoring `subject`), whose role
/// and subject made `attempts` attempts so far. Gate 3a, the preflight, runs
/// a job and is in `launch`; gate 6, the budget, appends the `TrialStarted`.
#[allow(clippy::too_many_arguments)]
fn gate_launch(
    read: &ExpLedgerRead,
    trial: &Trial,
    spec: &ExperimentSpec,
    folded: &Folded<'_>,
    role: TrialRole,
    attempts: usize,
    subject: Option<Subject>,
) -> Result<Step> {
    // 3. Attempts.
    if attempts >= spec.retry.attempts.max(1) as usize {
        return Ok(Step::Refuse(TrialRefusal::AttemptsExhausted));
    }
    // 3b. champion-0's other seeds wait for its bootstrap trial.
    if role == TrialRole::Train
        && trial.queued.arm == BOOTSTRAP_ARM
        && trial.queued.purpose == TrialPurpose::Control
    {
        let bootstrap =
            folded.queued.iter().rev().find(|(_, q)| {
                q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::ChampionBootstrap
            });
        if let Some((_, q)) = bootstrap
            && folded
                .live_trials()
                .iter()
                .any(|live| live.trial_id == q.trial_id)
        {
            return Ok(Step::Wait(format!(
                "trial {} waits for the first champion ({})",
                trial.id(),
                q.trial_id
            )));
        }
        if folded.moves.is_empty() {
            return Ok(Step::Refuse(TrialRefusal::ChampionMissing));
        }
    }
    // 4. The wall deadline.
    if deadline_left(read, trial).is_some_and(|left| left.is_zero()) {
        return Ok(Step::Refuse(TrialRefusal::Deadline));
    }
    // 5. A champion moved outside `blut exp`.
    if folded
        .moves
        .last()
        .is_some_and(|(_, c)| c.cause == ChangeCause::External)
    {
        return Ok(Step::Refuse(TrialRefusal::ChampionExternal));
    }
    Ok(Step::Launch(Box::new(NextJob {
        role,
        attempt: u32::try_from(attempts)
            .unwrap_or(u32::MAX)
            .saturating_add(1),
        subject,
    })))
}

/// The refusal a preflight record gives: only a failed one refuses.
pub(crate) fn preflight_refusal(record: &PreflightRecord) -> Option<TrialRefusal> {
    matches!(record.outcome, PreflightOutcome::Failed).then(|| TrialRefusal::Preflight {
        codes: record
            .findings
            .iter()
            .filter(|f| f.level == FindingLevel::Error)
            .map(|f| f.code.clone())
            .collect(),
    })
}

/// The launch options of one trial job: the spec's class (else batch, never
/// the terminal's), project and priority, an unlimited wait bounded by the
/// deadline, a preset job id, the run facts and the early-stopping policy.
/// `launch_trial_plan` enforces the rest of the ticket contract.
fn trial_launch(
    spec: &ExperimentSpec,
    job_id: &str,
    facts: RunFacts,
    control: Option<Arc<dyn crate::framework::control::ControlPolicy>>,
    deadline: Option<Duration>,
) -> Result<crate::cli::launch_options::LaunchOptions> {
    use crate::cli::launch_options::{LaunchFlags, LaunchOptions, SchedLaunchFlags};
    let flags = LaunchFlags {
        wait: Some("unlimited".to_string()),
        sched: Box::new(SchedLaunchFlags {
            priority: spec.priority,
            project: spec.project.clone(),
            ..SchedLaunchFlags::default()
        }),
        ..LaunchFlags::default()
    };
    let mut launch = LaunchOptions::from_flags(&flags)?
        .with_preset_job_id(job_id)
        .with_run_facts(facts)
        .with_class(spec.class.unwrap_or(QueueClass::Batch));
    if let Some(control) = control {
        launch = launch.with_control(control);
    }
    if let Some(left) = deadline {
        launch = launch.with_deadline(left);
    }
    Ok(launch)
}

/// The newest pause, resume or cancel of the experiment or the trial's arm;
/// a cancel from before the trial was queued does not count.
fn state_of(read: &ExpLedgerRead, trial: &Trial) -> Option<StateChange> {
    let mut state = None;
    for (pos, record) in read.records.iter().enumerate() {
        let ExpRecord::ExperimentState(s) = record else {
            continue;
        };
        if s.tenant != trial.tenant
            || s.experiment != trial.exp()
            || s.arm.as_deref().is_some_and(|a| a != trial.queued.arm)
        {
            continue;
        }
        if s.state == StateChange::Cancelled && pos < trial.queued_pos {
            state = None;
            continue;
        }
        state = Some(s.state);
    }
    state.filter(|s| *s != StateChange::Resumed)
}

/// What the wall budget leaves, counted from the experiment's first started
/// job. `None` without a wall budget.
fn deadline_left(read: &ExpLedgerRead, trial: &Trial) -> Option<Duration> {
    let wall = trial.declared.budget.wall_secs?;
    let first = read.records.iter().find_map(|record| match record {
        ExpRecord::TrialStarted(s) if s.tenant == trial.tenant && s.experiment == trial.exp() => {
            Some(s.at_unix)
        }
        _ => None,
    });
    let Some(first) = first else {
        return Some(Duration::from_secs(wall));
    };
    let end = first.saturating_add(i64::try_from(wall).unwrap_or(i64::MAX));
    let left = end.saturating_sub(champion::now_unix());
    Some(Duration::from_secs(u64::try_from(left).unwrap_or(0)))
}

/// `alias` of the experiment's model, as an eval subject labelled `label`.
fn registry_subject(trial: &Trial, alias: &str, label: &str) -> Result<Option<EvalSubject>> {
    let path = crate::registry_db::registry_db_path().map_err(|e| anyhow!("{e}"))?;
    let Some(conn) = crate::model_registry::open_read_only(&path).map_err(|e| anyhow!("{e}"))?
    else {
        return Ok(None);
    };
    let tenant = super::spec::tenant_key(&trial.tenant);
    let name = crate::model_registry::claimed_name(&conn, &tenant, trial.exp())
        .map_err(|e| anyhow!("{e}"))?
        .unwrap_or_else(|| trial.declared.model.clone());
    super::trial::registry_subject(&conn, &trial.tenant, &name, alias, label)
}

/// The jobs of `subject`'s role that scored its checkpoint.
fn subject_jobs<'a>(
    read: &ExpLedgerRead,
    jobs: &Jobs<'a>,
    subject: &Subject,
    notes: &BTreeMap<String, JobNote>,
) -> Vec<(&'a TrialStarted, Option<&'a TrialEnded>)> {
    jobs.of_role(subject.role)
        .into_iter()
        .filter(|(s, e)| job_model(read, s, *e, notes).as_deref() == Some(subject.model_id()))
        .collect()
}

/// The model an eval job scored: its scorecard's subject, else what the
/// driver noted before launching it.
fn job_model(
    read: &ExpLedgerRead,
    started: &TrialStarted,
    end: Option<&TrialEnded>,
    notes: &BTreeMap<String, JobNote>,
) -> Option<String> {
    let by_card = end.and_then(|e| e.scorecard_id.as_deref()).and_then(|id| {
        read.records.iter().find_map(|record| match record {
            ExpRecord::ScorecardRecorded(s) if s.scorecard_id == id => {
                Some(s.scorecard.subject.model_id().to_string())
            }
            _ => None,
        })
    });
    by_card.or_else(|| notes.get(&started.job_id).map(|n| n.model_id.clone()))
}

/// The eval job a verdict's missing checkpoint needs. `None` when nobody
/// knows where the checkpoint is.
fn rescore_subject(need: &RescoreNeed) -> Option<Subject> {
    let location = need.location.clone()?;
    let label = match &need.subject {
        ScoredSubject::Trial { arm, seed, .. } => format!("{arm}.s{seed}"),
        _ => CHAMPION_ALIAS.to_string(),
    };
    Some(Subject {
        role: match need.side {
            Side::Challenger => TrialRole::Eval,
            _ => TrialRole::ChampionEval,
        },
        purpose: TrialPurpose::ConfigRescore,
        scored: need.subject.clone(),
        location: EvalSubject::new(label, &need.model_id, location).with_host(need.host.clone()),
    })
}

/// The GPU time job `job` used; 0 when it cannot be read.
fn gpu_ms_of(job: &str) -> u64 {
    crate::paths::job_dir(job)
        .ok()
        .and_then(|dir| budget::gpu_ms_of_job(&dir).ok())
        .unwrap_or(0)
}

/// Whether the error is a held scheduler lock, which fails at once.
fn lock_refusal(err: &anyhow::Error) -> bool {
    err.chain().any(|c| {
        matches!(
            c.downcast_ref::<PlanError>(),
            Some(PlanError::NotAdmitted { stage, .. }) if stage == "scheduler.lock"
        )
    })
}

/// Whether a RAM need was declared for the trial's training.
fn ram_need_declared(spec: &ExperimentSpec, trial: &Trial) -> bool {
    trial
        .arm
        .resolved
        .target
        .as_ref()
        .and_then(|t| t.needs.as_ref())
        .or(spec.needs.as_ref())
        .is_some_and(|n| n.ram_bytes > 0)
}

/// Grow the model node's RAM need by half, `times` times.
fn grow_ram(plan: &mut CompiledPlan, model_node: Option<u32>, times: u32) {
    let Some(model) = model_node else { return };
    let Ok(order) = plan.topo_order() else { return };
    let Some(id) = order.get(model as usize).copied() else {
        return;
    };
    if let Some(needs) = plan.nodes[id as usize].control.needs.as_mut()
        && needs.ram_bytes > 0
    {
        let (num, den) = RAM_GROWTH;
        for _ in 0..times {
            needs.ram_bytes = needs.ram_bytes.saturating_mul(num).div_ceil(den);
        }
    }
}

/// Each node of `plan` as the budget sees it, in topological order.
fn workloads_of(plan: &CompiledPlan) -> Result<Vec<NodeEstimateInput>> {
    let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
    Ok(order
        .iter()
        .map(|&id| {
            let node = &plan.nodes[id as usize];
            let gpus = match &node.control.needs {
                Some(needs) => needs.gpu.count,
                None if node.stage.resources().contains(&Resource::Gpu) => {
                    node.stage.gpu_request(&node.args).count
                }
                None => 0,
            };
            let timeout = node
                .timeout
                .unwrap_or_else(|| node.stage.timeout())
                .hard
                .map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX));
            let workload = node
                .stage
                .node_label_erased(&node.args)
                .unwrap_or_else(|| node.stage.name().to_string());
            NodeEstimateInput::new(workload, gpus).with_timeout_ms(timeout)
        })
        .collect())
}

/// The repository duration estimates are keyed on: that of the
/// experiment's newest job on record.
fn history_repo(read: &ExpLedgerRead, trial: &Trial) -> Option<String> {
    read.records.iter().rev().find_map(|record| match record {
        ExpRecord::TrialStarted(s) if s.tenant == trial.tenant && s.experiment == trial.exp() => {
            let dir = crate::paths::job_dir(&s.job_id).ok()?;
            crate::jobs::read_provenance_at(&dir).ok().flatten()?.repo
        }
        _ => None,
    })
}

/// Which way `metric` is better, as the experiment declares it.
fn direction_of(declared: &ExperimentDeclared, metric: &str) -> Option<Direction> {
    declared
        .metrics
        .metrics
        .iter()
        .find(|m| m.metric == metric)
        .map(|m| m.direction)
}

/// The training curve of `metric` of the champion's config: the train jobs
/// that left a model in the champion's arm, the control arms and the
/// replicate arm. `None` without a champion.
fn reference_curve(
    folded: &Folded<'_>,
    metric: &str,
    budget_key: &str,
) -> Result<Option<super::stop::ReferenceCurve>> {
    let Some((_, champion)) = folded.moves.last() else {
        return Ok(None);
    };
    let pins = champion.pins.as_ref();
    let fingerprint = pins.map(|p| p.config_fingerprint.as_str()).unwrap_or("");
    let arm = pins.and_then(|p| p.arm.as_deref());
    let replicate = (!fingerprint.is_empty())
        .then(|| format!("champion-r-{}", &fingerprint[..fingerprint.len().min(12)]));
    let of_config = |trial_id: &str| -> bool {
        let Some((_, q)) = folded
            .queued
            .iter()
            .rev()
            .find(|(_, q)| q.trial_id == trial_id)
        else {
            return false;
        };
        Some(q.arm.as_str()) == arm
            || replicate.as_deref() == Some(q.arm.as_str())
            || folded.arm(&q.arm).is_some_and(|a| a.control)
            || (!fingerprint.is_empty() && q.config_fingerprint == fingerprint)
    };
    let trained: BTreeSet<&str> = folded
        .ends
        .iter()
        .filter(|e| e.role == TrialRole::Train && left_a_model(e.outcome))
        .map(|e| e.job_id.as_str())
        .collect();
    let mut jobs: Vec<(String, u32)> = Vec::new();
    for (_, started) in &folded.starts {
        if started.role != TrialRole::Train
            || !trained.contains(started.job_id.as_str())
            || !of_config(&started.trial_id)
        {
            continue;
        }
        let Ok(dir) = crate::paths::job_dir(&started.job_id) else {
            continue;
        };
        if let Ok(Some(marker)) = super::marker::read_trial_marker(&dir)
            && let Some(node) = marker.model_node
        {
            jobs.push((started.job_id.clone(), node));
        }
    }
    let path = crate::paths::data_dir()?.join("lineage.db");
    let Some(db) = crate::lineage_db::LineageDb::open_read_only_at(&path)? else {
        return Ok(Some(super::stop::ReferenceCurve::default()));
    };
    Ok(Some(super::stop::ReferenceCurve::from_jobs(
        &db, &jobs, metric, budget_key,
    )?))
}

/// The trials a chain could start, in round-robin order across arms (each
/// arm's lowest seed index first, arms in the order they were first queued),
/// and how many drivers run now. `me` is not counted: its driver is ending.
fn chain_candidates<'a>(
    read: &'a ExpLedgerRead,
    folded: &Folded<'a>,
    me: &str,
) -> (usize, Vec<&'a TrialQueued>) {
    let queued_at = |trial: &str| {
        folded
            .queued
            .iter()
            .rev()
            .find(|(_, q)| q.trial_id == trial)
            .map_or(0, |(pos, _)| *pos)
    };
    let live_trials = folded.live_trials();
    let started: BTreeSet<&str> = live_trials
        .iter()
        .filter(|q| {
            let at = queued_at(&q.trial_id);
            folded
                .starts
                .iter()
                .any(|(pos, s)| *pos > at && s.trial_id == q.trial_id)
        })
        .map(|q| q.trial_id.as_str())
        .collect();
    let live = started.iter().filter(|t| **t != me).count();
    let each_launch = folded.declared.approval == ApprovalRule::EachLaunch;
    let approved = |q: &TrialQueued| {
        let pending = each_launch || q.approval == ApprovalState::Pending;
        let at = queued_at(&q.trial_id);
        !pending
            || read.records.iter().skip(at + 1).any(|r| {
                matches!(r, ExpRecord::TrialApproved(a)
                    if a.trial_id == q.trial_id && a.experiment == q.experiment)
            })
    };
    let bootstrap_live = live_trials
        .iter()
        .any(|q| q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::ChampionBootstrap);
    let mut first_seen: BTreeMap<&str, usize> = BTreeMap::new();
    for (pos, q) in &folded.queued {
        first_seen.entry(q.arm.as_str()).or_insert(*pos);
    }
    let mut pending: Vec<&TrialQueued> = live_trials
        .into_iter()
        .filter(|q| q.trial_id != me && !started.contains(q.trial_id.as_str()))
        .filter(|q| approved(q))
        .filter(|q| q.arm == BOOTSTRAP_ARM || folded.is_open(&q.arm))
        .filter(|q| {
            !(bootstrap_live && q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::Control)
        })
        .collect();
    pending.sort_by_key(|q| {
        (
            q.seed_index,
            first_seen
                .get(q.arm.as_str())
                .copied()
                .unwrap_or(usize::MAX),
        )
    });
    (live, pending)
}

fn role_name(role: TrialRole) -> &'static str {
    match role {
        TrialRole::Train => "train",
        TrialRole::Eval => "eval",
        TrialRole::ChampionEval => "champion-eval",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn retry_all() -> RetrySpec {
        let mut retry = RetrySpec::default();
        retry.on = vec![
            RetryCause::DriverLost,
            RetryCause::Oom,
            RetryCause::Preempted,
            RetryCause::HostLost,
            RetryCause::CheckpointBusy,
        ];
        retry.exit_codes = vec![17];
        retry.backoff_secs = 5;
        retry
    }

    fn ctx<'a>(
        retry: &'a RetrySpec,
        ram: bool,
        ceilings: &'a BTreeMap<u32, CeilingSource>,
    ) -> ClassifyCtx<'a> {
        ClassifyCtx {
            retry,
            ram_declared: ram,
            ceilings,
            waited: true,
        }
    }

    fn retry_after(grow_ram: bool) -> Next {
        Next::Retry {
            after: Duration::from_secs(5),
            grow_ram,
        }
    }

    /// The classifier table of docs/EXPERIMENTS.md §9, row by row.
    #[test]
    fn the_classifier_table() {
        let retry = retry_all();
        let mut ceilings = BTreeMap::new();
        ceilings.insert(0, CeilingSource::Budget);
        ceilings.insert(1, CeilingSource::Declared);
        let c = ctx(&retry, true, &ceilings);
        let stop = StopDecision::new("loss", 40, 2.0, 1.0, "below the champion's curve");
        let rows: Vec<(JobFact, TrialOutcome, Next)> = vec![
            (JobFact::Ok, TrialOutcome::Completed, Next::Stop),
            (
                JobFact::NotAdmitted,
                TrialOutcome::NotAdmitted,
                Next::Again {
                    after: Duration::ZERO,
                },
            ),
            (
                JobFact::HostConfig("no such class".into()),
                TrialOutcome::Refused,
                Next::Refuse(TrialRefusal::HostConfig {
                    reason: "no such class".into(),
                }),
            ),
            (JobFact::Cancelled, TrialOutcome::Cancelled, Next::Stop),
            (
                JobFact::EarlyStopped(stop.clone()),
                TrialOutcome::EarlyStopped,
                Next::Stop,
            ),
            (JobFact::Diverged, TrialOutcome::Diverged, Next::Stop),
            (
                JobFact::OwnOom { peak_bytes: None },
                TrialOutcome::Oom,
                retry_after(true),
            ),
            (
                JobFact::HostKill,
                TrialOutcome::Preempted,
                retry_after(false),
            ),
            (
                JobFact::CheckpointBusy,
                TrialOutcome::Failed,
                retry_after(false),
            ),
            (JobFact::Transport, TrialOutcome::Lost, retry_after(false)),
            (
                JobFact::Timeout { node: 0 },
                TrialOutcome::BudgetExhausted,
                Next::Stop,
            ),
            (
                JobFact::Timeout { node: 1 },
                TrialOutcome::TimedOut,
                Next::Stop,
            ),
            (JobFact::Deadline, TrialOutcome::TimedOut, Next::Stop),
            (JobFact::Exit(17), TrialOutcome::Failed, retry_after(false)),
            (JobFact::Exit(1), TrialOutcome::Failed, Next::Stop),
            (JobFact::Other, TrialOutcome::Failed, Next::Stop),
        ];
        for (fact, outcome, next) in rows {
            let got = classify(&fact, &c);
            assert_eq!(got.outcome, outcome, "{fact:?}");
            assert_eq!(got.next, next, "{fact:?}");
        }
        assert_eq!(
            classify(&JobFact::EarlyStopped(stop.clone()), &c).stop,
            Some(stop)
        );
    }

    /// An own OOM with no declared RAM need fails: a retry would die the
    /// same way. Unlisted causes are not retried. A held scheduler lock
    /// waits 30 s before asking again.
    #[test]
    fn retries_follow_the_spec() {
        let mut none = retry_all();
        none.on.clear();
        let ceilings = BTreeMap::new();
        let no_ram = classify(
            &JobFact::OwnOom { peak_bytes: None },
            &ctx(&retry_all(), false, &ceilings),
        );
        assert_eq!(no_ram.outcome, TrialOutcome::Failed);
        assert_eq!(no_ram.next, Next::Stop);
        for fact in [
            JobFact::OwnOom { peak_bytes: None },
            JobFact::HostKill,
            JobFact::CheckpointBusy,
            JobFact::Transport,
        ] {
            assert_eq!(
                classify(&fact, &ctx(&none, true, &ceilings)).next,
                Next::Stop
            );
        }
        let mut lock = ctx(&none, true, &ceilings);
        lock.waited = false;
        assert_eq!(
            classify(&JobFact::NotAdmitted, &lock).next,
            Next::Again {
                after: NOT_ADMITTED_RETRY
            }
        );
    }

    /// Which error says what: the chain is searched, never the text.
    #[test]
    fn launch_errors_become_facts() {
        let stage = |source: StageError| {
            anyhow::Error::new(PlanError::StageFailed {
                idx: 2,
                stage: "train".into(),
                source,
            })
            .context("launch trial")
        };
        let no_usage = |_: u32, _: &str| None;
        let fact = |err: anyhow::Error| error_fact(&err, None, no_usage);
        assert_eq!(
            fact(anyhow::Error::new(crate::broker::HostConfigRefusal::new("x")).context("a")),
            JobFact::HostConfig("x".into())
        );
        assert_eq!(
            fact(
                anyhow::Error::new(PlanError::NotAdmitted {
                    node_idx: 0,
                    stage: "scheduler.lock".into(),
                    waited: Duration::ZERO,
                    holds: Vec::new(),
                })
                .context("launch")
            ),
            JobFact::NotAdmitted
        );
        assert_eq!(
            fact(anyhow::Error::new(PlanError::Cancelled)),
            JobFact::Cancelled
        );
        assert_eq!(
            fact(stage(StageError::Diverged {
                detail: "nan".into()
            })),
            JobFact::Diverged
        );
        assert_eq!(
            fact(stage(StageError::OutOfMemory {
                detail: "oom".into()
            })),
            JobFact::OwnOom { peak_bytes: None }
        );
        assert_eq!(
            fact(stage(StageError::CheckpointBusy {
                detail: "held".into()
            })),
            JobFact::CheckpointBusy
        );
        assert_eq!(
            fact(stage(StageError::Timeout {
                limit: Duration::from_secs(1),
                elapsed: Duration::from_secs(2),
            })),
            JobFact::Timeout { node: 2 }
        );
        assert_eq!(
            fact(anyhow::Error::new(PlanError::DeadlineExceeded {
                elapsed: Duration::from_secs(9)
            })),
            JobFact::Deadline
        );
        assert_eq!(fact(anyhow!("something else")), JobFact::Other);

        // A failed command is read from its usage.json.
        let usage = |exit: i32, oom: u64| {
            move |_: u32, _: &str| {
                Some(Usage {
                    peak_ram_bytes: Some(7),
                    oom_kills: Some(oom),
                    exit_code: Some(exit),
                })
            }
        };
        let failed = || stage(StageError::Cancelled);
        assert_eq!(
            error_fact(&failed(), None, usage(1, 0)),
            JobFact::Cancelled,
            "a cancelled stage is cancelled, whatever its usage"
        );
        let other = || {
            anyhow::Error::new(PlanError::StageFailed {
                idx: 0,
                stage: "node".into(),
                source: StageError::Execution(Box::new(
                    crate::framework::execution::ExecutionFailure::new(
                        crate::framework::execution::ExecutionFailureKind::Stage,
                        "exit",
                        "the command exited non-zero",
                    ),
                )),
            })
        };
        assert_eq!(
            error_fact(&other(), None, usage(75, 0)),
            JobFact::NotAdmitted
        );
        assert_eq!(error_fact(&other(), None, usage(137, 0)), JobFact::HostKill);
        assert_eq!(
            error_fact(&other(), None, usage(137, 1)),
            JobFact::OwnOom {
                peak_bytes: Some(7)
            }
        );
        assert_eq!(error_fact(&other(), None, usage(17, 0)), JobFact::Exit(17));
        assert_eq!(error_fact(&other(), None, no_usage), JobFact::Other);
        assert_eq!(
            fact(stage(StageError::Execution(Box::new(
                crate::framework::execution::ExecutionFailure::new(
                    crate::framework::execution::ExecutionFailureKind::Transport,
                    "io",
                    "the connection dropped",
                )
            )))),
            JobFact::Transport
        );

        // The early-stopping decision wins over the kill it caused, but not
        // over a cancel or a host refusal.
        let decision = StopDecision::new("loss", 1, 1.0, 0.5, "r");
        assert_eq!(
            error_fact(&other(), Some(decision.clone()), usage(137, 0)),
            JobFact::EarlyStopped(decision.clone())
        );
        assert_eq!(
            error_fact(
                &anyhow::Error::new(PlanError::Cancelled),
                Some(decision.clone()),
                no_usage
            ),
            JobFact::Cancelled
        );
        assert_eq!(
            fact_of(&Ok("job".into()), "job", Some(decision.clone())),
            JobFact::EarlyStopped(decision)
        );
    }

    /// Not admitted, refused and lost before admission are not attempts.
    #[test]
    fn what_counts_as_an_attempt() {
        let started = TrialStarted::new("default", "e", 1, "e.a.s0", TrialRole::Train, 1, "j");
        let end = |outcome| TrialEnded::new(&started, 2, outcome);
        let admitted = |_: &str| true;
        let never = |_: &str| false;
        assert!(counts(None, never), "a running job counts");
        assert!(counts(Some(&end(TrialOutcome::Failed)), never));
        assert!(!counts(Some(&end(TrialOutcome::NotAdmitted)), admitted));
        assert!(!counts(Some(&end(TrialOutcome::Refused)), admitted));
        assert!(!counts(Some(&end(TrialOutcome::Lost)), never));
        assert!(counts(Some(&end(TrialOutcome::Lost)), admitted));

        let retry = retry_all();
        assert!(retried_later(TrialOutcome::Lost, &retry, false));
        assert!(retried_later(TrialOutcome::Oom, &retry, true));
        assert!(!retried_later(TrialOutcome::Oom, &retry, false));
        let mut none = retry.clone();
        none.on.clear();
        assert!(retried_later(TrialOutcome::NotAdmitted, &none, false));
        assert!(!retried_later(TrialOutcome::Failed, &retry, true));
        assert!(!retried_later(TrialOutcome::Completed, &retry, true));
    }

    /// Only a failed preflight refuses, with its error codes.
    #[test]
    fn a_failed_preflight_refuses_with_its_codes() {
        let record = |outcome: PreflightOutcome| {
            let mut r = PreflightRecord::new("a", "fp", "s", "h", outcome);
            r.findings = vec![
                blut_types::experiment::Finding::new("script.no_loader", FindingLevel::Error, "t"),
                blut_types::experiment::Finding::new("smoke.slow", FindingLevel::Warn, "t"),
            ];
            r
        };
        assert_eq!(
            preflight_refusal(&record(PreflightOutcome::Failed)),
            Some(TrialRefusal::Preflight {
                codes: vec!["script.no_loader".into()]
            })
        );
        for outcome in [
            PreflightOutcome::Passed,
            PreflightOutcome::Partial {
                unchecked: vec!["score".into()],
            },
            PreflightOutcome::Skipped {
                reason: "queued".into(),
            },
        ] {
            assert_eq!(preflight_refusal(&record(outcome)), None);
        }
    }

    /// Fifty percent more RAM per own-limit OOM.
    #[test]
    fn ram_grows_by_half() {
        let mut n = 1000u64;
        for _ in 0..2 {
            let (num, den) = RAM_GROWTH;
            n = n.saturating_mul(num).div_ceil(den);
        }
        assert_eq!(n, 2250);
    }
}
