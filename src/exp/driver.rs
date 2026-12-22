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

// The submodules name these as `super::<module>`.
use super::{
    actor, aliases, diagnose, ids, marker, preflight, reconcile, scorecard, spec, stop, trial, unit,
};
mod bookkeeping;
mod classify;
mod gates;
mod run;
use classify::fact_of;
pub(crate) use classify::{Classified, ClassifyCtx, Next, classify};
pub(crate) use gates::preflight_refusal;
use gates::{
    chain_candidates, deadline_left, direction_of, gate_launch, gpu_ms_of, grow_ram, history_repo,
    lock_refusal, ram_need_declared, reference_curve, registry_subject, rescore_subject, role_name,
    subject_jobs, trial_launch, waits, workloads_of,
};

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
}

#[cfg(test)]
mod tests {
    use super::classify::{JobFact, Usage, error_fact};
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
