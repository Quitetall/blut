// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch gates and the helpers the driver reads the ledger and plans with.

use super::*;

// ── gates and helpers ───────────────────────────────────────────────

/// Gates 1 and 2, and a trial refused before: the trial may not start at
/// all now. `None` when it may.
pub(super) fn waits(read: &ExpLedgerRead, trial: &Trial) -> Option<Driven> {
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
pub(super) fn gate_launch(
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
pub(super) fn trial_launch(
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
pub(super) fn deadline_left(read: &ExpLedgerRead, trial: &Trial) -> Option<Duration> {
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
pub(super) fn registry_subject(
    trial: &Trial,
    alias: &str,
    label: &str,
) -> Result<Option<EvalSubject>> {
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
pub(super) fn subject_jobs<'a>(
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
pub(super) fn rescore_subject(need: &RescoreNeed) -> Option<Subject> {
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
pub(super) fn gpu_ms_of(job: &str) -> u64 {
    crate::paths::job_dir(job)
        .ok()
        .and_then(|dir| budget::gpu_ms_of_job(&dir).ok())
        .unwrap_or(0)
}

/// Whether the error is a held scheduler lock, which fails at once.
pub(super) fn lock_refusal(err: &anyhow::Error) -> bool {
    err.chain().any(|c| {
        matches!(
            c.downcast_ref::<PlanError>(),
            Some(PlanError::NotAdmitted { stage, .. }) if stage == "scheduler.lock"
        )
    })
}

/// Whether a RAM need was declared for the trial's training.
pub(super) fn ram_need_declared(spec: &ExperimentSpec, trial: &Trial) -> bool {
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
pub(super) fn grow_ram(plan: &mut CompiledPlan, model_node: Option<u32>, times: u32) {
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
pub(super) fn workloads_of(plan: &CompiledPlan) -> Result<Vec<NodeEstimateInput>> {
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
pub(super) fn history_repo(read: &ExpLedgerRead, trial: &Trial) -> Option<String> {
    read.records.iter().rev().find_map(|record| match record {
        ExpRecord::TrialStarted(s) if s.tenant == trial.tenant && s.experiment == trial.exp() => {
            let dir = crate::paths::job_dir(&s.job_id).ok()?;
            crate::jobs::read_provenance_at(&dir).ok().flatten()?.repo
        }
        _ => None,
    })
}

/// Which way `metric` is better, as the experiment declares it.
pub(super) fn direction_of(declared: &ExperimentDeclared, metric: &str) -> Option<Direction> {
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
pub(super) fn reference_curve(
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
pub(super) fn chain_candidates<'a>(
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

pub(super) fn role_name(role: TrialRole) -> &'static str {
    match role {
        TrialRole::Train => "train",
        TrialRole::Eval => "eval",
        TrialRole::ChampionEval => "champion-eval",
        _ => "other",
    }
}
