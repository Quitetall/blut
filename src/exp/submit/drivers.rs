// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Starting the drivers of ready trials, detached or in the foreground.

use super::*;

// ── starting drivers ────────────────────────────────────────────────

/// Start the trials of `exp` that may start: detached, up to
/// `max_parallel` drivers round-robin; in the foreground, one at a time
/// until none is left. `only` limits it to those trial ids.
pub(super) async fn start(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    how: Start,
    only: Option<&BTreeSet<String>>,
) -> Result<Vec<String>> {
    match how {
        Start::Queued => Ok(Vec::new()),
        Start::Detached => spawn_ready(exp, tenant, only, false),
        Start::Foreground => run_foreground(reg, exp, tenant, only, false).await,
    }
}

/// The trials that may start now, round-robin across arms (each arm's
/// lowest seed index first, arms in the order they were first queued), and
/// how many have a job running. `include_started` adds live trials with a
/// job on record whose driver may be gone (`exp resume`), first.
fn ready_trials<'a>(
    read: &'a ExpLedgerRead,
    folded: &Folded<'a>,
    include_started: bool,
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
    let ended: BTreeSet<&str> = folded.ends.iter().map(|e| e.job_id.as_str()).collect();
    // A trial with a job that started after its queue line and has not
    // ended: its driver is at work (an adopted job has ended).
    let running: BTreeSet<&str> = live_trials
        .iter()
        .filter(|q| {
            let at = queued_at(&q.trial_id);
            folded.starts.iter().any(|(pos, s)| {
                *pos > at && s.trial_id == q.trial_id && !ended.contains(s.job_id.as_str())
            })
        })
        .map(|q| q.trial_id.as_str())
        .collect();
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
    let mut ready: Vec<&TrialQueued> = live_trials
        .into_iter()
        .filter(|q| include_started || !running.contains(q.trial_id.as_str()))
        .filter(|q| approved(q))
        .filter(|q| is_reserved_arm_name(&q.arm) || folded.is_open(&q.arm))
        .filter(|q| {
            !(bootstrap_live && q.arm == BOOTSTRAP_ARM && q.purpose == TrialPurpose::Control)
        })
        .collect();
    ready.sort_by_key(|q| {
        (
            // A trial with a job on record first: it holds its place.
            !running.contains(q.trial_id.as_str()),
            q.seed_index,
            first_seen
                .get(q.arm.as_str())
                .copied()
                .unwrap_or(usize::MAX),
        )
    });
    let running = if include_started { 0 } else { running.len() };
    (running, ready)
}

/// The spec's `max_parallel`, else [`DEFAULT_MAX_PARALLEL`].
fn max_parallel(spec: &ExperimentSpec) -> usize {
    spec.max_parallel.unwrap_or(DEFAULT_MAX_PARALLEL).max(1) as usize
}

/// Step 9: spawn drivers of the ready trials while fewer than
/// `max_parallel` run. The trial ids whose driver was started.
pub(super) fn spawn_ready(
    exp: &str,
    tenant: Option<&str>,
    only: Option<&BTreeSet<String>>,
    include_started: bool,
) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, tenant, exp)?;
    let search = SpecSearch::from_env(None)?;
    let found = spec::find_spec_dir(exp, &declared.tenant, &search)?;
    let spec = spec::load_experiment(&found.dir).map_err(|e| anyhow!("{e}"))?;
    let folded = Folded::of(&read, declared);
    let (mut live, ready) = ready_trials(&read, &folded, include_started);
    let max = max_parallel(&spec);
    let class = spec.class.unwrap_or(QueueClass::Batch);
    let attempts = spec.retry.attempts.max(1);
    let mut started = Vec::new();
    for q in ready {
        if live >= max {
            break;
        }
        if only.is_some_and(|only| !only.contains(&q.trial_id)) {
            continue;
        }
        match unit::spawn_driver(&q.experiment, &q.trial_id, attempts, class) {
            Ok(SpawnResult::Spawned { unit }) => {
                eprintln!("trial {}: driver {unit}", q.trial_id);
                started.push(q.trial_id.clone());
                live += 1;
            }
            Ok(SpawnResult::AlreadyLive { unit }) => {
                eprintln!("trial {}: its driver {unit} runs already", q.trial_id);
                live += 1;
            }
            Err(error) => eprintln!("trial {}: start its driver: {error:#}", q.trial_id),
        }
    }
    // Step 10.
    if !started.is_empty() && !unit::linger_enabled() {
        eprintln!(
            "warning: lingering is off for this user, so the trials stop when your last \
             session ends; `loginctl enable-linger` keeps them running (blut never turns it on)"
        );
    }
    Ok(started)
}

/// `--foreground`: drive the ready trials in this process, one at a time,
/// until none is left; each trial is driven once per call. The trial ids
/// driven.
pub(super) async fn run_foreground(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    only: Option<&BTreeSet<String>>,
    include_started: bool,
) -> Result<Vec<String>> {
    preflight_start(Start::Foreground)?;
    let mut tried: BTreeSet<String> = BTreeSet::new();
    let mut driven = Vec::new();
    loop {
        let next = {
            let read = Sources::from_env()?.ledger().read()?;
            let declared = champion::find(&read, tenant, exp)?;
            let folded = Folded::of(&read, declared);
            let (_, ready) = ready_trials(&read, &folded, include_started);
            ready
                .into_iter()
                .find(|q| {
                    !tried.contains(&q.trial_id)
                        && only.is_none_or(|only| only.contains(&q.trial_id))
                })
                .map(|q| q.trial_id.clone())
        };
        let Some(trial) = next else {
            break;
        };
        tried.insert(trial.clone());
        eprintln!("trial {trial}: driving it in this process");
        let outcome = Box::pin(drive_watching_holds(reg, exp, &trial)).await?;
        eprintln!("trial {trial}: {outcome:?}");
        driven.push(trial);
    }
    Ok(driven)
}

/// `driver::run_trial`, printing the hold reasons of the trial's
/// running job from the host queue while it waits.
async fn drive_watching_holds(reg: &Catalog, exp: &str, trial: &str) -> Result<TrialOutcome> {
    let run = super::driver::run_trial(reg, exp, trial);
    tokio::pin!(run);
    let mut shown = String::new();
    loop {
        tokio::select! {
            outcome = &mut run => return outcome,
            () = tokio::time::sleep(HOLD_POLL) => {
                let (e, t) = (exp.to_string(), trial.to_string());
                let holds = tokio::task::spawn_blocking(move || holds_of(&e, &t))
                    .await
                    .unwrap_or_default();
                if !holds.is_empty() && holds != shown {
                    eprintln!("trial {trial}: held ({holds})");
                    shown = holds;
                }
            }
        }
    }
}

/// The hold reasons of the open job of trial `trial` in the host queue,
/// joined; empty when it holds nothing or cannot be read.
fn holds_of(exp: &str, trial: &str) -> String {
    let Ok(read) = Sources::from_env().and_then(|s| Ok(s.ledger().read()?)) else {
        return String::new();
    };
    let ended: BTreeSet<&str> = read
        .records
        .iter()
        .filter_map(|r| match r {
            ExpRecord::TrialEnded(e) if e.trial_id == trial => Some(e.job_id.as_str()),
            _ => None,
        })
        .collect();
    let Some(job) = read.records.iter().rev().find_map(|r| match r {
        ExpRecord::TrialStarted(s)
            if s.experiment == exp && s.trial_id == trial && !ended.contains(s.job_id.as_str()) =>
        {
            Some(s.job_id.clone())
        }
        _ => None,
    }) else {
        return String::new();
    };
    let Ok(snap) =
        crate::queue::snapshot_with(crate::queue::SnapshotOptions::new().without_history_ingest())
    else {
        return String::new();
    };
    let names: BTreeSet<String> = snap
        .jobs
        .iter()
        .filter(|j| j.job_id == job)
        .flat_map(|j| j.nodes.iter())
        .flat_map(|n| n.held_by.iter())
        .map(super::view::hold_name)
        .collect();
    names.into_iter().collect::<Vec<_>>().join(", ")
}
