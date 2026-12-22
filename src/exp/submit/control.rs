// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The verbs that steer queued trials: approve, cancel, pause, unpause and
//! resume.

use super::*;

// ── approve, cancel, pause, unpause, resume ─────────────────────────

/// The live trials of `exp` that wait for an approval.
fn pending_approval<'a>(read: &'a ExpLedgerRead, folded: &Folded<'a>) -> Vec<&'a TrialQueued> {
    let each_launch = folded.declared.approval == ApprovalRule::EachLaunch;
    folded
        .live_trials()
        .into_iter()
        .filter(|q| {
            let pending = each_launch || q.approval == ApprovalState::Pending;
            let at = folded
                .queued
                .iter()
                .rev()
                .find(|(_, x)| x.trial_id == q.trial_id)
                .map_or(0, |(pos, _)| *pos);
            let approved = read.records.iter().skip(at + 1).any(|r| {
                matches!(r, ExpRecord::TrialApproved(a)
                    if a.trial_id == q.trial_id && a.experiment == q.experiment)
            });
            let started = folded
                .starts
                .iter()
                .any(|(pos, s)| *pos > at && s.trial_id == q.trial_id);
            pending && !approved && !started
        })
        .collect()
}

/// `blut exp approve`: record `trials` (or every waiting one) approved, then
/// start them. The trial ids approved.
pub async fn approve(
    reg: &Catalog,
    exp: &str,
    tenant: Option<&str>,
    trials: &[String],
    all: bool,
    how: Start,
) -> Result<Vec<String>> {
    if trials.is_empty() && !all {
        return Err(usage("name the trials to approve, or pass --all"));
    }
    preflight_start(how)?;
    let sources = Sources::from_env()?;
    let actor = super::actor::acting_user();
    let (tenant_key, ids) = {
        let read = sources.ledger().read()?;
        let declared =
            champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
        let folded = Folded::of(&read, declared);
        let waiting: Vec<String> = pending_approval(&read, &folded)
            .into_iter()
            .map(|q| q.trial_id.clone())
            .collect();
        let ids: Vec<String> = if all {
            waiting
        } else {
            if let Some(t) = trials.iter().find(|t| !waiting.contains(t)) {
                return Err(usage(format!(
                    "trial `{t}` of `{exp}` does not wait for an approval"
                )));
            }
            trials.to_vec()
        };
        (declared.tenant.clone(), ids)
    };
    if ids.is_empty() {
        eprintln!("no trial of {exp} waits for an approval");
        return Ok(ids);
    }
    let now = champion::now_unix();
    let lines: Vec<ExpRecord> = ids
        .iter()
        .map(|id| TrialApproved::new(&tenant_key, exp, now, id, &actor).into())
        .collect();
    sources.ledger().update(|_| Ok((lines, ())))?;
    let only: BTreeSet<String> = ids.iter().cloned().collect();
    start(reg, exp, Some(&tenant_key), how, Some(&only)).await?;
    Ok(ids)
}

/// The open jobs (started, not ended) of `exp`'s trials, of `arm` when
/// given: `(trial, job, unit)`.
fn open_jobs(folded: &Folded<'_>, arm: Option<&str>) -> Vec<(String, String, String)> {
    let ended: BTreeSet<&str> = folded.ends.iter().map(|e| e.job_id.as_str()).collect();
    folded
        .starts
        .iter()
        .filter(|(_, s)| !ended.contains(s.job_id.as_str()))
        .filter(|(_, s)| {
            arm.is_none_or(|arm| {
                blut_types::experiment::parse_trial_id(&s.trial_id)
                    .is_some_and(|(_, a, _)| a == arm)
            })
        })
        .map(|(_, s)| (s.trial_id.clone(), s.job_id.clone(), s.unit.clone()))
        .collect()
}

/// Append an `experiment_state` line for `exp` (or its `arm`); the
/// experiment's tenant.
fn record_state(
    sources: &Sources,
    exp: &str,
    tenant: Option<&str>,
    arm: Option<&str>,
    state: StateChange,
) -> Result<String> {
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    if let Some(arm) = arm
        && Folded::of(&read, declared).arm(arm).is_none()
    {
        return Err(usage(format!(
            "experiment `{exp}` has no registered arm `{arm}`"
        )));
    }
    let line = ExperimentState::new(
        &declared.tenant,
        exp,
        champion::now_unix(),
        state,
        super::actor::acting_user(),
    )
    .with_arm(arm.map(str::to_string));
    let tenant = declared.tenant.clone();
    sources.ledger().append(&line.into())?;
    Ok(tenant)
}

/// `blut exp cancel`: record the cancel, stop the driver units of the live
/// trials (`systemctl --user stop`, `$BLUT_SYSTEMCTL` when set), and cancel
/// the jobs of drivers that run in a terminal. The trials stopped.
pub async fn cancel(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Cancelled)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut stopped = Vec::new();
    for q in folded.live_trials() {
        if arm.is_some_and(|a| a != q.arm) {
            continue;
        }
        let unit = unit::driver_unit_name(exp, &q.trial_id);
        let status = crate::jobs::systemctl_command()
            .args(["--user", "stop", &format!("{unit}.service")])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if status.is_ok_and(|s| s.success()) {
            stopped.push(q.trial_id.clone());
        }
    }
    for (trial, job, unit) in open_jobs(&folded, arm) {
        if !unit.is_empty() {
            continue;
        }
        match crate::jobs::cancel_job(&job, CANCEL_GRACE).await {
            Ok(()) if !stopped.contains(&trial) => stopped.push(trial),
            Ok(()) => {}
            Err(error) => eprintln!("cancel job {job} of trial {trial}: {error}"),
        }
    }
    Ok(stopped)
}

/// `blut exp pause`: no trial or job starts, and the running jobs of the
/// trials are paused (`pause::pause_job`). The jobs paused.
pub fn pause(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Paused)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut paused = Vec::new();
    for (trial, job, _) in open_jobs(&folded, arm) {
        let reason = Some(format!("blut exp pause {exp}"));
        match crate::pause::pause_job(&job, None, reason) {
            Ok(()) => paused.push(job),
            Err(error) => eprintln!("pause job {job} of trial {trial}: {error:#}"),
        }
    }
    Ok(paused)
}

/// `blut exp unpause`: trials may start again, and paused jobs go on. The
/// jobs unpaused. Drivers that exited while paused start with `exp resume`.
pub fn unpause(exp: &str, tenant: Option<&str>, arm: Option<&str>) -> Result<Vec<String>> {
    let sources = Sources::from_env()?;
    let tenant = record_state(&sources, exp, tenant, arm, StateChange::Resumed)?;
    let read = sources.ledger().read()?;
    let declared = champion::find(&read, Some(&tenant), exp)?;
    let folded = Folded::of(&read, declared);
    let mut unpaused = Vec::new();
    for (_, job, _) in open_jobs(&folded, arm) {
        if crate::pause::unpause_job(&job, None).is_ok() {
            unpaused.push(job);
        }
    }
    Ok(unpaused)
}

/// `blut exp resume`: start drivers again for the live trials of `exp` (or
/// of every experiment) that have none. A trial whose driver was lost goes
/// on where its records end. The trial ids started.
pub async fn resume(
    reg: &Catalog,
    exp: Option<&str>,
    tenant: Option<&str>,
    how: Start,
) -> Result<Vec<String>> {
    preflight_start(how)?;
    let read = Sources::from_env()?.ledger().read()?;
    let exps: Vec<(String, String)> = match exp {
        Some(exp) => {
            let d = champion::find(&read, tenant, exp).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
            vec![(d.experiment.clone(), d.tenant.clone())]
        }
        None => champion::declarations(&read)
            .into_iter()
            .map(|d| (d.experiment.clone(), d.tenant.clone()))
            .collect(),
    };
    drop(read);
    let mut started = Vec::new();
    for (exp, tenant) in exps {
        let got = match how {
            Start::Queued => Vec::new(),
            Start::Detached => spawn_ready(&exp, Some(&tenant), None, true)?,
            Start::Foreground => run_foreground(reg, &exp, Some(&tenant), None, true).await?,
        };
        started.extend(got);
    }
    Ok(started)
}
