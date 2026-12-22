// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Trial and preflight launches for experiments: the queue tickets they ask
//! for, and how a busy host is reported.

use super::*;

/// Launch one job of a trial and wait for it. Returns its job id.
///
/// `launch` is settled against the host here, after the class is set, so pass it
/// unresolved: resolving it first would take the class from the terminal.
///
/// # The trial ticket contract
///
/// Both the experiment and the scheduling track rely on this (docs/EXPERIMENTS.md
/// §9, EX-FND). What a trial asks the host queue for:
///
/// - **The class is always explicit**: the trial's own, else batch. It is never
///   taken from the terminal. [`LaunchOptions::resolve`] picks interactive when
///   stdin is one, and interactive work is not held back while a person uses the
///   machine, so `blut exp submit --foreground` would pass every limit that
///   batch work obeys.
/// - **Ticket metadata**: the project and priority of the experiment's spec.
///   Never freezable, never superseded by a newer ticket, never `--after`
///   another.
/// - **Always top-level.** A trial never inherits the lease of a job it is
///   started from. A nested launch takes only pool slots, so a GPU trial would
///   run with no GPU lease.
/// - **The wait is unlimited**, bounded by the trial's deadline.
///
/// This function enforces all four. The project and priority are taken from
/// `launch` (the caller sets them from the spec); anything else its ticket
/// metadata held is dropped. A wait given in `launch` is kept.
///
/// When the host has no room, because the scheduler lock is held on a host
/// without `broker.toml` or a node was not admitted within its wait, the
/// error holds a [`PlanError::NotAdmitted`](crate::framework::PlanError) in
/// its chain: the trial was not admitted, it did not fail.
///
/// The outputs go to the global cache, so scoring the same checkpoint again, or
/// a retry after a crash, is a cache hit.
///
/// [`LaunchOptions::resolve`]: super::launch_options::LaunchOptions::resolve
#[allow(dead_code)] // read by EX-driver
pub(crate) async fn launch_trial_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    launch: super::launch_options::LaunchOptions,
) -> Result<String> {
    let meta = top_level_ticket_meta(&launch.ticket_meta)?;
    let launch = with_trial_class(launch)
        .with_ticket_meta(meta)
        .top_level()
        .with_unlimited_wait_by_default()
        .resolve()?;
    let (marker, sweep_fp, device_index) = (None, None, None);
    let (shared_cache, no_cache, sync_io) = (true, false, false);
    launch_compiled_plan(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        launch,
    )
    .await
    .map_err(busy_as_not_admitted)
}

/// The ticket metadata of a trial or a preflight: the project and priority of
/// `asked`, never freezable, no supersede tag, nothing to start after.
pub(super) fn top_level_ticket_meta(
    asked: &blut_types::sched::TicketMeta,
) -> Result<blut_types::sched::TicketMeta> {
    let mut meta = blut_types::sched::TicketMeta::new()
        .with_priority(asked.priority)
        .map_err(|e| anyhow!("priority: {e}"))?;
    if let Some(project) = &asked.project {
        meta = meta.with_project(project.clone());
    }
    Ok(meta)
}

/// A launch the scheduler lock refused: another process holds it. The text is
/// what `recipe run` and `plan run` always printed; the type lets a trial or a
/// preflight tell "not admitted" from "failed".
#[derive(Debug)]
pub(super) struct LaunchBusy {
    pub(super) why: String,
}

impl std::fmt::Display for LaunchBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "acquire_exclusive: {}", self.why)
    }
}

impl std::error::Error for LaunchBusy {}

/// What holds the host, when `err` says a launch was not admitted: the
/// scheduler lock ([`LaunchBusy`]) or a node not admitted within its wait.
pub(super) fn busy_reason(err: &anyhow::Error) -> Option<String> {
    err.chain().find_map(|cause| {
        if let Some(busy) = cause.downcast_ref::<LaunchBusy>() {
            return Some(busy.why.clone());
        }
        match cause.downcast_ref::<crate::framework::PlanError>() {
            Some(not_admitted @ crate::framework::PlanError::NotAdmitted { .. }) => {
                Some(not_admitted.to_string())
            }
            _ => None,
        }
    })
}

/// A held scheduler lock as a [`PlanError::NotAdmitted`] of the first node
/// with no wait, under the original text, so the trial driver classifies it
/// as not admitted. Every other error is unchanged.
///
/// [`PlanError::NotAdmitted`]: crate::framework::PlanError::NotAdmitted
pub(super) fn busy_as_not_admitted(err: anyhow::Error) -> anyhow::Error {
    let Some(busy) = err.chain().find_map(|c| c.downcast_ref::<LaunchBusy>()) else {
        return err;
    };
    let text = busy.to_string();
    let hold = blut_types::admission::HoldReason::new(
        "scheduler.lock",
        blut_types::admission::HoldKind::Capacity,
    )
    .with_reason(busy.why.clone());
    anyhow::Error::new(crate::framework::PlanError::NotAdmitted {
        node_idx: 0,
        stage: "scheduler.lock".to_string(),
        waited: std::time::Duration::ZERO,
        holds: vec![hold],
    })
    .context(text)
}

/// The class rule of the trial ticket contract: batch unless the trial says
/// otherwise.
pub(super) fn with_trial_class(
    launch: super::launch_options::LaunchOptions,
) -> super::launch_options::LaunchOptions {
    match launch.class() {
        Some(_) => launch,
        None => launch.with_class(blut_types::admission::QueueClass::Batch),
    }
}

/// Why [`launch_preflight_plan`] did not run the plan to its end.
#[non_exhaustive]
#[allow(dead_code)] // read by SA-preflight
#[derive(Debug)]
pub(crate) enum PreflightLaunchError {
    /// The host has no room yet: a lease is held or, on a host without
    /// `broker.toml`, the scheduler lock is. Nothing ran.
    Busy {
        /// What holds it.
        why: String,
    },
    /// Anything else, the plan's own failure included.
    Failed(anyhow::Error),
}

/// Launch one job of a preflight's smoke run and wait for it. Returns its job
/// id. Pass `launch` unresolved, as to [`launch_trial_plan`].
///
/// # The preflight ticket contract
///
/// - It goes through host admission like any launch, and takes its GPU lease
///   there.
/// - The class is the caller's, else the usual default: interactive on a
///   terminal, else batch. A run capped at a minute or two may take an
///   interactive place; a trial may not.
/// - Always top-level. Never freezable, no supersede, no `--after`.
/// - It is marked as a preflight, so it writes no run record and no
///   `trial.json`, and the experiment ledger holds no `TrialStarted` for it.
/// - Nothing it produces enters the shared cache, and nothing it needs is read
///   from a cache.
///
/// This function enforces all of it. The project and priority come from
/// `launch`, which the caller sets from the spec; the class and the wait are
/// left as `launch` has them. A preflight started inside a nested lease is
/// still a top-level ticket with its own GPU lease.
///
/// [`PreflightLaunchError::Busy`] says the host had no room: the scheduler
/// lock is held on a host without `broker.toml`, or a node was not admitted
/// within its wait. Every other error is [`PreflightLaunchError::Failed`].
///
/// With [`launch_trial_plan`] it is the only way the experiment code reaches
/// this module.
#[allow(dead_code)] // read by SA-preflight
pub(crate) async fn launch_preflight_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    tenant: crate::tenant::Tenant,
    launch: super::launch_options::LaunchOptions,
) -> std::result::Result<String, PreflightLaunchError> {
    let meta = top_level_ticket_meta(&launch.ticket_meta).map_err(PreflightLaunchError::Failed)?;
    let mut launch = launch
        .with_ticket_meta(meta)
        .top_level()
        .resolve()
        .map_err(PreflightLaunchError::Failed)?;
    launch.run_facts.get_or_insert_default().preflight = true;
    let (marker, sweep_fp, device_index, experiment) = (None, None, None, None);
    let (shared_cache, no_cache, sync_io) = (false, true, false);
    launch_compiled_plan(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        launch,
    )
    .await
    .map_err(|err| match busy_reason(&err) {
        Some(why) => PreflightLaunchError::Busy { why },
        None => PreflightLaunchError::Failed(err),
    })
}
