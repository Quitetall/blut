// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut plan resume` of a job that has no recipe marker but recorded its
//! PlanSpec (`planspec.json`) and launch options (`launch.json`): a `plan
//! run` or `blut run` job (#142, P142-durable). `blut queue recover` relaunches
//! such a job after a reboot with exactly this command.
//!
//! The resume, in order:
//!
//! 1. `planspec.json` goes through the gate `plan check` and `plan run` use;
//! 2. it is refused when the code identity in `launch.json` is not this
//!    binary's: `code changed since launch; start a new run`;
//! 3. it is refused when a node would run a second time and is at-most-once
//!    ([`crate::broker::recover::first_refusal`]): a node that was running
//!    when the job stopped, or that finished without a cached result. A job
//!    whose state still reads `running` is then marked failed, with
//!    `interrupted by reboot: node <idx> (<label>) is at-most-once` when its
//!    driver ran in an earlier boot;
//! 4. the plan runs again in the same job directory, under the recorded launch
//!    options and the same admission and scheduler lock as `plan run`.
//!    Finished nodes are served from the job's cache where their stage caches
//!    them; a stage with a checkpoint slot resumes from its newest checkpoint;
//!    a paused node waits at the pause gate; a waiting node's host ticket is
//!    adopted with its place in the queue.
//!
//! This mirrors the recipe resume flow of `blut plan resume`
//! (`cli/mod.rs`), which runs the live-driver check before calling here.

use std::path::Path;

use anyhow::{Context, Result, anyhow};

use super::launch_options::{LAUNCH_FILE, LaunchOptions};
use crate::broker::recover::{self, Interruption};
use crate::framework::ExecCtx;
use crate::jobs::JobState;
use crate::run_record::OutcomeSrc;

/// Resume `job_id` (in `job_dir`) from its recorded PlanSpec. `marker_err`,
/// the error reading the recipe marker gave, is not needed: the caller only
/// comes here when `planspec.json` exists.
pub(super) async fn resume(
    reg: &crate::framework::Catalog,
    job_id: &str,
    job_dir: &Path,
    _marker_err: anyhow::Error,
) -> Result<()> {
    let spec_path = job_dir.join("planspec.json");
    let text = std::fs::read_to_string(&spec_path)
        .with_context(|| format!("read {}", spec_path.display()))?;
    let accepted = super::plan_check::check(reg, &text)
        .map_err(|e| anyhow!("job {job_id}: its recorded PlanSpec does not check: {e}"))?;
    check_code_identity(job_id, job_dir)?;

    // A node that must not run twice ends the resume before anything runs.
    let state = crate::jobs::read_state(job_id).ok();
    let cause = Interruption::of(job_dir, state);
    let graph = accepted
        .plan
        .graph_structure()
        .map_err(|e| anyhow!("job {job_id}: plan graph: {e}"))?;
    let lines = crate::jobs::read_status_lines_at(job_dir).unwrap_or_default();
    let observed = crate::framework::graph::fold_job(&graph, &lines);
    let facts =
        recover::node_facts(&accepted.plan).map_err(|e| anyhow!("job {job_id}: plan: {e}"))?;
    if let Some(message) = recover::first_refusal(&graph, &observed, &facts, cause) {
        if cause != Interruption::Ended {
            recover::fail_job(job_id, job_dir, &message)?;
        }
        return Err(anyhow!("job {job_id}: {message}"));
    }

    let launch = LaunchOptions::from_persisted(job_dir)?
        .unwrap_or_default()
        .resolve()?;
    let name = accepted.spec.name.clone();
    let mut plan = accepted.plan;
    if let Some(needs) = &launch.default_needs {
        plan.apply_default_needs(needs);
    }
    let tenant =
        crate::jobs::read_tenant(job_id).with_context(|| format!("read tenant for {job_id}"))?;
    let tenant_admission = super::recipe::launch_tenant_admission(
        &name,
        &plan,
        crate::config::launcher::LaunchTarget::Local,
        &launch,
        tenant.clone(),
    )
    .await?;

    // The executor context `plan run` builds (recipe.rs,
    // prepare_compiled_plan_launch), in the existing job directory.
    let local = crate::config::launcher::LaunchTarget::Local;
    let snapshot = tenant_admission.snapshot();
    let declared = plan.max_declared_envelope();
    let recipe_args = plan.exec_view().recipe_args.clone();
    let admitted_workers =
        super::gate::admitted_workers_for(&name, &recipe_args, declared.as_ref(), snapshot);
    let admitted_batch_size = admitted_workers.and_then(|workers| {
        super::gate::admitted_batch_size_for(
            &name,
            &recipe_args,
            declared.as_ref(),
            workers,
            snapshot,
        )
    });
    let warm = super::gate::warm_context(&recipe_args);
    let tuned = admitted_workers.map(|w| (w, admitted_batch_size));
    let footprint = super::gate::footprint_or_floor(
        super::gate::plan_footprint_declared(declared.as_ref(), &name, tuned, warm),
        &name,
    )?;
    let mut ctx = launch
        .apply(ExecCtx::new(job_dir.to_path_buf()))
        .with_tenant(tenant.clone())
        .with_sync_io(false);
    if let Some(budget) = tenant_admission
        .executor_budget_gib(crate::broker::admission::DEFAULT_FLOOR_GIB)
        .map_err(|e| anyhow!("tenant admission: {e}"))?
    {
        ctx = ctx.with_memory_budget(budget);
    }
    ctx = ctx.with_launch_target(local).with_device_index(None);
    let gpu_pool = crate::config::launcher::launcher_for(local).capacity();
    let gpu_inventory = crate::broker::gpu::GpuInventory::probe();
    let gpu_inventory = if gpu_inventory.len() >= gpu_pool.max(1) {
        gpu_inventory
    } else {
        crate::broker::gpu::GpuInventory::homogeneous(gpu_pool.max(1), 0)
    };
    ctx = ctx.with_gpu_scheduler(crate::broker::gpu::GpuScheduler::new(gpu_inventory));
    if let Some(workers) = admitted_workers {
        ctx = ctx.with_admitted_workers(workers);
    }
    if let Some(batch) = admitted_batch_size {
        ctx = ctx.with_admitted_batch_size(batch);
    }
    let (plan, footprint) = super::gate::configure_training_io_admission(
        &format!("resume '{name}'"),
        plan,
        &mut ctx,
        &recipe_args,
        admitted_workers,
        admitted_batch_size,
        footprint,
        snapshot,
        local,
    )?;
    // The resume, judged over what its plan gives its stages now and
    // recorded in its job directory: its custody is the stricter of that
    // and its record (docs/EXPORT_BOUNDARY.md §4.3).
    let run = super::recipe::judge_resume(
        job_id,
        job_dir,
        &tenant,
        &plan,
        local,
        &format!("resume '{name}'"),
    )?;
    ctx = ctx.with_run_custody(run.clone());
    ctx.cache = std::sync::Arc::new((*ctx.cache).clone().with_custody(run));

    // Admission and the scheduler lock come before the job is marked
    // running, as in the recipe resume: a resume refused here keeps the state
    // the job had.
    let super::launch_admission::LaunchGuards {
        reservation: _tenant_reservation,
        lock,
        ticker: _presence_ticker,
        supersede: _supersede,
    } = super::launch_admission::reserve_and_lock(super::launch_admission::LaunchLockRequest {
        runs_here: true,
        tenant_admission: &tenant_admission,
        footprint: &footprint,
        device_index: None,
        holder: format!("blut-resume:{job_id}"),
        job_id,
        launch: &launch,
    })
    .map_err(|error| match error {
        super::launch_admission::LaunchLockError::Admission(reason) => {
            anyhow!("resume '{name}' admission refused: {reason}")
        }
        super::launch_admission::LaunchLockError::Lock(e) => anyhow!("acquire_exclusive: {e}"),
    })?;

    // This attempt is `<job>~a<n>` (D12): its processes see that run, and the
    // ledger records it when the first launch was a run.
    let run_env = crate::run_record::resume_run(job_id, job_dir)
        .with_context(|| format!("record the resume of {job_id}"))?;
    ctx = ctx.with_run_env(run_env);
    crate::jobs::write_state(job_id, JobState::Running)
        .with_context(|| format!("write Running state for {job_id}"))?;
    let _driver = crate::jobs::record_driver(job_id);
    crate::python_kill::bind_current_job(job_id.to_string());
    super::install_cancel_handler(ctx.cancel.clone());

    eprintln!("resuming {name} ({job_id})");
    eprintln!("dir      {}", job_dir.display());
    if let Some(lock) = &lock {
        tracing::debug!("lock     {}", lock.path().display());
    }
    super::persist_plan_graph_as(&plan, job_dir, &name);
    // launch.json now names this binary and boot; the options are the same.
    if let Err(e) = launch.persist(job_dir) {
        tracing::warn!("write launch.json for {job_id}: {e:#}");
    }
    let result = crate::framework::execute_plan(plan, ctx).await;
    drop(lock);
    crate::python_kill::unbind_current_job();
    match result {
        Ok(r) => {
            crate::run_record::finish_run(job_id, JobState::Done, &OutcomeSrc::State)
                .with_context(|| format!("write Done state for {job_id}"))?;
            eprintln!(
                "done — {} ingredients, {} cache hits, {} misses, elapsed {:?}",
                r.n_stages, r.n_cache_hits, r.n_cache_misses, r.elapsed
            );
            if let Err(e) = crate::lineage_db::ingest_job(job_id, &name, "done") {
                tracing::warn!("lineage index {job_id}: {e}");
            }
            Ok(())
        }
        Err(e) => {
            let (state, outcome) = super::recipe::terminal_for_error(&e);
            if let Err(se) = crate::run_record::finish_run(job_id, state, &OutcomeSrc::Plan(&e)) {
                tracing::warn!("write {outcome} state for {job_id}: {se}");
            }
            if let Err(ie) = crate::lineage_db::ingest_job(job_id, &name, outcome) {
                tracing::warn!("lineage index {job_id}: {ie}");
            }
            Err(super::exit::plan_exit(
                anyhow::Error::from(e).context("plan execution failed"),
            ))
        }
    }
}

/// Refuse unless `launch.json` records this binary's code identity: the
/// cache keys, the stages and their semantics all come from the code.
fn check_code_identity(job_id: &str, job_dir: &Path) -> Result<()> {
    let path = job_dir.join(LAUNCH_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!(
                "job {job_id} has no {LAUNCH_FILE}, so the code it ran cannot be checked; \
                 start a new run"
            ));
        }
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let launch: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    let recorded = launch
        .get("code_identity")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let current = code_identity_hex();
    if recorded != current {
        let short = |hex: &str| hex.get(..12).unwrap_or(hex).to_string();
        return Err(anyhow!(
            "job {job_id}: code changed since launch; start a new run (launched by code {}, \
             this binary is {})",
            if recorded.is_empty() {
                "unknown".to_string()
            } else {
                short(recorded)
            },
            short(&current)
        ));
    }
    Ok(())
}

/// Hex of this binary's code identity digest, as `launch.json` records it.
fn code_identity_hex() -> String {
    crate::framework::code_identity::current_digest()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
