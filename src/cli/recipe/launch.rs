// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Launch a compiled plan as a job: prepare the job directory, admit it,
//! wait for the RAM it needs, and execute it.

use super::*;

/// Launch an ALREADY-COMPILED plan end-to-end: footprint → job dir → ExecCtx →
/// admission gate → scheduler lock → execute → Done/Failed → lineage index.
/// The shared launch core behind both `run_one_recipe` (a registry recipe,
/// compiled via its `compile_fn`) and the declarative `.toml` launch path
/// (`recipe declare --run`, compiled via `DeclarativeRecipe::compile`). Both
/// paths get IDENTICAL admission/containment/cache treatment — the only
/// difference is `marker`: `Some` for a registry recipe (resumable by
/// name+args), `None` for a declarative launch (no registry recipe to resume
/// from, so no marker is written).
pub(in crate::cli) struct PreparedRecipeLaunch {
    name: String,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    footprint: crate::broker::Footprint,
    tenant_admission: std::sync::Arc<crate::broker::tenant_quota::TenantAdmission>,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    job_id: String,
    job_dir: std::path::PathBuf,
    ctx: crate::framework::ExecCtx,
    device_index: Option<usize>,
    #[cfg(feature = "cloud")]
    cloud: Option<super::cloud::CloudRun>,
    /// General-runner launch options, recorded in `launch.json`.
    launch: super::launch_options::LaunchOptions,
    /// The launch, judged (docs/EXPORT_BOUNDARY.md §4.1): recorded in the
    /// job directory before anything else of it.
    custody: crate::custody::gate::JudgedLaunch,
}

impl PreparedRecipeLaunch {
    /// Whole-GiB charge for outer schedulers. The exact prepared footprint
    /// includes the selected async-I/O profile; saturation only affects values
    /// too large for Tokio's `u32` semaphore API, which already run alone.
    pub(in crate::cli) fn footprint_gib(&self) -> u32 {
        let gib = self
            .footprint
            .ram_bytes
            .div_ceil(crate::broker::footprint::GIB);
        u32::try_from(gib).unwrap_or(u32::MAX)
    }

    #[cfg(test)]
    pub(in crate::cli) fn selected_training_io_profile(
        &self,
    ) -> Option<&crate::framework::TrainingIoProfile> {
        self.ctx.training_io_profiles.values().next()
    }

    pub(in crate::cli) async fn execute(self) -> Result<String> {
        let Self {
            name,
            plan,
            marker,
            sweep_fp,
            footprint,
            tenant_admission,
            tenant,
            experiment,
            job_id,
            job_dir,
            ctx,
            device_index,
            #[cfg(feature = "cloud")]
            cloud,
            launch,
            custody,
        } = self;

        // The cloud queue is reached before anything is written for the job,
        // so a wrong endpoint or rejected credentials leave nothing behind.
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud {
            cloud.probe().await?;
        }

        // Admission and the scheduler lock come BEFORE anything is written for
        // this job. A launch refused here never started: it used to leave a
        // job directory marked `failed` behind, one per refused attempt, in
        // `blut jobs` (the same reason `plan resume` takes them first).
        //
        // This reservation consumes the same exact footprint and immutable
        // TenantAdmission snapshot used during profile selection. In
        // particular, a prepared partition cell cannot silently re-probe or
        // resolve a second async-I/O candidate before execution.
        //
        // A cloud run takes neither: its stages run on the workers, so this
        // machine's free RAM and its one training slot say nothing about it.
        #[cfg(feature = "cloud")]
        let runs_here = cloud.is_none();
        #[cfg(not(feature = "cloud"))]
        let runs_here = true;
        let super::launch_admission::LaunchGuards {
            reservation: _tenant_reservation,
            lock,
            ticker: _presence_ticker,
            supersede: _supersede,
        } = super::launch_admission::reserve_and_lock(super::launch_admission::LaunchLockRequest {
            runs_here,
            tenant_admission: &tenant_admission,
            footprint: &footprint,
            device_index,
            holder: format!("blut-recipe:{job_id}"),
            job_id: &job_id,
            launch: &launch,
        })
        .map_err(|error| match error {
            super::launch_admission::LaunchLockError::Admission(reason) => {
                anyhow!("recipe '{name}' admission refused: {reason}")
            }
            super::launch_admission::LaunchLockError::Lock(error) => {
                anyhow::Error::new(LaunchBusy { why: error })
            }
        })?;

        // Preparation may wait behind an outer scheduler, so it must not leave
        // an orphan job directory merely by computing an admission witness.
        // Materialize persistent job state only once execution actually owns
        // that scheduler permit.
        //
        // The experiment label is settled before anything is written. A launch
        // named by a deploy URI (`registry://plan@prod`) defaulted it to that
        // URI, which is not a valid experiment name, and failed after the job
        // directory existed but before its state did: `blut jobs` then listed a
        // job that read as `running` forever.
        let run_experiment = experiment.clone();
        let experiment = experiment.unwrap_or_else(|| experiment_label(&name));
        if !crate::experiment_registry::is_safe_experiment_name(&experiment) {
            return Err(anyhow!(
                "invalid --experiment '{experiment}' (expected [A-Za-z0-9_.-]+)"
            ));
        }
        let materialized_job_dir = crate::paths::job_dir(&job_id)?;
        debug_assert_eq!(materialized_job_dir, job_dir);
        let markerless = marker.is_none();
        let run = crate::run_record::LaunchFacts {
            recipe: &name,
            args: plan.recipe_args(),
            experiment: run_experiment.as_deref(),
            run_facts: launch.run_facts.as_ref(),
            handles: None,
        };
        let persisted = persist_launch_records(
            &job_id,
            &job_dir,
            &tenant,
            &custody,
            &experiment,
            marker,
            run,
        );
        // Not held across the awaits below: this future is moved through
        // several frames of every launch.
        drop(run_experiment);
        if let Err(error) = persisted {
            // Nothing ran: remove the partial job rather than leave one behind.
            let _ = std::fs::remove_dir_all(&job_dir);
            return Err(error);
        }
        let _driver = crate::jobs::record_driver(&job_id);
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud
            && let Err(error) = cloud.record(&job_dir)
        {
            let _ = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::State,
            );
            return Err(error);
        }

        // KILL-2/KILL-3: bind this job so backend spawns mirror the python
        // child's PROCESS GROUP id into the job pid file (not blut's own pid).
        crate::python_kill::bind_current_job(job_id.clone());

        // KILL-3: trap SIGTERM/ctrl-c. On signal, cancel the executor token AND
        // killpg the live child group, then return so the scheduler lock drops.
        install_cancel_handler(ctx.cancel.clone());

        // Sensord marks an event dispatched only after this exact recipe owns
        // both its tenant reservation and scheduler lock. The durable marker
        // closes the daemon-crash window: restart recovery treats an admitted
        // child as seen even if the parent died before appending `.seen`.
        if let Err(error) = crate::trigger::acknowledge_admission_from_env(&job_id) {
            crate::python_kill::unbind_current_job();
            if let Err(state_error) = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::State,
            ) {
                tracing::warn!("write Failed state for {job_id}: {state_error}");
            }
            return Err(anyhow!(
                "recipe '{name}' could not acknowledge trigger admission: {error}"
            ));
        }

        eprintln!("recipe {name}");
        eprintln!("job    {job_id}");
        eprintln!("dir    {}", job_dir.display());
        if let Some(lock) = &lock {
            tracing::debug!("lock   {}", lock.path().display());
        }

        // A launch with no recipe marker (a plan file, a declared recipe, a
        // deploy pointer) is re-indexed from its plan graph, so the graph
        // carries the name the run is recorded under. A pointer launch is
        // recorded as `registry://plan@<name>` while its graph kept the
        // published spec's name: `lineage reindex` then refused the run
        // ("recipe is immutable"), or on a fresh index recorded the spec name,
        // so an SLA rule scoped to the pointer stopped matching its runs.
        if markerless {
            persist_plan_graph_as(&plan, &job_dir, &name);
        } else {
            persist_plan_graph(&plan, &job_dir);
        }
        // The general runner's resume records: the PlanSpec a `plan run` job
        // ran, and how the job was launched. Best-effort, like the graph.
        if let Some(spec) = &launch.resume_spec {
            match serde_json::to_vec_pretty(spec) {
                Ok(body) => {
                    if let Err(e) = std::fs::write(job_dir.join("planspec.json"), body) {
                        tracing::warn!("write planspec.json for {job_id}: {e}");
                    }
                }
                Err(e) => tracing::warn!("encode planspec.json for {job_id}: {e}"),
            }
        }
        if let Err(e) = launch.persist(&job_dir) {
            tracing::warn!("write launch.json for {job_id}: {e:#}");
        }
        // `ctx` owns the private preparation witness, so `execute_plan`
        // dispatches this exact post-DCE plan/profile without resolving again.
        let result = crate::framework::execute_plan(plan, ctx).await;
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud {
            cloud.sweep(&job_dir).await;
        }
        drop(lock);
        crate::python_kill::unbind_current_job();
        match result {
            Ok(result) => {
                crate::run_record::finish_run(
                    &job_id,
                    JobState::Done,
                    &crate::run_record::OutcomeSrc::State,
                )
                .with_context(|| format!("write Done state for {job_id}"))?;
                eprintln!(
                    "done — {} ingredients, {} cache hits, {} misses, elapsed {:?}",
                    result.n_stages, result.n_cache_hits, result.n_cache_misses, result.elapsed
                );
                if !result.warnings.is_empty() {
                    eprintln!(
                        "⚠ training OK — completed with {} advisory warning(s) (the run did NOT fail):",
                        result.warnings.len()
                    );
                    for warning in &result.warnings {
                        eprintln!(
                            "    · {} (advisory, skipped): {}",
                            warning.stage, warning.reason
                        );
                    }
                    eprintln!(
                        "  the trained output + metrics are preserved — `blut results {job_id}` / `blut lineage show {job_id}`."
                    );
                }
                if let Some(fingerprint) = sweep_fp {
                    record_sweep_completion(fingerprint, &job_id);
                }
                if let Err(error) = crate::lineage_db::ingest_job(&job_id, &name, "done") {
                    tracing::warn!("lineage index {job_id}: {error}");
                }
                write_run_summary(
                    &job_id,
                    &job_dir,
                    RunOutcome::Succeeded {
                        stages_total: result.n_stages,
                        cache_hits: result.n_cache_hits,
                        cache_misses: result.n_cache_misses,
                        warnings: result.warnings.len(),
                    },
                );
                Ok(job_id)
            }
            Err(error) => {
                let (state, outcome) = terminal_for_error(&error);
                if let Err(state_error) = crate::run_record::finish_run(
                    &job_id,
                    state,
                    &crate::run_record::OutcomeSrc::Plan(&error),
                ) {
                    tracing::warn!("write {outcome} state for {job_id}: {state_error}");
                }
                if let Err(index_error) = crate::lineage_db::ingest_job(&job_id, &name, outcome) {
                    tracing::debug!("lineage index ({outcome}) {job_id}: {index_error}");
                }
                // Carries the job and its state, for a `--json` run result.
                let error = anyhow::Error::new(super::json_out::LaunchEnded {
                    job_id: job_id.clone(),
                    state,
                    source: error,
                });
                write_run_summary(&job_id, &job_dir, RunOutcome::Failed { error: &error });
                Err(error)
            }
        }
    }
}

/// The job state and lineage outcome for a plan that ended in `error`. A run
/// stopped by `blut cancel` or Ctrl-C used to be recorded as `failed` in the
/// lineage index, beside a `cancelled` job state.
pub(in crate::cli) fn terminal_for_error(
    error: &crate::framework::PlanError,
) -> (JobState, &'static str) {
    let cancelled = match error {
        crate::framework::PlanError::Cancelled => true,
        crate::framework::PlanError::StageFailed { source, .. } => {
            matches!(source, crate::framework::StageError::Cancelled)
        }
        _ => false,
    };
    if cancelled {
        (JobState::Cancelled, "cancelled")
    } else {
        (JobState::Failed, "failed")
    }
}

/// The default experiment label for a launch named `name`: the name itself
/// when it is a valid experiment name, else the name with every other
/// character replaced by `_` (a deploy URI, say).
pub(super) fn experiment_label(name: &str) -> String {
    if crate::experiment_registry::is_safe_experiment_name(name) {
        return name.to_string();
    }
    let label: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let label = label.trim_start_matches(['.', '-']).replace("..", "_");
    if crate::experiment_registry::is_safe_experiment_name(&label) {
        label
    } else {
        "plan".to_string()
    }
}

/// Backstop: every local launch passes through `prepare_compiled_plan_launch`.
/// A k8s placement that reaches it was not submitted to a cluster, and a p2p
/// or cloud placement has no execution adapter on any command path; running
/// either on this machine would claim a placement that did not happen. It
/// refuses before the job directory exists.
pub(super) fn refuse_unplaced_local_launch(
    name: &str,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let surface = format!("'{name}' on this path");
    if launch_target == crate::config::launcher::LaunchTarget::K8s {
        return Err(anyhow!(crate::config::k8s_cluster::refuse_surface(
            &surface
        )));
    }
    // A p2p launch is placed when the command that started it joined a mesh.
    #[cfg(feature = "p2p")]
    if launch_target == crate::config::launcher::LaunchTarget::P2P
        && super::mesh_launch::active().is_some()
    {
        return Ok(());
    }
    // A cloud launch installs its adapter below; what it needs is checked
    // there, so a build without the feature still refuses here.
    if launch_target == crate::config::launcher::LaunchTarget::Cloud {
        return crate::config::launcher::check_cloud_launch(&surface).map_err(|e| anyhow!("{e}"));
    }
    crate::config::launcher::check_launcher_placeable(launch_target, &surface)
        .map_err(|e| anyhow!("{e}"))
}

/// Refuse a preset job id that [`crate::jobs::new_job_id`] could not have
/// made: `YYYYMMDD-HHMMSS-NNNNNNNNN`, digits only.
pub(super) fn check_preset_job_id(job_id: &str) -> Result<()> {
    let parts: Vec<&str> = job_id.split('-').collect();
    let shaped = matches!(parts.as_slice(), [date, time, nanos]
        if date.len() == 8 && time.len() == 6 && nanos.len() == 9)
        && parts
            .iter()
            .all(|part| part.bytes().all(|b| b.is_ascii_digit()));
    if shaped {
        Ok(())
    } else {
        Err(anyhow!(
            "preset job id '{job_id}' is not a job id (YYYYMMDD-HHMMSS-NNNNNNNNN)"
        ))
    }
}

/// What a launch of `plan` gives its stages (docs/EXPORT_BOUNDARY.md §3.1):
/// the recipe args, each compiled node's and each map template's
/// ([`crate::custody::LaunchInputs::add_plan`]); what its `marker` records
/// (the resolved and the source args, and what each registry handle
/// resolved to); the PlanSpec it was lowered from; the default needs
/// overlay; and the launch options a stage or the queue is handed, with
/// the `experiment` label the launch names.
pub(in crate::cli) fn plan_launch_inputs(
    plan: &crate::framework::plan::CompiledPlan,
    marker: Option<&RecipeMarker>,
    launch: &super::launch_options::LaunchOptions,
    experiment: Option<&str>,
) -> Result<crate::custody::LaunchInputs> {
    let mut inputs = crate::custody::LaunchInputs::of_plan(plan);
    if let Some(marker) = marker {
        inputs.add_marker(
            &marker.args,
            marker.source_args.as_ref(),
            &marker.resolved_handles,
        )?;
    }
    if let Some(spec) = &launch.resume_spec {
        inputs.add_plan_spec(spec)?;
    }
    if let Some(needs) = &launch.default_needs {
        inputs.add_overlay("default_needs", serde_json::to_value(needs)?);
    }
    let mut options = launch.judged();
    if let Some(experiment) = experiment {
        if !options.is_object() {
            options = serde_json::Value::Object(serde_json::Map::new());
        }
        if let Some(options) = options.as_object_mut() {
            options.insert("experiment".into(), serde_json::json!(experiment));
        }
    }
    inputs.add_launch_options(options);
    Ok(inputs)
}

/// Judge the resume of job `job_id` in `tenant` (docs/EXPORT_BOUNDARY.md
/// §4.3) by what its recompiled `plan` gives its stages now, recorded as
/// `resume-N` and logged: its custody is the stricter of its record, its
/// log and this, and a job with no v2 record stays Restricted (withheld).
/// `$NAME` expands from this process's environment and the run-facts
/// variables the resumed run is given (`run_record::resume_env`). Prints
/// the verdict line and refuses a `launch_target` that runs the whole plan
/// elsewhere unless the job is still Open, and a resume the job's log
/// cannot record. `what` names the resume.
pub(in crate::cli) fn judge_resume(
    job_id: &str,
    job_dir: &std::path::Path,
    tenant: &crate::tenant::Tenant,
    plan: &crate::framework::plan::CompiledPlan,
    launch_target: crate::config::launcher::LaunchTarget,
    what: &str,
) -> Result<std::sync::Arc<crate::custody::gate::RunCustody>> {
    let run_env = crate::run_record::resume_env(job_id, job_dir)
        .with_context(|| format!("the run facts of {what}"))?;
    // A trial's job is handed the trial's scratch again: the jobs it was
    // handed to are judged with the resume, as at the launch (G11).
    let trial_jobs = crate::run_record::resume_trial_jobs(job_id, job_dir)
        .with_context(|| format!("the trial jobs of {what}"))?;
    let mut options = crate::custody::LaunchInputs::default();
    if !trial_jobs.is_empty() {
        options.add_launch_options(serde_json::json!({
            "run_facts": { "trial_jobs": trial_jobs }
        }));
    }
    add_cluster_settings(&mut options, launch_target)?;
    let (verdict, run) =
        crate::custody::gate::RunCustody::resume(job_id, job_dir, tenant, plan, &run_env, options)
            .map_err(|e| anyhow!("{what}: {e}"))?;
    crate::custody::gate::print_verdict(job_id, &verdict);
    crate::custody::gate::require_placeable(tenant, run.class(), launch_target, what)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(run)
}

/// Judge a launch (docs/EXPORT_BOUNDARY.md §4.1) of job `job_id` in
/// `tenant` with `inputs`, `plan` naming its nodes' working directories and
/// environment, and `run_env` the run-facts variables every process of the
/// run is given (`$NAME` expands from them and this process's
/// environment): print its verdict line (G20), refuse it when
/// `require_open` and it is not Open (exit 77), and refuse a
/// `launch_target` that runs the whole plan off the box unless it is Open.
/// Nothing of the job exists yet, so a refusal leaves nothing behind.
/// `what` names the launch.
#[allow(clippy::too_many_arguments)]
pub(in crate::cli) fn judge_launch(
    job_id: &str,
    tenant: &crate::tenant::Tenant,
    inputs: crate::custody::LaunchInputs,
    plan: Option<&crate::framework::plan::CompiledPlan>,
    run_env: &[(String, String)],
    require_open: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    what: &str,
) -> Result<crate::custody::gate::JudgedLaunch> {
    let mut inputs = inputs;
    add_cluster_settings(&mut inputs, launch_target)?;
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    let mut custody =
        crate::custody::gate::JudgedLaunch::judge(job_id, &job_dir, tenant, inputs, plan, run_env);
    custody.print_verdict();
    custody
        .require_open(require_open, what)
        .map_err(|refused| {
            crate::cli::exit::CliExit::coded(
                crate::cli::exit::ErrorCode::NotOpen,
                refused,
                None,
                None,
            )
        })?;
    custody
        .require_placeable(launch_target, what)
        .map_err(|e| anyhow!("{e}"))?;
    Ok(custody)
}

/// Add what a Slurm or Ray `launch_target` hands the cluster from this
/// process's settings to `inputs` (`Cluster`,
/// [`crate::config::launcher::cluster_launch_inputs`]), so the judge judges
/// it with the launch (docs/EXPORT_BOUNDARY.md §4.4). Nothing for another
/// target. `Err` for a Ray runtime environment that cannot be judged:
/// nothing of the launch is written.
fn add_cluster_settings(
    inputs: &mut crate::custody::LaunchInputs,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    if let Some(settings) = crate::config::launcher::cluster_launch_inputs(launch_target)
        .map_err(|e| anyhow!("--launcher {}: {e}", launch_target.as_str()))?
    {
        inputs.add_cluster(settings);
    }
    Ok(())
}

/// Record the custody of the judged launch `custody` of job `job_id`
/// ([`JudgedLaunch::record`](crate::custody::gate::JudgedLaunch::record)):
/// a launch [`judge_launch`] let through only because it was Open is
/// refused when it is no longer Open once recorded, a `--require-open` one
/// with exit 77.
pub(in crate::cli) fn record_custody(
    custody: &crate::custody::gate::JudgedLaunch,
    job_id: &str,
) -> Result<crate::custody::CustodyReceipt> {
    custody.record().map_err(|error| match error {
        crate::error::TrainError::NotOpen(refused) => crate::cli::exit::CliExit::coded(
            crate::cli::exit::ErrorCode::NotOpen,
            refused,
            None,
            None,
        ),
        other => anyhow::Error::new(other).context(format!("record the custody of {job_id}")),
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::cli) fn prepare_compiled_plan_launch(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    tenant_admission: std::sync::Arc<crate::broker::tenant_quota::TenantAdmission>,
    launch: super::launch_options::LaunchOptions,
) -> Result<PreparedRecipeLaunch> {
    use crate::framework::ExecCtx;
    let mut plan = plan;
    if let Some(needs) = &launch.default_needs {
        plan.apply_default_needs(needs);
    }

    refuse_unplaced_local_launch(name, launch_target)?;

    let admission_snapshot = tenant_admission.snapshot();
    // One scan: the plan's largest declared envelope feeds auto-tune, the
    // launch footprint, and the sync base below (ADR 0133).
    let declared = plan.max_declared_envelope();
    let admitted_workers = admitted_workers_for(
        name,
        plan.exec_view().recipe_args,
        declared.as_ref(),
        admission_snapshot,
    );
    let admitted_batch_size = admitted_workers.and_then(|workers| {
        admitted_batch_size_for(
            name,
            plan.exec_view().recipe_args,
            declared.as_ref(),
            workers,
            admission_snapshot,
        )
    });
    let warm = warm_context(plan.exec_view().recipe_args);
    let tuned = admitted_workers.map(|w| (w, admitted_batch_size));
    let footprint = footprint_or_floor(
        plan_footprint_declared(declared.as_ref(), name, tuned, warm),
        name,
    )?;

    let job_id = match &launch.preset_job_id {
        Some(job_id) => {
            check_preset_job_id(job_id)?;
            job_id.clone()
        }
        None => crate::jobs::new_job_id(),
    };
    let job_dir = crate::paths::jobs_dir()?.join(&job_id);
    if launch.preset_job_id.is_some() && job_dir.symlink_metadata().is_ok() {
        return Err(anyhow!(
            "job {job_id} already exists ({}); a preset job id names a new job",
            job_dir.display()
        ));
    }
    let mut ctx = launch
        .apply(ExecCtx::new(job_dir.clone()))
        .with_tenant(tenant.clone())
        .with_sync_io(sync_io);
    // EX-FND's launch seams: a control policy (under the NaN safety net), the
    // plan deadline, and the variables that say which run this is. The last
    // are set for every launch; a trial's own come only with its run facts.
    if let Some(slot) = &launch.control {
        ctx = ctx.with_control(with_nan_safety(slot.0.clone()));
    }
    if let Some(deadline) = launch.deadline {
        ctx = ctx.with_deadline(deadline);
    }
    let run_facts = launch.run_facts.clone().unwrap_or_default();
    ctx = ctx.with_run_env(run_facts.env(&job_id, &job_dir, run_facts.resume_attempt.unwrap_or(1)));
    if let Some(budget) = tenant_admission
        .executor_budget_gib(crate::broker::admission::DEFAULT_FLOOR_GIB)
        .map_err(|error| anyhow!("tenant admission: {error}"))?
    {
        ctx = ctx.with_memory_budget(budget);
    }
    ctx = ctx
        .with_launch_target(launch_target)
        .with_device_index(device_index);
    #[cfg(feature = "p2p")]
    if launch_target == crate::config::launcher::LaunchTarget::P2P {
        ctx = super::mesh_launch::attach(ctx)?;
    }
    let gpu_pool = crate::config::launcher::launcher_for(launch_target).capacity();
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
    if let Some(batch_size) = admitted_batch_size {
        ctx = ctx.with_admitted_batch_size(batch_size);
    }
    let plan_args = plan.exec_view().recipe_args.clone();
    let (plan, footprint) = configure_training_io_admission(
        &format!("recipe '{name}'"),
        plan,
        &mut ctx,
        &plan_args,
        admitted_workers,
        admitted_batch_size,
        footprint,
        admission_snapshot,
        launch_target,
    )?;
    ctx = ctx.with_bypass_cache(no_cache);
    if shared_cache && let Some(global) = crate::framework::CacheHandle::default_global_path() {
        let cache_handle = (*ctx.cache)
            .clone()
            .with_global(global)
            .with_tenant(&tenant);
        if let Some(global) = &cache_handle.global {
            std::fs::create_dir_all(global)
                .with_context(|| format!("create global cache dir {}", global.display()))?;
        }
        ctx.cache = std::sync::Arc::new(cache_handle);
    }
    // The launch, judged after its plan's last launch-time change (default
    // needs above, training-I/O admission) and before anything of it is
    // written: its verdict line is printed, and a `--require-open` launch
    // or a target that runs the whole plan elsewhere (slurm, ray, cloud)
    // that is not Open is refused here, before a job exists.
    let custody = judge_launch(
        &job_id,
        &tenant,
        plan_launch_inputs(&plan, marker.as_ref(), &launch, experiment.as_deref())?,
        Some(&plan),
        ctx.run_env(),
        launch.require_open,
        launch_target,
        &format!("'{name}'"),
    )?;
    // Every dispatch off the box (p2p, cloud, SSH hosts, a stage's own
    // put) obeys the job's custody as it is when asked, and the shared
    // cache tiers are partitioned by it (docs/EXPORT_BOUNDARY.md §10).
    let run = custody.run_custody();
    ctx = ctx.with_run_custody(run.clone());
    ctx.cache = std::sync::Arc::new((*ctx.cache).clone().with_custody(run));
    if let Some(remote) = remote_cache_for_launch(
        reg,
        &tenant,
        custody.class(),
        std::env::var_os(REMOTE_CACHE_ENV),
    )? {
        let cache_handle = (*ctx.cache).clone().with_remote_tier(remote);
        ctx.cache = std::sync::Arc::new(cache_handle);
    }
    #[cfg(feature = "cloud")]
    let cloud = if launch_target == crate::config::launcher::LaunchTarget::Cloud {
        let (with_cloud, cloud) = super::cloud::install_cloud_launch(
            reg,
            ctx,
            &job_dir,
            &tenant,
            custody.class(),
            &format!("'{name}'"),
        )?;
        ctx = with_cloud;
        Some(cloud)
    } else {
        None
    };
    #[cfg(not(feature = "cloud"))]
    let _ = reg;

    Ok(PreparedRecipeLaunch {
        name: name.to_string(),
        plan,
        marker,
        sweep_fp,
        footprint,
        tenant_admission,
        tenant,
        experiment,
        job_id,
        job_dir,
        ctx,
        device_index,
        #[cfg(feature = "cloud")]
        cloud,
        launch,
        custody,
    })
}

#[allow(clippy::too_many_arguments)]
pub(in crate::cli) async fn launch_compiled_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    launch: super::launch_options::LaunchOptions,
) -> Result<String> {
    let tenant_admission = std::sync::Arc::new(
        launch_tenant_admission(name, &plan, launch_target, &launch, tenant.clone()).await?,
    );
    let prepared = prepare_compiled_plan_launch(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        tenant_admission,
        launch,
    )?;
    // Boxed: the run's future holds the judged launch, and inline it
    // overflows a test thread's stack under the exp driver's nesting.
    Box::pin(prepared.execute()).await
}

/// The launch-wide tenant admission of a local launch, against one reading
/// of the box.
///
/// On the host queue, a class that does not gate `ram` (the default,
/// [`LaunchOptions::live_ram`](super::launch_options::LaunchOptions::live_ram))
/// is never held or refused because other jobs use RAM right now: the
/// launch-wide gates read the box as a whole. The recorded trace13 bakeoff
/// (2026-12-20) had p11 to p13 exit 1 with "effective RAM ceiling 0.000 GiB
/// (tenant 56.554 GiB, live 0.000 GiB)": they arrived while the jobs started
/// before them held the box (MemAvailable 1.5G, less the 6G floor).
///
/// A class that gates `ram` is held, within the launch's `--wait`, while the
/// box's free RAM is below the floor plus the plan's footprint (at least the
/// executor's 1 GiB quantum), and fails as not admitted (exit 75) when the
/// wait ends; the gates then admit against the reading that ended the hold,
/// not a second probe that could refuse what the hold just let through.
///
/// Without the host queue the launch keeps the old contract (no `--wait`; a
/// refusal is final), and a launch that does not run here is not this box's
/// to hold.
pub(in crate::cli) async fn launch_tenant_admission(
    name: &str,
    plan: &crate::framework::plan::CompiledPlan,
    launch_target: crate::config::launcher::LaunchTarget,
    launch: &super::launch_options::LaunchOptions,
    tenant: crate::tenant::Tenant,
) -> Result<crate::broker::tenant_quota::TenantAdmission> {
    use crate::broker::tenant_quota::{LiveRam, TenantAdmission, launch_snapshot};
    let live = launch.live_ram();
    let snapshot = if launch.gpu_via_ledger
        && live == LiveRam::Gate
        && launch_target == crate::config::launcher::LaunchTarget::Local
    {
        wait_for_launch_ram(name, plan, launch).await?
    } else {
        launch_snapshot()
    };
    TenantAdmission::prepare_from(tenant, live, snapshot)
        .map_err(|error| anyhow!("tenant admission: {error}"))
}

/// Hold until the box's free RAM covers the floor plus the plan's footprint,
/// within the launch's `--wait`, and return the reading that ended the hold.
async fn wait_for_launch_ram(
    name: &str,
    plan: &crate::framework::plan::CompiledPlan,
    launch: &super::launch_options::LaunchOptions,
) -> Result<crate::broker::ResourceSnapshot> {
    let declared = plan.max_declared_envelope();
    let warm = warm_context(plan.exec_view().recipe_args);
    let need_gib = footprint_or_floor(
        plan_footprint_declared(declared.as_ref(), name, None, warm),
        name,
    )?
    .ram_bytes as f64
        / crate::broker::GIB as f64;
    crate::broker::tenant_quota::wait_for_live_headroom_reading(
        need_gib,
        crate::broker::admission::DEFAULT_FLOOR_GIB,
        launch.admission_wait(),
        std::time::Duration::from_secs(5),
        crate::broker::tenant_quota::launch_snapshot,
    )
    .await
    .map_err(|held| {
        let (waited, hold) = *held;
        anyhow::Error::new(crate::framework::PlanError::NotAdmitted {
            node_idx: 0,
            stage: "launch.ram".to_string(),
            waited,
            holds: vec![hold],
        })
    })
}
