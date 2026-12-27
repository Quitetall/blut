// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Plan entry point: prelude, status/track writers and `execute_plan`.

use super::*;

/// A process-unique id for one plan execution.
pub(super) fn new_invocation_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{nanos:x}", std::process::id())
}

/// Shared coordinator setup: validate and persist every fallible static input,
/// then spawn the status writer and seed the initial outputs. CONSUMES `ctx`, MOVING the
/// `StatusHub` into the one `NodeEnv` — when the last `Arc<NodeEnv>`
/// drops, the hub (and its lifecycle Sender) drop, the writer's
/// lifecycle channel closes, and the writer exits. The lossless
/// lifecycle receiver is handed to the writer here.
pub(super) struct Prelude {
    pub(super) writer_handle: tokio::task::JoinHandle<std::io::Result<()>>,
    pub(super) env: Arc<NodeEnv>,
    pub(super) outputs: HashMap<NodeId, ErasedArtifact>,
    pub(super) logical_outputs: HashMap<NodeId, ContentHash>,
    pub(super) content_outputs: HashMap<NodeId, ArtifactContentId>,
}

pub(super) fn prelude(mut ctx: ExecCtx, plan: &CompiledPlan) -> Result<Prelude, PlanError> {
    debug_assert!(
        !ctx.resources.is_empty(),
        "ExecCtx must declare resource semaphores"
    );
    std::fs::create_dir_all(&ctx.job_dir)?;
    let view = plan.exec_view();
    let args_path = ctx.job_dir.join("args.json");
    let args_body = serde_json::to_vec_pretty(view.recipe_args)
        .map_err(|e| PlanError::Other(format!("serialize args: {e}")))?;
    std::fs::write(&args_path, args_body)?;

    let mut outputs: HashMap<NodeId, ErasedArtifact> = HashMap::new();
    let mut logical_outputs: HashMap<NodeId, ContentHash> = HashMap::new();
    let content_outputs: HashMap<NodeId, ArtifactContentId> = HashMap::new();
    for (id, art) in view.initial {
        let lh = content_hash_from_erased(art);
        outputs.insert(*id, art.clone());
        logical_outputs.insert(*id, lh);
    }

    let training_io_resolver = ctx.training_io_resolver.take().ok_or_else(|| {
        PlanError::Other("prepared execution is missing its training I/O resolver witness".into())
    })?;
    let mut training_io_node_hints = std::mem::take(&mut ctx.training_io_node_hints);
    let mut training_io_profiles = HashMap::with_capacity(ctx.training_io_profiles.len());
    for (node_id, profile) in std::mem::take(&mut ctx.training_io_profiles) {
        let hints = training_io_node_hints.remove(&node_id).ok_or_else(|| {
            PlanError::Other(format!(
                "training I/O profile for node {node_id} is missing its resolved launch hints"
            ))
        })?;
        training_io_profiles.insert(node_id, ResolvedTrainingIoNode { profile, hints });
    }
    if let Some(node_id) = training_io_node_hints.keys().next() {
        return Err(PlanError::Other(format!(
            "training I/O launch hints for node {node_id} have no resolved profile"
        )));
    }

    // Only after every fallible setup step above succeeds do we hand the
    // lifecycle receiver to a spawned writer. An args/provenance failure can
    // therefore never detach a writer whose eventual error no caller awaits.
    let lifecycle_rx = ctx
        .lifecycle_rx
        .take()
        .ok_or_else(|| PlanError::Other("ExecCtx.lifecycle_rx already consumed".into()))?;
    #[cfg(test)]
    let writer_handle = if let Some(kind) = ctx.status_writer_failure.take() {
        if let Some(started) = ctx.status_writer_started.take() {
            started.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        tokio::spawn(async move {
            let mut lifecycle_rx = lifecycle_rx;
            while lifecycle_rx.recv().await.is_some() {}
            Err(std::io::Error::new(
                kind,
                "injected lifecycle persistence failure",
            ))
        })
    } else {
        spawn_status_writer_checked(&ctx.status, lifecycle_rx, &ctx.job_dir)?
    };
    #[cfg(not(test))]
    let writer_handle = spawn_status_writer_checked(&ctx.status, lifecycle_rx, &ctx.job_dir)?;
    // EX-track-store: the job's track writer, beside the status writer and
    // finished with it. It creates nothing until a node prints a track line.
    start_track_writer(&ctx, plan);

    // MOVE ctx's fields into env — the hub Arc lives only here now.
    let checkpoint_root = Some(
        ctx.checkpoint_root
            .clone()
            .unwrap_or_else(|| crate::framework::stage_checkpoint::checkpoints_root(&ctx.job_dir)),
    );
    let job_id = ctx
        .job_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Once per plan; only a host queue reads them, and without one no
    // broker config is read.
    let plan_facts = if ctx.host_admission.is_some() {
        let cfg = crate::config::broker::load().unwrap_or_default();
        crate::broker::sched::plan_facts(plan, &crate::broker::estimate::DiskHistory::new(), &cfg)
    } else {
        Vec::new()
    };
    let custody = plan_custody(&ctx);
    // A tightening the job's log cannot record cancels the run
    // (docs/EXPORT_BOUNDARY.md §4.2).
    if let Some(run) = custody.run() {
        run.bind_cancel(ctx.cancel.clone());
    }
    let env = Arc::new(NodeEnv {
        checkpoint_root,
        invocation: new_invocation_id(),
        started_at: Instant::now(),
        job_dir: ctx.job_dir,
        cache: ctx.cache,
        tenant: ctx.tenant,
        custody,
        status: ctx.status,
        cancel: ctx.cancel,
        resources: ctx.resources,
        gpu: ctx.gpu,
        memory: ctx.memory,
        memory_budget_gib: ctx.memory_budget_gib,
        launch_target: ctx.launch_target,
        device_index: ctx.device_index,
        fb_warm: ctx.fb_warm,
        admitted_workers: ctx.admitted_workers,
        admitted_batch_size: ctx.admitted_batch_size,
        training_io_profiles: std::sync::RwLock::new(training_io_profiles),
        training_io_resolver,
        bypass_cache: ctx.bypass_cache,
        recipe_name: plan.name().to_string(),
        on_retry: ctx.on_retry,
        deadline: ctx.deadline,
        diverged: Arc::new(std::sync::Mutex::new(HashMap::new())),
        #[cfg(feature = "p2p")]
        dispatch_policy: ctx.dispatch_policy,
        #[cfg(feature = "p2p")]
        execution_adapter: ctx.execution_adapter,
        job_id,
        host_admission: ctx.host_admission,
        class: ctx.class,
        admission_wait: ctx.admission_wait,
        node_slice: ctx.node_slice,
        remote: ctx.remote,
        admission_notify: Arc::new(tokio::sync::Notify::new()),
        run_env: ctx.run_env,
        ticket_meta: ctx.ticket_meta,
        node_class_settings: ctx.node_class_settings,
        node_ram_ceiling: ctx.node_ram_ceiling,
        node_cpu_admission: ctx.node_cpu_admission,
        plan_facts: Arc::new(plan_facts),
    });

    Ok(Prelude {
        writer_handle,
        env,
        outputs,
        logical_outputs,
        content_outputs,
    })
}

/// Drop the (sole) `NodeEnv` Arc so the status channel closes, then
/// await the writer to flush the tail events. The caller MUST have
/// dropped every other `Arc<NodeEnv>` first (the parallel JoinSet must
/// be fully drained), or this hangs.
pub(super) async fn finish_writer(
    env: Arc<NodeEnv>,
    writer_handle: tokio::task::JoinHandle<std::io::Result<()>>,
) -> Result<(), PlanError> {
    let job_dir = env.job_dir.clone();
    drop(env);
    // EX-track-store: flush the job's track files before anyone reads them.
    let _ =
        tokio::task::spawn_blocking(move || crate::framework::track::finish_job(&job_dir)).await;
    await_status_writer(writer_handle).await
}

/// Start the track writer of the job `ctx` runs (EX-track-store), with one
/// `engine` params record per node of `plan`, by topo position.
pub(super) fn start_track_writer(ctx: &ExecCtx, plan: &CompiledPlan) {
    let view = plan.exec_view();
    let order = plan.topo_order().unwrap_or_default();
    let nodes = order.iter().enumerate().filter_map(|(idx, id)| {
        let node = view.nodes.iter().find(|node| node.id == *id)?;
        Some((u32::try_from(idx).ok()?, node.stage.name(), &node.args))
    });
    let params = crate::framework::track::engine_params(plan.name(), ctx.class.as_str(), nodes);
    crate::framework::track::start_job(&ctx.job_dir, &ctx.run_env, params);
}

pub(super) async fn finish_writer_after_error(
    env: Arc<NodeEnv>,
    writer_handle: tokio::task::JoinHandle<std::io::Result<()>>,
    primary: PlanError,
) -> PlanError {
    match finish_writer(env, writer_handle).await {
        Ok(()) => primary,
        Err(status_error) => PlanError::Other(format!("{primary}; additionally, {status_error}")),
    }
}

pub(super) async fn await_status_writer(
    writer_handle: tokio::task::JoinHandle<std::io::Result<()>>,
) -> Result<(), PlanError> {
    match writer_handle.await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(PlanError::Other(format!(
            "status lifecycle persistence failed: {error}"
        ))),
        Err(error) => Err(PlanError::Other(format!(
            "status lifecycle writer task failed: {error}"
        ))),
    }
}

/// Dispatch a plan to the configured executor. Default is
/// [`SequentialExecutor`] (the debugging-friendly, burn-in-stable
/// path); set `BLUT_EXECUTOR=parallel` to opt into [`ParallelExecutor`].
/// One seam so the CLI/TUI launch sites don't each branch on the env.
pub async fn execute_plan(plan: CompiledPlan, mut ctx: ExecCtx) -> Result<PlanResult, PlanError> {
    let plan = if ctx.prepared_execution.is_some() {
        plan
    } else {
        prepare_plan_for_execution(plan, &mut ctx)?
    };
    execute_prepared_plan(plan, ctx).await
}

/// A placement this executor cannot honour must not run here instead. A k8s
/// run is a whole plan submitted to blut-operator, never executed in-process;
/// p2p and cloud place stages only through an installed [`ExecutionAdapter`]
/// (`ExecCtx::with_execution_adapter`). Without one every stage ran on this
/// machine while the job recorded the remote placement, which is what `recipe
/// run --launcher p2p` did. A target that runs the whole plan off this
/// machine (slurm, ray, cloud) is refused when the tenant or launch custody
/// keeps it here ([`crate::custody::gate::require_placeable`]); a run
/// without a recorded custody is Restricted (O8). The CLI refuses these
/// targets earlier; this is the backstop for every path into the executor,
/// library callers included.
pub(super) fn refuse_unplaced_target(ctx: &ExecCtx) -> Result<(), PlanError> {
    use crate::config::launcher::LaunchTarget;
    match ctx.launch_target {
        LaunchTarget::K8s => Err(PlanError::Other(
            crate::config::k8s_cluster::refuse_surface("a plan executed in-process").to_string(),
        )),
        LaunchTarget::P2P | LaunchTarget::Cloud if !has_execution_adapter(ctx) => {
            crate::config::launcher::check_launcher_placeable(
                ctx.launch_target,
                "a plan executed without an execution adapter",
            )
            .map_err(|error| PlanError::Other(error.to_string()))
        }
        LaunchTarget::P2P if !p2p_adapter_places_on_peers(ctx) => Err(PlanError::Other(
            "--launcher p2p needs a peer-to-peer execution adapter; the installed adapter \
             places stages elsewhere. Nothing ran"
                .into(),
        )),
        _ => Ok(()),
    }?;
    if ctx.launch_target.runs_plan_off_box() {
        let custody = plan_custody(ctx).class();
        crate::custody::gate::require_placeable(
            &ctx.tenant,
            custody,
            ctx.launch_target,
            "this plan",
        )
        .map_err(|error| PlanError::Other(error.to_string()))?;
    }
    Ok(())
}

#[cfg(feature = "p2p")]
pub(super) fn has_execution_adapter(ctx: &ExecCtx) -> bool {
    ctx.execution_adapter.is_some()
}

#[cfg(feature = "p2p")]
pub(super) fn p2p_adapter_places_on_peers(ctx: &ExecCtx) -> bool {
    ctx.execution_adapter
        .as_ref()
        .is_some_and(|adapter| adapter.mode() == crate::framework::execution::ExecutionMode::P2p)
}

#[cfg(not(feature = "p2p"))]
pub(super) fn p2p_adapter_places_on_peers(_ctx: &ExecCtx) -> bool {
    false
}

#[cfg(not(feature = "p2p"))]
pub(super) fn has_execution_adapter(_ctx: &ExecCtx) -> bool {
    false
}

pub(super) async fn execute_prepared_plan(
    plan: CompiledPlan,
    ctx: ExecCtx,
) -> Result<PlanResult, PlanError> {
    refuse_unplaced_target(&ctx)?;
    let mode = ctx
        .prepared_execution
        .as_ref()
        .map(|prepared| prepared.mode)
        .ok_or_else(|| {
            PlanError::Other("executor received a plan without a preparation witness".into())
        })?;
    match mode {
        PreparedExecutorMode::Sequential => SequentialExecutor::execute_prepared(plan, ctx).await,
        PreparedExecutorMode::Parallel => ParallelExecutor::execute_prepared(plan, ctx).await,
    }
}
