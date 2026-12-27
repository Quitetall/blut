// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Speculative/private preparation and the pipeline parent runner.

use super::*;

/// Execute one optimizer-authorized target against a job-private scratch
/// environment. The canonical status hub, cache, stage directory, retry hook,
/// and lineage surfaces are intentionally absent. The caller owns the already
/// acquired all-or-none admission lease and decides whether to publish or drop
/// the returned value after its condition resolves.
pub(super) async fn prepare_speculative(
    task: NodeTask,
    canonical_env: Arc<NodeEnv>,
    cancel: CancellationToken,
    lease: AdmissionLease,
    scratch_root: PathBuf,
) -> Result<SpeculativePrepared, NodeFailure> {
    prepare_private(
        task,
        canonical_env,
        cancel,
        Arc::new(lease),
        scratch_root,
        None,
    )
    .await
}

pub(super) async fn prepare_private(
    mut task: NodeTask,
    canonical_env: Arc<NodeEnv>,
    cancel: CancellationToken,
    pre_acquired_admission: Arc<AdmissionLease>,
    scratch_root: PathBuf,
    training_io_override: Option<ResolvedTrainingIoNode>,
) -> Result<SpeculativePrepared, NodeFailure> {
    let node_id = task.node_id;
    let node_idx = task.node_idx;
    let stage = task.stage.clone();
    let stage_name = stage.name().to_string();
    let input_hash = task.input_hash;
    let input_content_ids = task.input_content_ids.clone();
    let canon_args = task.canon_args.clone();
    let training_io = training_io_override.or_else(|| canonical_env.training_io_node(node_id));
    let training_io_profile = training_io
        .as_ref()
        .map(|selected| selected.profile.clone());
    let scratch_stage_dir = scratch_root
        .join("stages")
        .join(format!("{node_idx}-{stage_name}"));

    // Arm cleanup before the first filesystem mutation so a partial mkdir also
    // has an owner if setup fails.
    let scratch = SpeculationScratch(scratch_root.clone());
    if let Err(source) = scratch.reset() {
        if let Err(cleanup_source) = scratch.cleanup() {
            return Err(NodeFailure::SpeculationCleanup {
                path: scratch_root,
                source: cleanup_source,
            });
        }
        return Err(NodeFailure::Stage {
            idx: node_idx,
            stage: stage_name.clone(),
            source: StageError::Io {
                path: scratch_root,
                source,
            },
        });
    }

    // One private attempt only. If it fails, normal selection owns the stage's
    // configured retries and retry hook.
    task.retry = crate::framework::retry::RetryPolicy::NONE;
    task.prepared_cache_hit = None;

    let (status, mut lifecycle_rx) = StatusHub::new();
    let mut live_rx = status.subscribe();
    let mut training_io_profiles = canonical_env.training_io_snapshot();
    if let Some(selected) = training_io.clone() {
        training_io_profiles.insert(node_id, selected);
    }
    let private_env = Arc::new(NodeEnv {
        checkpoint_root: None,
        invocation: canonical_env.invocation.clone(),
        started_at: canonical_env.started_at,
        job_dir: scratch_root.clone(),
        cache: Arc::new(CacheHandle::job_local(scratch_root.join("_cache"))),
        tenant: canonical_env.tenant.clone(),
        custody: canonical_env.custody.clone(),
        status,
        cancel,
        resources: canonical_env.resources.clone(),
        gpu: canonical_env.gpu.clone(),
        memory: canonical_env.memory.clone(),
        memory_budget_gib: canonical_env.memory_budget_gib,
        launch_target: crate::config::launcher::LaunchTarget::Local,
        device_index: canonical_env.device_index,
        fb_warm: canonical_env.fb_warm,
        admitted_workers: canonical_env.admitted_workers,
        admitted_batch_size: canonical_env.admitted_batch_size,
        training_io_profiles: std::sync::RwLock::new(training_io_profiles),
        training_io_resolver: canonical_env.training_io_resolver.clone(),
        bypass_cache: true,
        recipe_name: canonical_env.recipe_name.clone(),
        on_retry: None,
        deadline: canonical_env.deadline,
        diverged: Arc::new(std::sync::Mutex::new(HashMap::new())),
        #[cfg(feature = "p2p")]
        dispatch_policy: None,
        #[cfg(feature = "p2p")]
        execution_adapter: None,
        job_id: canonical_env.job_id.clone(),
        host_admission: canonical_env.host_admission.clone(),
        class: canonical_env.class,
        admission_wait: canonical_env.admission_wait,
        node_slice: canonical_env.node_slice.clone(),
        remote: canonical_env.remote.clone(),
        admission_notify: canonical_env.admission_notify.clone(),
        run_env: canonical_env.run_env.clone(),
        ticket_meta: canonical_env.ticket_meta.clone(),
        node_class_settings: canonical_env.node_class_settings.clone(),
        node_ram_ceiling: canonical_env.node_ram_ceiling,
        node_cpu_admission: canonical_env.node_cpu_admission,
        plan_facts: canonical_env.plan_facts.clone(),
    });
    let started = Instant::now();
    // Keep the explicit scratch owner outside the unwind boundary. If plugin
    // code panics, cleanup must still be checked while that owner is alive;
    // relying on Drop here would turn an undeletable private tree into a log
    // while the ordinary plan continued successfully.
    let run_result = std::panic::AssertUnwindSafe(run_node_with_admission(
        task,
        private_env,
        None,
        Some(pre_acquired_admission),
        false,
        None,
    ))
    .catch_unwind()
    .await;
    let outcome = match run_result {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(failure)) => {
            if let Err(source) = scratch.cleanup() {
                return Err(NodeFailure::SpeculationCleanup {
                    path: scratch_root,
                    source,
                });
            }
            return Err(failure);
        }
        Err(_) => {
            if let Err(source) = scratch.cleanup() {
                return Err(NodeFailure::SpeculationCleanup {
                    path: scratch_root,
                    source,
                });
            }
            return Err(NodeFailure::Other(format!(
                "speculative node task panicked for target {node_id}"
            )));
        }
    };

    let mut elapsed = started.elapsed();
    while let Ok(event) = lifecycle_rx.try_recv() {
        if let StageEvent::StageEnd {
            elapsed: stage_elapsed,
            ..
        } = event
        {
            elapsed = stage_elapsed;
        }
    }
    let pre_step_lifecycle_count = 1 + usize::from(training_io_profile.is_some());
    let buffered_steps = drain_speculative_steps(&mut live_rx, pre_step_lifecycle_count);

    Ok(SpeculativePrepared {
        _scratch: scratch,
        scratch_stage_dir,
        node_id,
        node_idx,
        stage,
        stage_name,
        input_hash,
        input_content_ids,
        canon_args,
        // The key the private run ran under, salted by its reads as the
        // node's own run salts it: the speculative output is published and
        // rolled back under it, never under the key the node was planned
        // with (docs/EXPORT_BOUNDARY.md §10).
        key: outcome.key,
        output: outcome.output,
        elapsed,
        training_io_profile,
        buffered_steps,
    })
}

pub(super) fn discard_pipeline_prepared(
    prepared: &mut Vec<SpilledPipelinePrepared>,
) -> Result<(), NodeFailure> {
    let mut first_failure = None;
    for child in prepared.drain(..) {
        if let Err(failure) = child.discard()
            && first_failure.is_none()
        {
            first_failure = Some(failure);
        }
    }
    first_failure.map_or(Ok(()), Err)
}

/// Only corruption/read failures may conservatively fall back to ordinary
/// execution. An undeletable private subtree is an integrity failure and must
/// remain visible even though the pipeline optimization itself is optional.
pub(super) fn allow_pipeline_load_fallback(failure: NodeFailure) -> Result<(), NodeFailure> {
    match failure {
        failure @ NodeFailure::SpeculationCleanup { .. } => Err(failure),
        _ => Ok(()),
    }
}

/// Run one manifest-certified map producer while consuming its semantic item
/// lane with one private worker. The combined parent + one-child admission is
/// already held, so a capacity-one channel cannot deadlock behind a resource
/// the producer itself owns. Nothing from a child becomes canonical until the
/// producer's final `ListOf` validates the entire manifest and emitted order.
pub(super) async fn run_pipeline_parent(
    task: NodeTask,
    env: Arc<NodeEnv>,
    mut launch: PipelineLaunch,
    deadline: Option<Instant>,
    plan_started: Instant,
) -> Result<PipelineRunResult, NodeFailure> {
    let parent_id = task.node_id;
    let parent_cancel = task.node_cancel.current();
    let admission = launch.admission.clone();
    let env_for_parent = env.clone();
    let mut parent_future = Box::pin(run_node_with_admission(
        task,
        env_for_parent,
        None,
        Some(admission),
        false,
        None,
    ));
    let mut parent_result: Option<Result<NodeOutcome, NodeFailure>> = None;
    let mut prepared = Vec::with_capacity(launch.children.len());
    let mut emitted_count = 0usize;
    let mut valid = true;
    let mut fatal_failure = None;

    loop {
        let emission = if parent_result.is_some() {
            launch.receiver.recv().await
        } else {
            tokio::select! {
                biased;
                emission = launch.receiver.recv() => emission,
                result = &mut parent_future => {
                    parent_result = Some(result);
                    continue;
                }
            }
        };
        let Some(emission) = emission else {
            break;
        };
        let index = emitted_count;
        emitted_count += 1;
        if fatal_failure.is_some() || !valid || parent_result.as_ref().is_some_and(Result::is_err) {
            drop(emission);
            continue;
        }
        let expected_hash = launch.manifest.element_hashes.get(index).copied();
        if emission.index != index
            || expected_hash != Some(emission.content_hash)
            || index >= launch.children.len()
        {
            valid = false;
            if let Err(failure) = discard_pipeline_prepared(&mut prepared) {
                fatal_failure = Some(failure);
                env.cancel.cancel();
                parent_cancel.cancel();
            }
            drop(emission);
            continue;
        }
        let child = &launch.children[index];
        if let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel) {
            discard_pipeline_prepared(&mut prepared)?;
            return Err(NodeFailure::Plan(error));
        }
        let cache_cold = env.bypass_cache
            || matches!(
                cache_presence_probe_off_thread(env.cache.clone(), child.key).await,
                Ok(Ok(false))
            );
        if let Some(error) = plan_stop_error(deadline, plan_started, &env.cancel) {
            discard_pipeline_prepared(&mut prepared)?;
            return Err(NodeFailure::Plan(error));
        }
        if !cache_cold {
            valid = false;
            if let Err(failure) = discard_pipeline_prepared(&mut prepared) {
                fatal_failure = Some(failure);
                env.cancel.cancel();
                parent_cancel.cancel();
            }
            drop(emission);
            continue;
        }
        let child_cancel = env.cancel.child_token();
        let retry = child.node.retry.unwrap_or_else(|| child.node.stage.retry());
        let timeout = child
            .node
            .timeout
            .unwrap_or_else(|| child.node.stage.timeout());
        let input_content_id = unpersisted_content_id(
            child.node.stage.as_ref(),
            &emission.artifact,
            ArtifactRole::Input,
            child.input_logical,
        );
        let child_task = NodeTask {
            node_id: child.node.id,
            node_idx: child.node_idx,
            stage: child.node.stage.clone(),
            args: child.node.args.clone(),
            canon_args: child.node.canon_args.clone(),
            input: emission.artifact.clone(),
            input_content_ids: vec![input_content_id],
            input_hash: child.input_logical,
            key: child.key,
            prepared_cache_hit: None,
            retry,
            timeout,
            node_cancel: KillSlot::new(child_cancel.clone()),
            pipeline_emitter: None,
            control: child.node.control.clone(),
            partition: child.node.partition.clone(),
            seed: child.node.seed,
        };
        let scratch_root = env.job_dir.join(".pipeline").join(format!(
            "{parent_id}-{index}-{}",
            SPECULATION_NONCE.fetch_add(1, AtomicOrdering::Relaxed)
        ));
        let scratch_cleanup_root = scratch_root.clone();
        let child_training_io = launch
            .profiles
            .iter()
            .find(|(node_id, _)| *node_id == child.node.id)
            .map(|(_, selected)| selected.clone());
        let mut child_future = Box::pin(prepare_private(
            child_task,
            env.clone(),
            child_cancel.clone(),
            launch.admission.clone(),
            scratch_root,
            child_training_io,
        ));
        let child_result = loop {
            if parent_result.as_ref().is_some_and(Result::is_err) {
                child_cancel.cancel();
                drop(child_future);
                break match SpeculationScratch::cleanup_path(&scratch_cleanup_root) {
                    Ok(()) => Err(NodeFailure::Cancelled),
                    Err(source) => Err(NodeFailure::SpeculationCleanup {
                        path: scratch_cleanup_root,
                        source,
                    }),
                };
            }
            if parent_result.is_some() {
                break child_future.await;
            }
            tokio::select! {
                result = &mut child_future => break result,
                result = &mut parent_future => {
                    if result.is_err() {
                        child_cancel.cancel();
                    }
                    parent_result = Some(result);
                }
                _ = env.cancel.cancelled() => {
                    child_cancel.cancel();
                    drop(child_future);
                    SpeculationScratch::cleanup_path(&scratch_cleanup_root).map_err(|source| {
                        NodeFailure::SpeculationCleanup {
                            path: scratch_cleanup_root.clone(),
                            source,
                        }
                    })?;
                    discard_pipeline_prepared(&mut prepared)?;
                    return Err(NodeFailure::Plan(
                        plan_stop_error(deadline, plan_started, &env.cancel)
                            .unwrap_or(PlanError::Cancelled),
                    ));
                }
            }
        };
        match child_result {
            Ok(child_prepared) => {
                match SpilledPipelinePrepared::spill(
                    child_prepared,
                    &emission.artifact,
                    launch.max_item_bytes,
                ) {
                    Ok(spilled) => prepared.push(spilled),
                    Err(failure @ NodeFailure::SpeculationCleanup { .. }) => {
                        fatal_failure = Some(failure);
                        env.cancel.cancel();
                        parent_cancel.cancel();
                    }
                    Err(_) => {
                        valid = false;
                        if let Err(failure) = discard_pipeline_prepared(&mut prepared) {
                            fatal_failure = Some(failure);
                            env.cancel.cancel();
                            parent_cancel.cancel();
                        }
                    }
                }
            }
            Err(failure @ NodeFailure::SpeculationCleanup { .. }) => {
                fatal_failure = Some(failure);
                env.cancel.cancel();
                parent_cancel.cancel();
            }
            Err(_) => {
                valid = false;
                if let Err(failure) = discard_pipeline_prepared(&mut prepared) {
                    fatal_failure = Some(failure);
                    env.cancel.cancel();
                    parent_cancel.cancel();
                }
            }
        }
        drop(emission);
    }

    let parent_result = match parent_result {
        Some(result) => result,
        None => parent_future.await,
    };
    if let Some(failure) = fatal_failure {
        discard_pipeline_prepared(&mut prepared)?;
        return Err(failure);
    }
    let parent = match parent_result {
        Ok(parent) => parent,
        Err(failure) => {
            discard_pipeline_prepared(&mut prepared)?;
            return Err(failure);
        }
    };
    let elements = match crate::framework::artifact::decode_list_children(parent.output.clone()) {
        Ok(elements) => elements,
        Err(error) => {
            discard_pipeline_prepared(&mut prepared)?;
            return Err(NodeFailure::Other(format!(
                "map over node {parent_id}: parent output is not a valid list: {error}"
            )));
        }
    };
    valid &= !parent.cache_hit
        && parent.logical == launch.predicted_parent_logical
        && emitted_count == launch.manifest.element_hashes.len()
        && elements.len() == launch.manifest.element_hashes.len()
        && prepared.len() == elements.len();
    if valid {
        for (child, expected) in prepared.iter().zip(&elements) {
            match child.input_matches(
                expected,
                launch.producer_stage.as_ref(),
                &launch.producer_tmp_stage_dir,
                &launch.producer_final_stage_dir,
            ) {
                Ok(true) => {}
                Ok(false) | Err(NodeFailure::Other(_)) => {
                    valid = false;
                    break;
                }
                Err(failure) => {
                    discard_pipeline_prepared(&mut prepared)?;
                    return Err(failure);
                }
            }
        }
    }
    if !valid {
        discard_pipeline_prepared(&mut prepared)?;
    }
    Ok(PipelineRunResult {
        _admission: launch.admission,
        parent,
        elements,
        children: launch.children,
        profiles: launch.profiles,
        prepared: valid.then_some(prepared),
        spawn_capacity: launch.spawn_capacity,
    })
}
