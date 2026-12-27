// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `run_node`: the shared per-stage core both executors drive (FW-2
//! atomicity lives here).

use super::*;

pub(super) async fn run_node(
    task: NodeTask,
    env: Arc<NodeEnv>,
) -> Result<NodeOutcome, NodeFailure> {
    run_node_with_admission(task, env, None, None, false, None).await
}

pub(super) async fn run_node_with_admission(
    mut task: NodeTask,
    env: Arc<NodeEnv>,
    mut shared_admission: Option<&mut FusionAdmission>,
    pre_acquired_admission: Option<Arc<AdmissionLease>>,
    allow_in_process_handoff: bool,
    mut in_process_input: Option<InProcessArtifact>,
) -> Result<NodeOutcome, NodeFailure> {
    let idx = task.node_idx;
    let stage_name = task.stage.name().to_string();
    let stages_root = env.job_dir.join("stages");
    let final_stage_dir = stages_root.join(format!("{idx}-{stage_name}"));

    // ── Cache extras (general runner, #143) ─────────────────────────
    // A stage that resolves cache extras reports identity outside its args
    // (input digests, env digests, toolchain) before the lookup; they are
    // folded into canon_args and the key. The coordinator's in-flight dedup
    // still uses the pre-extras key from build_task: that only serialises two
    // such nodes, never merges them, because each looks up its own
    // post-extras key here. They are resolved again after admission and once
    // the program has ended (#179, `KeyedExtras`). Everything #179 adds is
    // boxed or out of line: this future is held, and copied, by every frame
    // above it, and the p2p test build runs close to a 2 MiB thread stack.
    //
    // ── Node-start gate (docs/EXPORT_BOUNDARY.md §4.2, §10) ──────────
    // Under Open custody the node's args are judged as they are now (a
    // leaf the optimizer or admission rewrote is recorded as a delta) and
    // its reads judged again; anything not Open tightens the job. While it
    // stays Open, its key also covers the digest of its resolved reads, so
    // one argument text resolved in two folders never shares an entry. The
    // gate runs again just before each attempt starts (below), and the
    // key follows what it finds then.
    let mut reads_salt = gate_node(&task, &env)?;
    let mut keyed_extras: Option<Box<KeyedExtras>> = None;
    if task.stage.resolves_cache_extras() {
        task.prepared_cache_hit = None;
        let extras = Box::pin(resolve_cache_extras(&task))
            .await
            .map_err(NodeFailure::Other)?;
        let mut keyed = KeyedExtras::new(&task);
        keyed.key(&mut task, extras);
        keyed_extras = Some(Box::new(keyed));
    }
    // The key before its reads salt: a salt the gate finds again re-salts
    // it.
    let mut unsalted_key = task.key;
    if let Some(salt) = &reads_salt {
        task.prepared_cache_hit = None;
        task.key = crate::framework::cache::salted_with_reads(unsalted_key, salt);
    }
    let mut cache_disabled = cache_disabled_for(&task);
    // Named after the first key; a key taken after admission keeps it.
    let tmp_stage_dir = stages_root.join(format!(".tmp-{idx}-{stage_name}-{}", task.key.to_hex()));

    // ── Cache lookup ────────────────────────────────────────────────
    // INC D (S4): `bypass_cache` forces a recompute — skip the READ so the
    // stage always runs even with a warm entry. The fresh result is still
    // inserted into the cache below the run path, so later runs hit again.
    let cache_hit: Option<Arc<CacheHit>> = if env.bypass_cache || cache_disabled {
        None
    } else if let Some(hit) = task.prepared_cache_hit.take() {
        Some(hit)
    } else {
        Box::pin(lookup_cache_hit(&task, &env, &final_stage_dir)).await?
    };
    if let Some(hit) = cache_hit
        && let Some(outcome) = Box::pin(serve_cache_hit(&task, &env, hit, &final_stage_dir)).await
    {
        return Ok(outcome);
    }

    // ── Miss → run ──────────────────────────────────────────────────
    let training_io = env.training_io_node(task.node_id);
    if let Some(profile) = training_io.as_ref().map(|selected| &selected.profile) {
        env.status.emit(StageEvent::StageIoConfigured {
            node_idx: idx,
            stage_name: stage_name.clone(),
            profile: profile.clone(),
        });
    }
    env.status.emit(StageEvent::StageBegin {
        node_idx: idx,
        stage_name: stage_name.clone(),
        input_hash: task.input_hash,
        input_content_ids: task.input_content_ids.clone(),
    });

    // FW-2: the stage runs against a private `.tmp-<key>` dir; on Ok we
    // atomically rename it to the final name and ONLY THEN insert the
    // cache entry (the sole resume oracle). No promote ⇒ no cache ⇒
    // re-run. Tmp name is key-scoped so two positions of the same stage
    // (or a re-run with different args) never collide. The attempt loop
    // (D1) recreates the tmp dir + reacquires permits per attempt, so
    // FW-2 holds for EACH attempt; the cache insert is still strictly
    // post-promote (below the loop, on success).
    let fused_handoff = allow_in_process_handoff && task.stage.supports_in_process_handoff();
    let mut attempt = 0u32;
    // Attempts a participation profile preempted (PT-GPU): they gave their
    // GPU back on request and do not count against `max_attempts`.
    let mut preemptions = 0u32;
    #[cfg(feature = "p2p")]
    let mut remote_enabled = true;
    // Mid-stage checkpoint slot (CONTRACT.md §8). The lease is taken by the
    // first local attempt and held across retries until the node finishes,
    // so no other BLUT process can drive this slot in between.
    let wants_slot = env.checkpoint_root.is_some() && task.stage.checkpoint_slot_erased(&task.args);
    let mut slot_lease: Option<crate::framework::stage_checkpoint::SlotLease> = None;
    // Whether the node was placed again because its job's custody
    // tightened while it waited to start off this machine (below).
    let mut replaced_for_custody = false;
    let (stage_output, run_elapsed, returned_content_id, local_attempt) = loop {
        attempt += 1;
        if env
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: "plan deadline exceeded before stage attempt".into(),
                failure: None,
            });
            return Err(deadline_failure(&env));
        }
        // Backoff before a re-attempt — cancellable (a backing-off stage
        // must drop the GPU/permits, which it already has by here).
        if attempt > 1 {
            let backoff = task.retry.backoff_before(attempt);
            if !backoff.is_zero() {
                // Wake on EITHER a plan cancel or a targeted kill (the slot's
                // current token is a child of the plan token, so it fires on
                // both). Bind the token so it outlives the `.cancelled()` future.
                let cur = task.node_cancel.current();
                tokio::select! {
                    _ = tokio::time::sleep(backoff) => {}
                    _ = cur.cancelled() => {
                        let failure = cancel_failure(task.node_id, &task.node_cancel, &env.cancel);
                        env.status.emit(StageEvent::StageFailed {
                            node_idx: idx,
                            stage_name: stage_name.clone(),
                            error: cancel_message(&failure, "cancelled during retry backoff"),
                            failure: None,
                        });
                        return Err(failure);
                    }
                    _ = sleep_until_opt(env.deadline) => {
                        return Err(deadline_failure(&env));
                    }
                }
            }
        }
        if task.node_cancel.is_cancelled() {
            let failure = cancel_failure(task.node_id, &task.node_cancel, &env.cancel);
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: cancel_message(&failure, "cancelled before stage attempt"),
                failure: None,
            });
            return Err(failure);
        }

        // Clean tmp per attempt — each attempt starts from an empty dir.
        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
        if let Err(e) = std::fs::create_dir_all(&tmp_stage_dir) {
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source: StageError::Io {
                    path: tmp_stage_dir,
                    source: e,
                },
            });
        }

        // A child cancel token so a SOFT timeout (D2) can wind THIS stage
        // down cooperatively without touching the plan token / siblings;
        // a plan cancel still propagates (child tokens fire on parent).
        // Rooted at the kill slot's CURRENT token (#4 / S1), so a targeted /
        // divergence KILL fires it via that parent exactly as a plan cancel
        // would — the stage's own cancel handling is unchanged. After a
        // divergence retry the slot holds a FRESH (un-poisoned) token, so this
        // attempt starts clean yet stays killable by the coordinator.
        let stage_cancel = task.node_cancel.current().child_token();
        // ── Placement (#144, P144-route) ────────────────────────────
        // A node's `launch` says where it may run (crate::broker::placement):
        // `ssh:h1,h2` on the first of those hosts whose own admission takes
        // it, held here until one does; `auto` here when this host would
        // admit it now, else on the first host that would, else here; `p2p`
        // through the p2p execution adapter; `local` and no `launch` as
        // before. An SSH-placed node runs through `env.remote` and, like a p2p
        // node, takes no local admission lease.
        let mut ssh_run = match task.control.launch.as_ref() {
            Some(
                launch @ (blut_types::admission::NodeLaunch::Ssh { .. }
                | blut_types::admission::NodeLaunch::Auto),
            ) => {
                let pinned = if shared_admission.is_some()
                    || pre_acquired_admission.is_some()
                    || fused_handoff
                {
                    Some("it runs in a fused chain or with a lease admitted ahead of it")
                } else if !env.may_leave_box() {
                    Some(STAYS_FOR_CUSTODY)
                } else if env.training_io_node(task.node_id).is_some() {
                    Some("it uses this machine's admitted training I/O")
                } else if task.seed.is_some() {
                    Some(SEEDED_STAYS_LOCAL)
                } else {
                    None
                };
                let local = matches!(launch, blut_types::admission::NodeLaunch::Auto).then(|| {
                    let request = AdmissionRequest::for_task(&task, &env);
                    let host =
                        env.host_admission
                            .clone()
                            .zip(request.as_ref().ok().map(|request| {
                                env.host_query(idx, &stage_name, request, task.timeout.hard)
                            }));
                    let probe_env = env.clone();
                    crate::broker::placement::LocalAdmission::new(
                        Box::new(move || {
                            request.as_ref().is_ok_and(|request| {
                                try_in_process(
                                    request,
                                    &probe_env.resources,
                                    &probe_env.gpu,
                                    &probe_env.memory,
                                    false,
                                )
                                .is_ok()
                            })
                        }),
                        host,
                    )
                });
                let site = crate::broker::placement::NodeSite {
                    launch,
                    job_id: &env.job_id,
                    job_dir: &env.job_dir,
                    node_idx: idx,
                    stage: &task.stage,
                    args: &task.args,
                    input: &task.input,
                    needs: task.control.needs.as_ref(),
                    class: env.class,
                    timeout: task.timeout,
                    pinned,
                    tenant: &env.tenant,
                    // Judged only for a node that may still go somewhere.
                    custody: match pinned {
                        Some(_) => blut_types::trust::DataClass::Restricted,
                        None => env.custody.class(),
                    },
                };
                let wait = crate::broker::placement::HoldWait {
                    node_idx: idx,
                    stage_name: &stage_name,
                    status: &env.status,
                    cancel: &stage_cancel,
                    deadline: env.deadline,
                    admission_wait: env.admission_wait,
                    poll: crate::broker::placement::HOLD_POLL,
                };
                let placed = crate::broker::placement::place_node(
                    site,
                    env.remote.as_deref(),
                    local
                        .as_ref()
                        .map(|local| local as &dyn crate::broker::placement::LocalProbe),
                    &wait,
                )
                .await;
                match placed {
                    Ok(placed) => placed,
                    Err(stop) => {
                        use crate::broker::placement::PlacementStop;
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        return Err(match stop {
                            PlacementStop::NotAdmitted { waited, holds } => {
                                NodeFailure::Plan(PlanError::NotAdmitted {
                                    node_idx: idx as usize,
                                    stage: stage_name,
                                    waited,
                                    holds,
                                })
                            }
                            PlacementStop::Cancelled => {
                                cancel_failure(task.node_id, &task.node_cancel, &env.cancel)
                            }
                            PlacementStop::Deadline => deadline_failure(&env),
                            PlacementStop::Refused(message) => {
                                let source = crate::broker::placement::refusal(message);
                                env.status.emit(StageEvent::StageFailed {
                                    node_idx: idx,
                                    stage_name: stage_name.clone(),
                                    error: source.to_string(),
                                    failure: None,
                                });
                                NodeFailure::Stage {
                                    idx,
                                    stage: stage_name,
                                    source,
                                }
                            }
                        });
                    }
                }
            }
            _ => None,
        };
        // `launch = "p2p"` asks for a peer: a node no peer takes fails rather
        // than running here.
        let wants_p2p = matches!(
            task.control.launch,
            Some(blut_types::admission::NodeLaunch::P2p)
        );
        #[cfg(not(feature = "p2p"))]
        if wants_p2p {
            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
            let source = crate::broker::placement::refusal(format!(
                "node {idx} ({stage_name}) has launch p2p, but this blut was built without \
                 the p2p feature"
            ));
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: source.to_string(),
                failure: None,
            });
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source,
            });
        }
        #[cfg(feature = "p2p")]
        let mut remote_request = if remote_enabled
            && (task.control.launch.is_none() || wants_p2p)
            && shared_admission.is_none()
            && pre_acquired_admission.is_none()
            && !fused_handoff
        {
            match build_remote_request(&task, &env, attempt) {
                Ok(request) => request,
                // `--launcher p2p` or `launch = "p2p"` was asked for: an
                // eligible stage that cannot be placed fails rather than
                // running here.
                Err(reason)
                    if wants_p2p
                        || env.launch_target == crate::config::launcher::LaunchTarget::P2P =>
                {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                    let source = ExecutionFailure::artifact(reason).into_stage_error();
                    env.status.emit(StageEvent::StageFailed {
                        node_idx: idx,
                        stage_name: stage_name.clone(),
                        error: source.to_string(),
                        failure: None,
                    });
                    return Err(NodeFailure::Stage {
                        idx,
                        stage: stage_name,
                        source,
                    });
                }
                Err(reason) => {
                    tracing::warn!("{reason}; running it on this machine");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(feature = "p2p")]
        if wants_p2p && remote_request.is_none() {
            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
            let source = crate::broker::placement::refusal(format!(
                "node {idx} ({stage_name}) has launch p2p, but no p2p peer can take it \
                 (no execution adapter, a fused chain, or a stage that stays on this machine; \
                 the log says which)"
            ));
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: source.to_string(),
                failure: None,
            });
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source,
            });
        }
        #[cfg(feature = "p2p")]
        let is_remote = remote_request.is_some() || ssh_run.is_some();
        #[cfg(not(feature = "p2p"))]
        let is_remote = ssh_run.is_some();
        // `--launcher cloud` promises that stages run on the workers: a stage
        // the cloud adapter cannot take fails here, named, instead of quietly
        // running on the submitting machine.
        #[cfg(feature = "cloud")]
        if !is_remote && env.launch_target == crate::config::launcher::LaunchTarget::Cloud {
            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name.clone(),
                source: StageError::Execution(Box::new(
                    crate::framework::execution::ExecutionFailure::protocol(format!(
                        "--launcher cloud cannot place stage '{stage_name}' on a worker: {}. \
                         It was not run here either",
                        cloud_unplaceable_reason(&task, &env)
                    )),
                )),
            });
        }
        let mut local_request = (!is_remote).then(|| build_local_request(&task, &env, attempt));
        let local_attempt = if is_remote {
            None
        } else {
            Some(
                LocalExecutionAdapter::queued(u64::from(attempt), stage_cancel.clone()).map_err(
                    |error| NodeFailure::Other(format!("initialize local execution: {error}")),
                )?,
            )
        };
        let mut stage_ctx = StageContext {
            job_dir: env.job_dir.clone(),
            stage_dir: tmp_stage_dir.clone(),
            node_idx: idx,
            status_tx: env.status.broadcast_sender(),
            cancel: stage_cancel.clone(),
            cache: env.cache.clone(),
            tenant: env.tenant.clone(),
            custody: env.custody.clone(),
            recipe_name: env.recipe_name.clone(),
            launch_target: env.launch_target,
            device_index: env.device_index,
            gpu_devices: Vec::new(), // set from the GpuScheduler grant below
            fb_warm: training_io
                .as_ref()
                .map_or(env.fb_warm, |selected| selected.hints.cache_warm),
            admitted_workers: training_io
                .as_ref()
                .map_or(env.admitted_workers, |selected| {
                    selected.hints.admitted_decode_workers
                }),
            admitted_batch_size: training_io
                .as_ref()
                .map_or(env.admitted_batch_size, |selected| {
                    selected.hints.admitted_batch_size
                }),
            training_io_profile: training_io
                .as_ref()
                .map(|selected| selected.profile.clone()),
            pipeline_emitter: task.pipeline_emitter.clone(),
            // Durable resume (Phase D): the stage's cache key is its stable
            // per-config fingerprint — a resume train stage keys its recovery
            // dir on it so a re-run with identical args finds the checkpoint.
            cache_key: task.key,
            attempt,
            resume_from: None,
            checkpoint: None,
            handoff: None,
            release: Default::default(),
            needs: task.control.needs.clone(),
            class: env.class,
            // EX-track-store: the node's variables, and its lines to the
            // job's track writer.
            track: crate::framework::track::node_sink(
                &env.job_dir,
                &env.run_env,
                idx,
                &stage_name,
                &tmp_stage_dir,
                env.status.broadcast_sender(),
            ),
            seed: task.seed,
        };

        // ── Auto-resume on retry (S3 / P7) ──────────────────────────
        // On a re-attempt, ask the stage WHERE its checkpoint lives
        // (`resume_handle`, default None = not resumable → no-op), then run the
        // EXISTING crash-gated `decide_resume` against the marker there. A
        // same-run_id retry deterministically `Resume`s; a live foreign run
        // `RefuseConcurrent`s (we must not race two trainers on one dir). The
        // Executor owns the resume axis: it sets `resume_from`, the stage reads
        // it and appends `--resume`. Non-resumable stages re-run unchanged.
        if attempt > 1 && !is_remote {
            // A job dir with no basename (e.g. a filesystem root) can't yield a
            // run identity — never auto-resume in that case (re-run fresh rather
            // than risk matching a foreign empty run_id). job_dir is always
            // `<jobs>/<job_id>` in practice, so this guard is belt-and-suspenders.
            let run_id = env
                .job_dir
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty());
            if let (Some(run_id), Some(token)) = (
                run_id,
                task.stage.resume_handle_erased(&stage_ctx, &task.args),
            ) {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                let state = crate::framework::resume::ResumeState::read(&token.resume_dir);
                match crate::framework::resume::decide_resume(
                    state.as_ref(),
                    &run_id,
                    now,
                    crate::framework::resume::DEFAULT_STALE_AFTER_SECS,
                ) {
                    crate::framework::resume::ResumeDecision::Resume => {
                        tracing::info!(
                            "auto-resume node {idx} ({stage_name}) attempt {attempt} from {}",
                            token.resume_dir.display()
                        );
                        stage_ctx.resume_from = Some(token.resume_dir);
                    }
                    crate::framework::resume::ResumeDecision::Fresh => {}
                    crate::framework::resume::ResumeDecision::RefuseConcurrent => {
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        let msg = format!(
                            "resume checkpoint for '{stage_name}' owned by a live run: {}",
                            token.resume_dir.display()
                        );
                        env.status.emit(StageEvent::StageFailed {
                            node_idx: idx,
                            stage_name: stage_name.clone(),
                            error: msg.clone(),
                            failure: None,
                        });
                        // TRANSIENT: back off + retry (each attempt re-checks the
                        // marker) — never resume concurrently, but the blocker
                        // finishes. After max_attempts, this is the terminal error.
                        return Err(NodeFailure::Stage {
                            idx,
                            stage: stage_name,
                            source: StageError::CheckpointBusy { detail: msg },
                        });
                    }
                }
            }
        }

        // ── Mid-stage checkpoint slot (CONTRACT.md §8) ─────────────
        if wants_slot && !is_remote {
            match prepare_checkpoint_slot(&env, &task, &stage_name, idx, attempt, &mut slot_lease) {
                Ok(slot) => stage_ctx.checkpoint = slot,
                Err(detail) => {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                    return Err(checkpoint_busy(&env, idx, stage_name, detail));
                }
            }
        }

        // ── Slurm job name (orphan detection) ──────────────────────
        // Under `--launcher slurm` the stage is told to name its Slurm job
        // `StageContext::slurm_job_name()`; record that name with the job so
        // `blut cancel` and `plan resume` can find a Slurm job that outlives
        // this process.
        let slurm_name = (env.launch_target == crate::config::launcher::LaunchTarget::Slurm
            && !is_remote)
            .then(|| {
                let name = crate::jobs::slurm_job_name(&env.job_dir, idx);
                if let Err(e) = crate::jobs::record_slurm_job_name(&env.job_dir, &name) {
                    tracing::warn!("record Slurm job name for node {idx} ({stage_name}): {e}");
                }
                name
            });

        // ── Pause gate (#142) ───────────────────────────────────────
        // A node paused before its admission waits here holding no lease:
        // its host-queue ticket is filed first, so it keeps its place, and it
        // reports StageHeld with rule `paused`.
        if crate::pause::is_paused(&env.job_id, idx) {
            let host = match env.host_admission.as_ref() {
                Some(host) => match AdmissionRequest::for_task(&task, &env) {
                    Ok(request) => Some((
                        host.clone(),
                        env.host_query(idx, &stage_name, &request, task.timeout.hard),
                    )),
                    Err(error) => {
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        return Err(NodeFailure::Other(error));
                    }
                },
                None => None,
            };
            if let Err(stop) = crate::pause::hold_while_paused(
                &env.job_id,
                idx,
                &stage_name,
                host,
                &env.status,
                &env.cancel,
                env.deadline,
            )
            .await
            {
                let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                return Err(match stop {
                    crate::pause::GateStop::Cancelled => NodeFailure::Cancelled,
                    crate::pause::GateStop::Deadline => deadline_failure(&env),
                });
            }
        }

        // ── Resource/GPU/memory admission ───────────────────────────
        // Ordinary nodes acquire their own canonical envelope per attempt. A
        // fused linear chain supplies one pre-acquired identical lease instead,
        // so its stages cannot release/reacquire between boundaries. Both paths
        // use this same helper: fusion changes lease lifetime, never admission
        // policy or the StageContext device assignment.
        let remote_admission = is_remote.then(AdmissionLease::empty);
        let mut owned_admission = None;
        let admission = if let Some(remote) = remote_admission.as_ref() {
            remote
        } else if let Some(pre_acquired) = pre_acquired_admission.as_deref() {
            pre_acquired
        } else if let Some(shared) = shared_admission.as_deref_mut() {
            shared
                .ensure_acquired(&env, idx, &stage_name, task.timeout.hard)
                .await
                .inspect_err(|_| {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                })?
        } else {
            owned_admission = Some(
                acquire_admission(
                    &AdmissionRequest::for_task(&task, &env).map_err(NodeFailure::Other)?,
                    &env,
                    idx,
                    &stage_name,
                    task.timeout.hard,
                )
                .await
                .inspect_err(|_| {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                })?,
            );
            owned_admission
                .as_ref()
                .expect("ordinary admission initialized")
        };
        if task.stage.resources().contains(&Resource::Gpu)
            && let Some(grant) = &admission.gpu
        {
            // Mirror `GpuScheduler::effective_need`: a degenerate GPU stage
            // declaring count=0 is still admitted as one device, exactly like
            // the pre-refactor path that exposed the scheduler's whole grant.
            let requested = task.stage.gpu_request(&task.args).count.max(1) as usize;
            stage_ctx.gpu_devices = grant.devices.iter().copied().take(requested).collect();
            stage_ctx.device_index = stage_ctx
                .gpu_devices
                .first()
                .copied()
                .or(stage_ctx.device_index);
        }
        // With host admission the device a node uses is the one the host's
        // ledger locked, not the in-process GpuScheduler's pick.
        if let Some(devices) = admission
            .host
            .as_ref()
            .and_then(|host| host.grant.as_ref())
            .map(|grant| &grant.gpu_devices)
            .filter(|devices| !devices.is_empty())
        {
            let requested = task.stage.gpu_request(&task.args).count.max(1) as usize;
            stage_ctx.gpu_devices = devices
                .iter()
                .map(|&device| device as usize)
                .take(requested)
                .collect();
            stage_ctx.device_index = stage_ctx.gpu_devices.first().copied();
        }

        // ── Cache extras, again (#179) ──────────────────────────────
        // A declared input may have changed while the node waited. Resolve
        // the extras again just before the program starts: on a change the
        // node takes the new key and looks the cache up again, and a hit
        // gives the lease back and skips the run.
        let mut rekey = false;
        if let Some(keyed) = keyed_extras.as_deref_mut() {
            match Box::pin(recheck_extras_after_admission(
                &mut task,
                keyed,
                &env,
                &final_stage_dir,
            ))
            .await
            {
                Err(failure) => {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                    return Err(failure);
                }
                Ok(AdmittedExtras::Hit(outcome)) => {
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                    return Ok(*outcome);
                }
                Ok(AdmittedExtras::Same) => {}
                Ok(AdmittedExtras::Rekeyed) => {
                    unsalted_key = task.key;
                    rekey = true;
                }
            }
        }

        // ── Node-start gate, again (docs/EXPORT_BOUNDARY.md §4.2) ───────
        // Just before the program starts: after the cache lookup, the pause
        // gate, a host's hold, admission and any retry's wait, any of which
        // can last hours. A read retargeted, a registry record restricted
        // or an environment value changed meanwhile is judged now: anything
        // not Open tightens the job, and while it stays Open the key covers
        // the reads the node starts with.
        if env.custody.run().is_some() {
            let gated = gate_node(&task, &env).inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&tmp_stage_dir);
            })?;
            if is_remote && !env.may_leave_box() {
                // Placed on a host or a peer under Open custody, and the
                // job tightened while it waited (this gate, another node's,
                // a spawn): a tightened job sends nothing more off this
                // machine, so the node is placed again, as a Restricted
                // job's node is (§4.2, §10). The attempt does not count.
                // Placement keeps a Restricted job's node here, so a second
                // time is a fault, and the node fails rather than leave.
                let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                if replaced_for_custody {
                    let source = crate::broker::placement::refusal(format!(
                        "node {idx} ({stage_name}) was placed off this machine again after its \
                         job's custody tightened; it was not sent"
                    ));
                    env.status.emit(StageEvent::StageFailed {
                        node_idx: idx,
                        stage_name: stage_name.clone(),
                        error: source.to_string(),
                        failure: None,
                    });
                    return Err(NodeFailure::Stage {
                        idx,
                        stage: stage_name,
                        source,
                    });
                }
                tracing::info!(
                    "node {idx} ({stage_name}): its job no longer runs Open, so it is not sent \
                     off this machine; placing it again"
                );
                replaced_for_custody = true;
                attempt = attempt.saturating_sub(1);
                continue;
            }
            // While Open, a changed read set changes the key. A job that
            // tightened keeps the key it had (its writes go to the
            // restricted partition, and a retry still finds its
            // checkpoint).
            if gated.is_some() && gated != reads_salt {
                reads_salt = gated;
                rekey = true;
            }
        }
        // A launcher that runs the plan off this machine (slurm, ray: the
        // stage submits itself to the cluster though it is placed here)
        // sends nothing of a job that is no longer Open (§4.1, §4.2): this
        // gate, another node's or a spawn tightened it, or a sweep revoked
        // it, after the launch was let through Open. The node fails rather
        // than leave; a Restricted launch never got this far.
        if env.launch_target.runs_plan_off_box() && !env.may_leave_box() {
            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
            let source = crate::broker::placement::refusal(format!(
                "node {idx} ({stage_name}): --launcher {} runs it off this machine and its \
                 job's custody is no longer Open; it was not run",
                env.launch_target.as_str()
            ));
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: source.to_string(),
                failure: None,
            });
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source,
            });
        }
        // The host is sent what it records of the origin (§4.3): the job's
        // custody and record digest as they are now, after any hold.
        ssh_run = ssh_run.map(|mut placed| {
            placed.request = placed
                .request
                .with_custody(env.tenant.clone(), env.custody.class())
                .with_origin_record(env.custody.run().and_then(|run| run.record_digest()));
            placed
        });
        if rekey {
            task.key = match &reads_salt {
                Some(salt) => crate::framework::cache::salted_with_reads(unsalted_key, salt),
                None => unsalted_key,
            };
            cache_disabled = cache_disabled_for(&task);
            stage_ctx.cache_key = task.key;
            if let Some(request) = local_request.as_mut() {
                rekey_request(request, &task);
            }
            #[cfg(feature = "p2p")]
            if let Some(request) = remote_request.as_mut() {
                rekey_request(request, &task);
            }
            // The slot is keyed too: checkpoints of the new content go
            // under the new key.
            if wants_slot && !is_remote {
                slot_lease = None;
                match prepare_checkpoint_slot(
                    &env,
                    &task,
                    &stage_name,
                    idx,
                    attempt,
                    &mut slot_lease,
                ) {
                    Ok(slot) => stage_ctx.checkpoint = slot,
                    Err(detail) => {
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        return Err(checkpoint_busy(&env, idx, stage_name, detail));
                    }
                }
            }
        }

        // Keep the canonical handle alive for the attempt's whole run. Local
        // work executes inline for fused handoff; the handle remains the
        // cancellation/snapshot capability exposed by the adapter contract.
        let _local_handle = match (&local_attempt, local_request) {
            (Some(local), Some(request)) => Some(
                ExecutionAdapter::submit(local, request)
                    .await
                    .map_err(|failure| NodeFailure::Stage {
                        idx,
                        stage: stage_name.clone(),
                        source: failure.into_stage_error(),
                    })?,
            ),
            (None, None) => None,
            _ => return Err(NodeFailure::Other("local adapter/request skew".into())),
        };
        let stage_started = Instant::now();

        // ── GPU-saturation sampler (E2) ─────────────────────────────
        // While a GPU stage holds the device, sample nvidia-smi so the
        // run's utilization is MEASURED, not assumed (owner directive:
        // "GPU must run close to maximum, never wasted"). Gated on the
        // Gpu resource — a CPU-only stage (manifest build, …) has no GPU
        // window to sample. The samples land in status.jsonl and fold
        // into the gauges table at run-end; a sustained sub-floor streak
        // raises a `gpu_starved` sentinel. Best-effort: no nvidia-smi ⇒
        // no samples, run unaffected.
        let gpu_sampler =
            (!is_remote && task.stage.resources().contains(&Resource::Gpu)).then(|| {
                crate::framework::gpu_sampler::spawn_gpu_sampler_on(
                    env.status.clone(),
                    idx,
                    stage_name.clone(),
                    stage_ctx.gpu_devices.clone(),
                )
            });

        #[cfg(feature = "p2p")]
        let remote_result: Option<
            Result<(StageRunOutput, Option<ArtifactContentId>), StageError>,
        > = if let Some(request) = remote_request {
            let request_deadline = request.deadline;
            let hard_limit = request_deadline.hard_remaining();
            let soft_limit = request_deadline.soft_remaining();
            let adapter = env
                .execution_adapter
                .as_ref()
                .expect("remote request requires execution adapter");
            // Where the adapter placed it (a mesh peer names its host, node
            // and profile), so the history attributes the run to that node
            // and profile (PT-EST).
            let placed_status = env.status.clone();
            let placed_stage = stage_name.clone();
            let mut on_placed = move |p: &ExecutionPlacement| {
                placed_status.emit(StageEvent::StagePlaced {
                    node_idx: idx,
                    stage_name: placed_stage.clone(),
                    target: p.target.clone(),
                    host: p.host.clone(),
                    node: p.node.clone(),
                    profile: p.profile.clone(),
                });
            };
            // Placed off this machine by an adapter (a mesh peer, a cloud
            // queue), whatever the plan's launcher: withdrawn as a node a
            // cluster launcher sends off is, once its job may no longer
            // leave. The cancel reaches the adapter, which cancels its job
            // (§4.2, §4.3, §4.4).
            let driven = super::node::withdraw_when_closed(
                drive_execution_placed(
                    adapter.as_ref(),
                    request,
                    &stage_cancel,
                    task.stage.clone(),
                    &tmp_stage_dir,
                    std::time::Duration::from_millis(100),
                    &mut on_placed,
                ),
                super::node::placed_off_box_check(&env),
                &stage_cancel,
                super::node::WITHDRAW_POLL,
            )
            .await;
            Some(match driven {
                Err(super::node::Withdrawn) => Err(crate::broker::placement::refusal(
                    super::node::withdrawn_refusal(idx, &stage_name, "its placement"),
                )),
                Ok(result) => match result {
                    ExecutionResult::Succeeded {
                        artifact,
                        content_id,
                        ..
                    } => Ok((
                        StageRunOutput {
                            erased: artifact,
                            in_process: None,
                        },
                        Some(content_id),
                    )),
                    // The adapter did not send it: the job's custody no longer
                    // lets it leave (a restriction committed while it waited for
                    // a peer, asked right before the send). It is placed again,
                    // as the gate above places a node whose job tightened before
                    // it started, and a job no longer Open runs here (§4.2). The
                    // attempt does not count; a second time is a fault (the arm
                    // below fails the node).
                    ExecutionResult::Failed(failure)
                        if failure.is_custody() && !replaced_for_custody =>
                    {
                        tracing::info!("node {idx} ({stage_name}): {failure}; placing it again");
                        replaced_for_custody = true;
                        attempt = attempt.saturating_sub(1);
                        if let Some(owned) = owned_admission.as_mut() {
                            owned.release_non_gpu_resources();
                        }
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        drop(stage_ctx);
                        continue;
                    }
                    // Placed off this machine again after that: never run here
                    // in silence by the fallback below.
                    ExecutionResult::Failed(failure) if failure.is_custody() => {
                        Err(failure.into_stage_error())
                    }
                    // No peer could take it. A library caller that installed an
                    // adapter without asking for a remote placement keeps the
                    // local fallback; `--launcher p2p` fails the stage instead
                    // (the arm below), never running it here in silence.
                    ExecutionResult::Failed(failure)
                        if failure.kind == ExecutionFailureKind::Unavailable
                            && !wants_p2p
                            && !matches!(
                                env.launch_target,
                                crate::config::launcher::LaunchTarget::P2P
                                    | crate::config::launcher::LaunchTarget::Cloud
                            ) =>
                    {
                        tracing::warn!(
                            "remote execution unavailable for node {idx} ({stage_name}); running locally"
                        );
                        remote_enabled = false;
                        attempt = attempt.saturating_sub(1);
                        if let Some(owned) = owned_admission.as_mut() {
                            owned.release_non_gpu_resources();
                        }
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        drop(stage_ctx);
                        continue;
                    }
                    ExecutionResult::Failed(failure) => Err(failure.into_stage_error()),
                    ExecutionResult::Cancelled => Err(StageError::Cancelled),
                    ExecutionResult::TimedOut {
                        deadline_unix_ms, ..
                    } => {
                        if env
                            .deadline
                            .is_some_and(|deadline| Instant::now() >= deadline)
                        {
                            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                            return Err(deadline_failure(&env));
                        }
                        let limit = if request_deadline.soft_unix_ms == Some(deadline_unix_ms) {
                            soft_limit.unwrap_or(hard_limit)
                        } else {
                            hard_limit
                        };
                        Err(StageError::Timeout {
                            limit,
                            elapsed: stage_started.elapsed(),
                        })
                    }
                },
            })
        } else {
            None
        };
        #[cfg(not(feature = "p2p"))]
        let remote_result: Option<AttemptRunResult> = None;

        #[cfg(feature = "p2p")]
        let remote_result = remote_result
            .map(|result| result.map(|(output, content_id)| (output, content_id, None)));

        // An SSH-placed node (#144, P144-route): run it there and restore its
        // output into this attempt's stage directory, so promotion, the
        // cache insert and StageEnd treat it as a local result. Its logs and
        // other files stay on that host.
        let remote_result = match ssh_run.as_ref() {
            Some(run) => {
                let remote = env
                    .remote
                    .as_deref()
                    .expect("an SSH placement requires env.remote");
                // Withdrawn from the host once its job may no longer leave,
                // as an adapter-placed node is (§4.3).
                let ran = super::node::withdraw_when_closed(
                    crate::broker::placement::run_on_host(crate::broker::placement::RemoteRun {
                        remote,
                        run,
                        stage: task.stage.clone(),
                        stage_dir: &tmp_stage_dir,
                        status: &env.status,
                        cancel: &stage_cancel,
                        deadline: env.deadline,
                        tree_poll: crate::broker::placement::HOLD_POLL,
                    }),
                    super::node::placed_off_box_check(&env),
                    &stage_cancel,
                    super::node::WITHDRAW_POLL,
                )
                .await;
                Some(match ran {
                    Err(super::node::Withdrawn) => Err(crate::broker::placement::refusal(
                        super::node::withdrawn_refusal(idx, &stage_name, "an SSH host"),
                    )),
                    Ok(ran) => match ran {
                        Ok((erased, content_id)) => Ok((
                            StageRunOutput {
                                erased,
                                in_process: None,
                            },
                            Some(content_id),
                            None,
                        )),
                        Err(crate::broker::placement::RunStop::Stage(error)) => Err(error),
                        Err(crate::broker::placement::RunStop::Deadline) => {
                            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                            return Err(deadline_failure(&env));
                        }
                    },
                })
            }
            None => remote_result,
        };

        let run_result = match remote_result {
            Some(result) => result,
            None => {
                let local_attempt = local_attempt.expect("local branch owns local lifecycle");
                let plan_remaining = env
                    .deadline
                    .map(|deadline| deadline.saturating_duration_since(stage_started));
                let hard_timeout = match (task.timeout.hard, plan_remaining) {
                    (Some(stage), Some(plan)) => Some(stage.min(plan)),
                    (Some(stage), None) => Some(stage),
                    (None, Some(plan)) => Some(plan),
                    (None, None) => None,
                };
                // ── GPU release (docs/PARTICIPATION.md P7, P12) ─────────
                // A preemptible stage is watched for its release request while
                // it runs; one that drains gets its handoff files.
                let release_watch = if task.stage.preemptible_erased(&task.args) {
                    super::release::ReleaseWatch::new(
                        &env.job_id,
                        &env.job_dir,
                        idx,
                        task.stage.drains_erased(&task.args),
                        stage_ctx.checkpoint.as_ref().map(|slot| slot.resume),
                        stage_ctx.release.clone(),
                        stage_cancel.clone(),
                    )
                } else {
                    None
                };
                stage_ctx.handoff = release_watch
                    .as_ref()
                    .and_then(super::release::ReleaseWatch::stage_handoff);
                let run_fut = async {
                    if fused_handoff {
                        // Typed handoff is local-only. A retry decodes canonical
                        // erased input after any failed consuming attempt.
                        task.stage
                            .run_in_process(
                                &stage_ctx,
                                task.input.clone(),
                                in_process_input.take(),
                                task.args.clone(),
                            )
                            .await
                            .map(|(erased, in_process)| StageRunOutput {
                                erased,
                                in_process: Some(in_process),
                            })
                    } else {
                        task.stage
                            .run_erased(&stage_ctx, task.input.clone(), task.args.clone())
                            .await
                            .map(|erased| StageRunOutput {
                                erased,
                                in_process: None,
                            })
                    }
                };
                let run_fut = super::release::guard(run_fut, release_watch.as_ref());
                // A systemd unit the stage places a process in is recorded
                // with the job before the process starts, so `blut cancel`
                // and `plan resume` find it after this process is killed.
                let run_fut = crate::jobs::in_node(
                    env.job_dir.clone(),
                    crate::jobs::NodeScope::new(idx, env.class)
                        .with_slice(env.node_slice.clone())
                        .with_needs(task.control.needs.clone())
                        .with_class_settings(env.node_class_settings.clone())
                        .with_ram_ceiling(env.node_ram_ceiling),
                    run_fut,
                );
                let timed_fut = run_with_timeout(
                    run_fut,
                    &stage_cancel,
                    task.timeout.soft,
                    hard_timeout,
                    stage_started,
                    env.deadline,
                    crate::pause::NodePause::new(&env.job_id, idx, &stage_name, env.status.clone()),
                );
                // A launcher that runs the plan off this machine (slurm, ray,
                // cloud) sends the node to the cluster from here: while it
                // runs there, a job that may no longer leave withdraws it, as
                // the k8s follower deletes its plan (§4.2, §4.4).
                let timed_fut = super::node::withdrawn_when_closed(
                    timed_fut,
                    super::node::launched_off_box_check(&env),
                    &stage_cancel,
                    super::node::WITHDRAW_POLL,
                    || {
                        super::node::withdrawn_refusal(
                            idx,
                            &stage_name,
                            &format!("--launcher {}", env.launch_target.as_str()),
                        )
                    },
                );
                match std::panic::AssertUnwindSafe(timed_fut).catch_unwind().await {
                    Ok(Ok(output)) => Ok((output, None, Some(local_attempt))),
                    Ok(Err(error)) => {
                        if matches!(error, StageError::Timeout { .. })
                            && env
                                .deadline
                                .is_some_and(|deadline| Instant::now() >= deadline)
                        {
                            let phase = local_attempt.snapshot().phase;
                            let _ = local_attempt.timeout(phase, deadline_unix_ms(env.deadline));
                            if let Some(handle) = gpu_sampler {
                                handle.stop().await;
                            }
                            let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                            return Err(deadline_failure(&env));
                        }
                        let _ = local_attempt.fail(&stage_name, &error);
                        Err(error)
                    }
                    Err(panic_payload) => {
                        if let Some(h) = gpu_sampler {
                            h.stop().await;
                        }
                        if let Some(owned) = owned_admission.as_mut() {
                            owned.release_non_gpu_resources();
                        }
                        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                        drop(stage_ctx);
                        std::panic::resume_unwind(panic_payload);
                    }
                }
            }
        };

        // The run window is over — stop sampling before releasing the GPU
        // permit (any later device activity isn't this stage's). Runs on
        // every exit path from this attempt (the match above already
        // stopped it on the panic exit; this is the normal-return path).
        if let Some(h) = gpu_sampler {
            h.stop().await;
        }
        if let Some(slot) = stage_ctx.checkpoint.as_ref() {
            report_checkpoint_outcome(&env, idx, &stage_name, attempt, slot);
        }
        // A failed, cancelled or timed-out attempt killed its `srun`, and
        // killing `srun` does not end the Slurm job. End it, so a retry or a
        // later run never shares the allocation with a leftover trainer.
        if let (Some(name), Err(_)) = (slurm_name.clone(), &run_result) {
            stop_slurm_job(name, idx, &stage_name).await;
        }
        // Preserve the historical ordinary-node boundary: CPU/network/disk
        // permits are available to other work before divergence classification
        // and the synchronous retry hook. GPU and memory stay scoped to this
        // attempt as before. A shared fusion lease is only borrowed here and
        // remains held by the fused-plan driver across every stage in the chain.
        if let Some(owned) = owned_admission.as_mut() {
            owned.release_non_gpu_resources();
        }
        drop(stage_ctx);

        // ── Divergence (S1 / P7) ────────────────────────────────────
        // Was THIS node's token fired by a DIVERGENCE kill (a control
        // `KillBranch` or a `Stage::divergence_check` true), as opposed to a
        // plain targeted kill / plan cancel? The coordinator recorded the
        // offending step's detail in the registry under our node id BEFORE it
        // cancelled the token, so the entry is visible by the time the cancel
        // unwinds the run here. CONSUME it (take) so a later attempt's own
        // token state starts clean — a repeated divergence re-populates the
        // registry on the next kill. Lock held only for a tiny remove.
        let diverged_detail: Option<String> = {
            let mut reg = env.diverged.lock().unwrap_or_else(|p| p.into_inner());
            reg.remove(&task.node_id)
        };

        // Resolve this attempt to either `break` (success) or a single `err` to
        // classify. A DIVERGENCE cancel can surface two ways: the stage returns
        // Ok but its cancel token fired mid-run (it observed the kill and bailed
        // cleanly), OR the stage returns an error. In BOTH cases a registry hit
        // promotes it to the typed `StageError::Diverged` so it routes through
        // the retryable + auto-resume path below; otherwise the prior behaviour
        // is byte-identical (Ok-cancel → cancel_failure, Err → classify `e`).
        let err: StageError = match run_result {
            Ok((o, returned_content_id, local_attempt)) => {
                debug_assert_eq!(
                    o.erased.kind,
                    task.stage.output_kind(),
                    "stage '{stage_name}' produced kind '{}' but declares output_kind '{}'",
                    o.erased.kind,
                    task.stage.output_kind()
                );
                // A cancel observed during the run must NOT be promoted /
                // cached — discard. Check the STAGE token: it fires both on a
                // plan cancel (child inherits the parent) AND on a stage's own
                // cooperative cancel.
                if stage_cancel.is_cancelled() {
                    if let Some(local) = &local_attempt {
                        let _ = local.fail(&stage_name, &StageError::Cancelled);
                    }
                    let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                    match diverged_detail {
                        // A DIVERGENCE cancel: synthesize a retryable `Diverged`
                        // and fall into the retry/terminal block (auto-resume on
                        // retry) instead of a silent Killed prune.
                        Some(detail) => StageError::Diverged { detail },
                        // A plain plan cancel / targeted kill: unchanged.
                        None => {
                            let failure =
                                cancel_failure(task.node_id, &task.node_cancel, &env.cancel);
                            env.status.emit(StageEvent::StageFailed {
                                node_idx: idx,
                                stage_name,
                                error: cancel_message(&failure, "cancelled during stage"),
                                failure: None,
                            });
                            return Err(failure);
                        }
                    }
                } else {
                    // StageEnd reports the SUCCESSFUL attempt's wall time;
                    // failed attempts + backoff are visible as StageRetrying
                    // events, not folded into this duration.
                    break (
                        o,
                        stage_started.elapsed(),
                        returned_content_id,
                        local_attempt,
                    );
                }
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&tmp_stage_dir);
                // A registry hit promotes the error to `Diverged` regardless of
                // whether the node token has fired yet: in the narrow window
                // where the coordinator inserted the registry entry + cancelled
                // but the stage errored *just* before observing the cancel,
                // `diverged_detail` is `Some` while `token_fired` is still false.
                // Promoting anyway is CORRECT — a divergence should retry — and
                // the gate below admits it via the `diverged` disjunct.
                match diverged_detail {
                    Some(detail) => StageError::Diverged { detail },
                    None => e,
                }
            }
        };

        // `diverged` = this attempt's kill was a DIVERGENCE kill (the
        // synthesized `Diverged`). The node token fired on EITHER a plan cancel
        // or a targeted kill — a plain killed node must never retry (it would
        // re-run the doomed work), so retry gates on the node token; BUT a
        // divergence kill IS retryable (S1): the next attempt auto-resumes from
        // the last good checkpoint (the `attempt > 1` block above) and may
        // recover with a fresh RNG / lower effective LR.
        let diverged = matches!(err, StageError::Diverged { .. });
        let token_fired = task.node_cancel.is_cancelled();
        // A preempted attempt (PT-GPU) checkpointed and gave its GPU back
        // because a participation profile took it. It always runs again and
        // spends no attempt: the next one files a new ticket, waits in
        // admission until the GPU is offered again, and resumes from its
        // checkpoint slot. A cancel or kill still wins. Only a local attempt
        // is watched for a release ([`super::release::guard`]), so only its
        // `Preempted` was asked for.
        let preempted = !token_fired && !is_remote && crate::broker::preempt::is_preempted(&err);
        if preempted {
            preemptions += 1;
        }
        let retry = preempted
            || (attempt.saturating_sub(preemptions) < task.retry.max_attempts
                && (!token_fired || diverged)
                && crate::framework::retry::is_retryable(&err, task.retry.retry_on));
        if retry {
            // OOM-escalation / observability hook (broker wiring).
            if !preempted && let Some(hook) = &env.on_retry {
                hook(&crate::framework::retry::RetryEvent {
                    stage_name: stage_name.clone(),
                    recipe_name: env.recipe_name.clone(),
                    attempt,
                    max_attempts: task.retry.max_attempts,
                    was_oom: matches!(err, StageError::OutOfMemory { .. }),
                    error: format!("{err}"),
                });
            }
            let next_backoff = task.retry.backoff_before(attempt + 1);
            // S1 ORDERING INVARIANT (load-bearing for the coordinator's
            // `kill_flagged` latch). This `StageRetrying` is the divergence latch's
            // CLEAR signal: the coordinator re-enables divergence kills for this
            // node only when it consumes this event. That is sound ONLY because
            // every `StageStep` this attempt emitted has ALREADY been flushed into
            // the broadcast (in order) by the time we reach here — so all of this
            // attempt's stale NaN steps precede this `StageRetrying` in the single
            // broadcast stream and are consumed-and-skipped (latch set) before the
            // latch clears. That holds because a backend emits its steps INLINE in
            // its `run_erased` future (the lamu backend JOINS its spawned stdout
            // reader via `stdout_reader.await` before `run` returns), so no step
            // can arrive after this point. A future backend that emits steps from a
            // DETACHED task outliving its run future would break this invariant —
            // it must instead join that task before returning (or the coordinator
            // latch must move to attempt-stamping).
            env.status.emit(StageEvent::StageRetrying {
                node_idx: idx,
                stage_name: stage_name.clone(),
                attempt,
                max_attempts: task.retry.max_attempts,
                error: format!("{err}"),
                backoff_ms: next_backoff.as_millis() as u64,
            });
            // S1: a divergence retry's kill already FIRED the slot's token; swap
            // in a fresh (un-poisoned) token rooted at the plan so the next
            // attempt starts clean yet the coordinator can still kill it on a
            // repeated divergence (or a plan cancel). A non-divergence retry left
            // the token un-fired → no re-arm needed.
            // ORDERING: `rearm` MUST precede `continue` — the next iteration
            // derives `stage_cancel` from `task.node_cancel.current()`, so it has
            // to see the fresh token. Do not reorder these two statements.
            if diverged {
                task.node_cancel.rearm(&env.cancel);
            }
            continue;
        }
        // Terminal failure. A token-fired, NON-diverged node keeps the EXACT
        // prior outcome (targeted kill → Killed prune; plan cancel or a bare
        // `Cancelled` error → Cancelled, fail-fast); its status line says which,
        // so a reader can tell an early-stopped branch from a cancelled plan.
        if !diverged && (token_fired || matches!(err, StageError::Cancelled)) {
            let failure = cancel_failure(task.node_id, &task.node_cancel, &env.cancel);
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: cancel_message(&failure, &format!("{err}")),
                failure: crate::framework::error_domain::extract_failure_summary(&err),
            });
            return Err(failure);
        }
        env.status.emit(StageEvent::StageFailed {
            node_idx: idx,
            stage_name: stage_name.clone(),
            error: format!("{err}"),
            failure: crate::framework::error_domain::extract_failure_summary(&err),
        });
        // A diverged node that exhausted its retries is a REAL surfaced failure
        // (the run diverged and could not recover) — NOT a silent Killed prune.
        // This is the deliberate S1 behavior change: a divergence is now
        // diverged → bounded retry → then `StageError::Diverged` fail.
        // ORDERING: this `diverged` check MUST come BEFORE the `cancelled` check
        // below — a diverged node's token IS fired (`token_fired` is true), so
        // reordering would misclassify an exhausted divergence as a `Killed`
        // prune instead of the intended surfaced `Diverged` failure.
        if diverged {
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source: err,
            });
        }
        return Err(NodeFailure::Stage {
            idx,
            stage: stage_name,
            source: err,
        });
    };

    // FW-2 promote: atomic rename of the completed tmp dir to the final
    // name. Remove any stale final dir first (a prior crash that left a
    // partial but never reached cache.insert).
    let _ = std::fs::remove_dir_all(&final_stage_dir);
    if let Err(e) = std::fs::rename(&tmp_stage_dir, &final_stage_dir) {
        let _ = std::fs::remove_dir_all(&tmp_stage_dir);
        env.status.emit(StageEvent::StageFailed {
            node_idx: idx,
            stage_name: stage_name.clone(),
            error: format!("promote stage output: {e}"),
            failure: None,
        });
        return Err(NodeFailure::Stage {
            idx,
            stage: stage_name,
            source: StageError::Io {
                path: final_stage_dir,
                source: e,
            },
        });
    }

    // Re-point tmp-rooted absolute paths in the output handle at the promoted
    // final dir. A fused stage finishes this from the just-produced typed value
    // (no bincode decode at the inter-stage boundary); if that internal seam
    // declines, fall back to the established erased path.
    let StageRunOutput { erased, in_process } = stage_output;
    let (output, in_process_output, known_output_hash) = match in_process.and_then(|typed| {
        task.stage
            .promote_in_process_output(typed, &tmp_stage_dir, &final_stage_dir)
    }) {
        Some((output, typed, output_hash)) => (output, Some(typed), Some(output_hash)),
        None => (
            task.stage
                .rebase_output_paths(erased, &tmp_stage_dir, &final_stage_dir),
            None,
            None,
        ),
    };

    // Preserve the existing logical hash for downstream invocation keys, but
    // derive lineage/cache identity from the canonical persisted bytes. Capture
    // happens before the sidecar write so metadata cannot hash itself.
    let logical_hash = known_output_hash.unwrap_or_else(|| {
        task.stage
            .output_content_hash(&output)
            .unwrap_or_else(|| content_hash_from_erased(&output))
    });
    let (content_id, stored) = match capture(
        task.stage.as_ref(),
        output.clone(),
        &final_stage_dir,
        ArtifactRole::Output,
        None,
    ) {
        Ok(stored) => (stored.manifest.content_id, Some(stored)),
        // A declared external reference is an expected ownership policy outcome,
        // not a failed store write. `capture` has only read the promoted output.
        // Only an artifact type that opts into `ALLOW_EXTERNAL_PATHS` gets here,
        // so this is its declared contract, not a fault: it is logged at debug
        // (the sidecar records `persisted: false`). As a warning it was printed
        // on every run of `check_jsonl`, `load_dataset` and the like.
        Err(error @ ArtifactStoreError::NonPortable(_)) => {
            tracing::debug!(
                "executor: output for stage '{stage_name}' is not portable and will not be cached: {error}"
            );
            (
                unpersisted_content_id(
                    task.stage.as_ref(),
                    &output,
                    ArtifactRole::Output,
                    logical_hash,
                ),
                None,
            )
        }
        Err(error) => {
            let source = std::io::Error::new(std::io::ErrorKind::InvalidData, error);
            let _ = std::fs::remove_dir_all(&final_stage_dir);
            env.status.emit(StageEvent::StageFailed {
                node_idx: idx,
                stage_name: stage_name.clone(),
                error: format!("capture canonical output: {source}"),
                failure: None,
            });
            return Err(NodeFailure::Stage {
                idx,
                stage: stage_name,
                source: StageError::Io {
                    path: final_stage_dir,
                    source,
                },
            });
        }
    };
    if let Some(returned) = returned_content_id
        && returned != content_id
    {
        let failure = crate::framework::execution::ExecutionFailure::artifact(format!(
            "restored remote identity {returned} != canonical promoted identity {content_id}"
        ));
        let _ = std::fs::remove_dir_all(&final_stage_dir);
        env.status.emit(StageEvent::StageFailed {
            node_idx: idx,
            stage_name: stage_name.clone(),
            error: failure.to_string(),
            failure: None,
        });
        return Err(NodeFailure::Stage {
            idx,
            stage: stage_name,
            source: failure.into_stage_error(),
        });
    }
    if let Some(stored) = &stored {
        debug_assert_eq!(stored.manifest.logical_hash, logical_hash);
    }
    if let Some(local_attempt) = &local_attempt {
        let _ = local_attempt.succeed(content_id, None, run_elapsed);
    }
    let persisted = stored.is_some();
    let mut metadata = ArtifactMetadata::new(output.kind.clone(), output.schema, content_id)
        .with_logical_hash(logical_hash)
        .with_extra("persisted", serde_json::Value::Bool(persisted))
        .with_stage(stage_name.clone());
    if let Some(stored) = &stored {
        metadata = metadata.with_files(file_digests(&stored.manifest));
    }
    if let Err(e) = metadata.write_to(&final_stage_dir.join("output.metadata.json")) {
        tracing::warn!(
            "executor: sidecar write for stage '{stage_name}' failed: {e}; lineage tooling will not see this artifact"
        );
    }

    // ── Cache extras after the run (#179) ───────────────────────────
    // An input that changed while the program ran may or may not be what it
    // read, so neither key describes the output: it is kept, not cached.
    let unkeyed = match keyed_extras.as_deref() {
        Some(keyed) => Box::pin(recheck_extras_after_run(&task, keyed)).await,
        None => None,
    };
    let unkeyed = match unkeyed {
        Some(why) => {
            log_unkeyed_output(&task, &why, stored.is_some() && !cache_disabled);
            true
        }
        None => false,
    };

    // Cache insert — STRICTLY after the atomic promote (the load-bearing
    // FW-2 ordering: the resume oracle appears only once the output is
    // fully in place).
    let mut keep_slot: Option<String> = None;
    if let Some(stored) = stored.filter(|_| !cache_disabled && !unkeyed) {
        match env.cache.insert_stored(task.key, stored) {
            Ok(stored_id) => {
                debug_assert_eq!(stored_id, content_id);
                let proof = crate::framework::cache::CacheProof {
                    key: task.key,
                    entry_path: env.cache.entry_path_for_write(task.key),
                };
                if let Err(e) = proof.write_to(&final_stage_dir.join("cache-proof.json")) {
                    tracing::warn!("executor: cache proof for stage '{stage_name}' failed: {e}");
                }
            }
            Err(e) => {
                tracing::warn!(
                    "executor: cache insert for stage '{stage_name}' failed: {e}; continuing"
                );
                keep_slot = Some(format!("cache insert failed: {e}"));
            }
        }
    }

    // The output is committed: its mid-stage checkpoints are no longer
    // needed. If the cache insert failed they are kept, since a rerun would
    // otherwise retrain from scratch.
    if let Some(lease) = slot_lease.take() {
        finish_checkpoint_slot(&env, idx, &stage_name, attempt, lease, keep_slot);
    }

    env.status.emit(StageEvent::StageEnd {
        node_idx: idx,
        stage_name: stage_name.clone(),
        content_id: Some(content_id),
        legacy_output_hash: None,
        elapsed: run_elapsed,
    });

    // A nondeterministic node passes on a fingerprint of its canonical args,
    // extras included. When those no longer say what it read (#179), it
    // passes on its output's content hash instead, as a deterministic node
    // does, so a downstream entry is keyed by the bytes it consumed.
    let logical = if task.stage.deterministic() || unkeyed {
        logical_hash
    } else {
        compute_logical_output_hash(
            task.stage.as_ref(),
            &output,
            task.stage.deterministic(),
            &stage_name,
            task.stage.schema(),
            task.input_hash,
            &task.canon_args,
            task.seed,
        )
    };
    Ok(NodeOutcome {
        node_id: task.node_id,
        output,
        in_process_output,
        content_id,
        logical,
        cache_hit: false,
        key: task.key,
    })
}

/// The node-start gate (docs/EXPORT_BOUNDARY.md §4.2) for `task` under the
/// job's recorded custody: the digest of the node's resolved reads while
/// the job stays Open, else `None`. A tightening the job's log cannot
/// record fails the node (and has cancelled the run): nothing of it may
/// start.
fn gate_node(task: &NodeTask, env: &NodeEnv) -> Result<Option<[u8; 32]>, NodeFailure> {
    let Some(run) = env.custody.run() else {
        return Ok(None);
    };
    run.gate_staged_node(
        &task.node_id.to_string(),
        Some(task.stage.name()),
        &task.args,
    )
    .map_err(|error| {
        env.status.emit(StageEvent::StageFailed {
            node_idx: task.node_idx,
            stage_name: task.stage.name().to_string(),
            error: error.to_string(),
            failure: None,
        });
        NodeFailure::Other(error.to_string())
    })
}

/// `scancel` the Slurm job named `name`, logging what happened.
pub(super) async fn stop_slurm_job(name: String, idx: u32, stage_name: &str) {
    let job = name.clone();
    match tokio::task::spawn_blocking(move || crate::config::launcher::scancel_named(&job)).await {
        Ok(Ok(ids)) if ids.is_empty() => {}
        Ok(Ok(ids)) => tracing::info!(
            "node {idx} ({stage_name}): cancelled Slurm job(s) {} ({name}) left by the failed attempt",
            ids.join(", ")
        ),
        Ok(Err(e)) => {
            tracing::warn!("node {idx} ({stage_name}): could not stop Slurm job {name}: {e}")
        }
        Err(e) => tracing::warn!("node {idx} ({stage_name}): scancel task failed: {e}"),
    }
}

/// Each file of a persisted artifact by its plain SHA-256, for the sidecar's
/// `files`: the hash bridge the export boundary asks the dataset registry
/// through (docs/EXPORT_BOUNDARY.md). The store hashed them on capture.
pub(super) fn file_digests(
    manifest: &crate::framework::ArtifactManifest,
) -> Vec<crate::framework::FileDigest> {
    manifest
        .files
        .iter()
        .map(|file| crate::framework::FileDigest::new(file.rel.clone(), file.hash.to_hex()))
        .collect()
}
