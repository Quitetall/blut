// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Parallel executor: ready-set scheduling with `JoinSet` workers.

use super::*;

// ════════════════════════════════════════════════════════════════════
// Parallel executor — ready-set scheduling, JoinSet workers.
// ════════════════════════════════════════════════════════════════════

pub struct ParallelExecutor;

impl ParallelExecutor {
    /// Execute the plan with real concurrency. A single coordinator owns
    /// every piece of mutable scheduler state (`outputs`,
    /// `logical_outputs`, in-degrees, the ready set); mutations only
    /// happen between `join_next().await`s, so the FW-2 / cache
    /// reasoning is identical to the sequential path. Ready nodes are
    /// spawned onto a `JoinSet`, bounded by `ctx.max_in_flight` and
    /// gated by the per-`Resource` semaphores inside `run_node`.
    ///
    /// **Failure semantics: fail-fast.** The cache is the resume oracle,
    /// so a completed branch is already durable; nothing is salvaged by
    /// running siblings of a doomed plan. On the first error the
    /// coordinator cancels the plan token, drains the in-flight tasks
    /// (so their FW-2 tmp cleanup runs), and returns the FIRST error —
    /// sibling `Cancelled` results never mask it. This keeps the two
    /// executors observably equivalent.
    pub async fn execute(plan: CompiledPlan, mut ctx: ExecCtx) -> Result<PlanResult, PlanError> {
        let plan = if ctx.prepared_execution.is_some() {
            plan
        } else {
            prepare_plan_for_requested_executor(plan, &mut ctx, PreparedExecutorMode::Parallel)?
        };
        execute_prepared_plan(plan, ctx).await
    }

    pub(super) async fn execute_prepared(
        plan: CompiledPlan,
        mut ctx: ExecCtx,
    ) -> Result<PlanResult, PlanError> {
        let prepared = take_prepared_execution(&mut ctx, PreparedExecutorMode::Parallel)?;
        let mut schedule_hints = prepared.schedule_hints;
        let started = Instant::now();

        // Static optimization and async-I/O profile selection already ran in
        // the select-once preparation pass. The retained post-DCE hints drive
        // ready-node priority; an empty map keeps historical NodeId ordering.
        // Cache warmth needs resolved predecessor hashes plus this run's
        // tenant-scoped CacheHandle, neither of which exists at static optimizer
        // time. Preserve the default-off flag for the ready-queue seam below.
        let cache_aware = ctx
            .dag_optimizer
            .as_ref()
            .is_some_and(|optimizer| optimizer.cache_aware);
        let stage_fusion = ctx.dag_optimizer.as_ref().is_some_and(|optimizer| {
            optimizer.stage_fusion && !optimizer.cache_aware && !optimizer.priority_aware
        });
        let mut speculation_candidates: Vec<NodeId> = plan.speculation_candidates().collect();
        speculation_candidates.sort_unstable();
        let speculation_runtime_enabled = !speculation_candidates.is_empty()
            && ctx.control.is_none()
            && ctx.launch_target == crate::config::launcher::LaunchTarget::Local
            && fusion_runtime_is_local(&ctx);
        // Conditional control is deliberately separate from typed data edges:
        // it orders selector before target without contributing an input or a
        // cache-key component. The PlanSpec compiler currently admits one
        // non-reconvergent gate, but keep the scheduler state keyed generically
        // so widening the validated IR does not require changing this seam.
        let has_condition_gates = plan.has_condition_gates();

        // Cache-aware mode retains its deadline/cancellation-aware ready probe
        // path. A linear chain has no ready-order choice, so composing it with
        // fusion has no scheduling upside; fall back rather than weakening the
        // increment-2 slow-store deadline guarantee.
        if stage_fusion
            && ctx.training_io_profiles.is_empty()
            && !has_condition_gates
            && !cache_aware
            && ctx.control.is_none()
            && fusion_runtime_is_local(&ctx)
            && let Some(order) = full_linear_fusion_order(&plan)
            && let Some(admission_request) = AdmissionRequest::for_chain(
                &plan.nodes,
                ctx.memory_budget_gib,
                ctx.node_cpu_admission,
            )
        {
            return execute_fused_linear_plan(plan, ctx, order, admission_request, started).await;
        }

        let internal_fusion_groups = if stage_fusion
            && ctx.training_io_profiles.is_empty()
            && !has_condition_gates
            && !cache_aware
            && ctx.control.is_none()
            && fusion_runtime_is_local(&ctx)
        {
            internal_linear_fusion_groups(&plan, ctx.memory_budget_gib, ctx.node_cpu_admission)
        } else {
            HashMap::new()
        };
        let fused_internal_nodes: HashSet<NodeId> = internal_fusion_groups
            .values()
            .flat_map(|group| group.node_ids.iter().skip(1).copied())
            .collect();

        // The seed the run is bound to; every sub-plan it spawns is bound to it.
        let run_seed = plan.seed;
        // `mut`: runtime `Spawn` (PBT/TPE) extends the topo order at runtime.
        let mut order = plan.topo_order()?; // also the cycle check
        let view = plan.exec_view();
        let condition_gates: Vec<_> = view
            .condition_gates
            .iter()
            .map(|gate| (gate.condition, gate.target, gate.when))
            .collect();
        debug_assert_eq!(
            order.len(),
            view.nodes.len(),
            "topo_order must cover all nodes"
        );
        // PlanSpec validation gives a conditional plan one unambiguous data
        // terminal. Capture it before runtime `Spawn` appends unrelated nodes
        // to `order`; spawned work must never become the conditional result.
        let conditional_terminal = has_condition_gates.then(|| {
            *order
                .last()
                .expect("a compiled conditional plan is never empty")
        });
        let conditional_output_candidates = conditional_terminal.map(|terminal| {
            let mut ancestors = HashSet::new();
            let mut stack = vec![terminal];
            while let Some(node_id) = stack.pop() {
                if ancestors.insert(node_id) {
                    stack.extend(
                        view.edges
                            .iter()
                            .filter(|edge| edge.to == node_id)
                            .map(|edge| edge.from),
                    );
                }
            }
            ancestors
        });

        // node_idx = topo position (stable status key).
        let mut node_idx_of: HashMap<NodeId, u32> = HashMap::new();
        for (i, id) in order.iter().enumerate() {
            node_idx_of.insert(*id, i as u32);
        }

        // Adjacency + in-degrees.
        let mut indeg: HashMap<NodeId, usize> = HashMap::new();
        let mut succs: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in view.nodes {
            indeg.entry(node.id).or_insert(0);
            succs.entry(node.id).or_default();
        }
        for e in view.edges {
            *indeg.entry(e.to).or_insert(0) += 1;
            succs.entry(e.from).or_default().push(e.to);
        }
        let condition_by_target: HashMap<NodeId, (NodeId, bool)> = condition_gates
            .iter()
            .map(|&(condition, target, when)| (target, (condition, when)))
            .collect();
        let mut condition_targets: HashMap<NodeId, Vec<(NodeId, bool)>> = HashMap::new();
        for &(condition, target, when) in &condition_gates {
            condition_targets
                .entry(condition)
                .or_default()
                .push((target, when));
        }
        // A target is absent until its selector has completed with the matching
        // decision. Losing targets are placed in `pruned` with all data
        // descendants and therefore never enter this set.
        let mut enabled_condition_targets: HashSet<NodeId> = HashSet::new();
        let mut speculation: HashMap<NodeId, SpeculationState> = if speculation_runtime_enabled {
            speculation_candidates
                .iter()
                .copied()
                .filter(|target| condition_by_target.contains_key(target))
                .map(|target| (target, SpeculationState::Eligible))
                .collect()
        } else {
            HashMap::new()
        };
        let mut speculative_keys: HashMap<InvocationKey, NodeId> = HashMap::new();
        // Shadow every ordinary in-flight envelope even before its task reaches
        // post-cache admission. Optional speculation must leave this demand
        // untouched; entries disappear only when ordinary work completes or is
        // intentionally pruned.
        let mut ordinary_admission_demands: HashMap<NodeId, AdmissionRequest> = HashMap::new();

        let max_in_flight = ctx.max_in_flight;
        let deadline = ctx.deadline;
        // #4: pull the control policy out BEFORE prelude consumes ctx. `None`
        // → the watcher is never subscribed and the loop is byte-identical to
        // the pre-control path.
        let control = ctx.control.clone();
        let isolate_stage_failures = ctx.isolate_stage_failures;
        let continue_independent = ctx.failure_policy == FailurePolicy::ContinueIndependent;
        let Prelude {
            writer_handle,
            env,
            mut outputs,
            mut logical_outputs,
            mut content_outputs,
        } = prelude(ctx, &plan)?;

        // #4 runtime control state. `control_rx` is the live step stream the
        // coordinator watches between joins; `node_tokens` maps an in-flight
        // node to its kill token; `pruned` is the set of nodes a kill removed
        // from the schedule (the killed node + its descendants); they plus
        // `completed` must cover every node at the end.
        let mut control_rx: Option<broadcast::Receiver<StageEvent>> =
            control.as_ref().map(|_| env.status.subscribe());
        let mut node_tokens: HashMap<NodeId, KillSlot> = HashMap::new();
        // The coordinator does not otherwise keep the stage after spawn. Hold
        // one cheap `Arc<dyn StageDyn>` clone per in-flight node for both live
        // divergence checks and advisory-failure classification, keyed like
        // `node_tokens`, then drop it on completion/kill.
        let mut node_stages: HashMap<NodeId, Arc<dyn StageDyn>> = HashMap::new();
        // S1 race fix: per-node kill latch. A node is inserted here when the
        // coordinator issues a divergence kill for it (in `record_divergence_and_kill`)
        // and removed at its `StageEvent::StageRetrying` boundary (the new attempt
        // started) or on node removal. While flagged, the coordinator refuses to
        // re-issue a divergence kill — so the burst of stale buffered NaN steps a
        // diverging trainer emits before its subprocess is reaped cannot re-fire the
        // kill on a fresh, re-armed token of the next attempt. Plain coordinator-local
        // state (no lock): the coordinator seam is single-threaded. Empty without a
        // control policy, so the non-control path never touches it.
        let mut kill_flagged: HashSet<NodeId> = HashSet::new();

        // #4 runtime SPAWN (PBT/TPE) state. The original plan's nodes stay
        // borrowed through `view` (immutable for the whole run); nodes appended
        // at runtime live in `appended` (ids `orig_n + idx`), reached via
        // `node_at`. `all_edges` starts as the plan's edges and grows with each
        // injected sub-plan. `pending_spawns` is filled by the watcher inside
        // `select!` and DRAINED at the top of the loop (never mid-`select!`), so
        // schedule mutation only happens on the single-threaded coordinator seam.
        let orig_n = view.nodes.len();
        let mut appended: Vec<crate::framework::plan::PlanNode> = Vec::new();
        let mut all_edges: Vec<crate::framework::plan::PlanEdge> = view.edges.to_vec();
        let mut pending_spawns: Vec<PendingSpawn> = Vec::new();
        let mut spawns_total = 0usize;
        // Parents whose manifest-sized map children were allocated before the
        // producer started. Their ordinary completion seam must not inject a
        // second copy; the Pipeline result either publishes private children
        // or seeds these exact dormant nodes for ordinary fallback.
        let mut pipeline_reserved_parents: HashSet<NodeId> = HashSet::new();
        // A runtime pipeline probe may resolve the one-node child template and
        // then decline at a later collision/admission check. Retain that exact
        // immutable answer until ordinary fan-out is queued so cookbook
        // declaration/calibration callbacks still run once.
        let mut pipeline_fallback_profiles: HashMap<
            NodeId,
            HashMap<NodeId, ResolvedTrainingIoNode>,
        > = HashMap::new();
        // The killed nodes + their pruned descendants. `pruned.len()` (not a
        // parallel counter) is the accounting source of truth — it can't drift
        // out of sync with the set the spawn loop consults.
        let mut pruned: HashSet<NodeId> = HashSet::new();

        // Ready set = in-degree-0 nodes, ascending NodeId for
        // deterministic spawn order.
        let mut ready: BTreeSet<NodeId> = indeg
            .iter()
            .filter(|(id, d)| **d == 0 && !condition_by_target.contains_key(id))
            .map(|(id, _)| *id)
            .collect();

        // Single-flight: defer a ready node whose cache key matches one
        // already in flight, so duplicate-key fork nodes don't both burn
        // GPU — the deferred node hits the cache when the first finishes.
        // `inflight_keys` is the set of keys currently running (one node
        // each, by construction); `node_key_of` is the O(1) reverse lookup
        // for "which key did this finished node run under".
        let mut inflight_keys: HashSet<InvocationKey> = HashSet::new();
        let mut node_key_of: HashMap<NodeId, InvocationKey> = HashMap::new();
        let mut deferred: HashMap<InvocationKey, Vec<NodeId>> = HashMap::new();
        // ADR 0102 cache-aware scheduling state. `None` means a probed miss;
        // absence means unprobed. Prepared hits are cheap Arc clones rebuilt
        // for the current ready set and consumed by selected tasks.
        let mut cache_probes: HashMap<InvocationKey, Option<Arc<CacheHit>>> = HashMap::new();
        let mut prepared_cache_hits: HashMap<NodeId, Arc<CacheHit>> = HashMap::new();

        let mut join: tokio::task::JoinSet<SchedulerTaskResult> = tokio::task::JoinSet::new();
        let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut n_hits = 0usize;
        let mut n_misses = 0usize;
        let mut first_error: Option<PlanError> = None;
        let mut completed = 0usize;
        let mut warnings: Vec<StageWarning> = Vec::new();
        // Keep-going (#137): the nodes that failed, and how many of their
        // descendants were pruned unrun.
        let mut failed: Vec<(usize, String)> = Vec::new();
        let mut not_run = 0usize;

        // Pre-cancel: honour a token already fired before the first spawn.
        if env.cancel.is_cancelled() {
            env.status.emit(StageEvent::StageFailed {
                node_idx: 0,
                stage_name: "<cancelled>".into(),
                error: "plan cancelled before stage".into(),
                failure: None,
            });
            return Err(finish_writer_after_error(env, writer_handle, PlanError::Cancelled).await);
        }

        loop {
            // Plan-level deadline (D2): once past it, stop spawning new
            // nodes, cancel + drain the in-flight ones, report
            // DeadlineExceeded (a stage mid-run is bounded by its own
            // hard timeout).
            if first_error.is_none()
                && let Some(dl) = deadline
                && Instant::now() >= dl
            {
                first_error = Some(PlanError::DeadlineExceeded {
                    elapsed: started.elapsed(),
                });
                env.cancel.cancel();
            }
            // #4 SPAWN: drain runtime-injected sub-plans on the coordinator seam
            // BEFORE the spawn-ready loop, so newly-ready roots are scheduled
            // this iteration and the `in_flight == 0` termination check below
            // sees them. Stop injecting once failing (drop pending deltas).
            if first_error.is_none() && !pending_spawns.is_empty() {
                // Drain map_output shards (provenance_parent set) BEFORE
                // best-effort HPO spawns, so a soft HPO spawn can't claim the
                // last cap slot and force a wrong-answer shard to fail. Stable:
                // relative order within each group is preserved.
                pending_spawns.sort_by_key(|pending| pending.delta.provenance_parent.is_none());
                for pending in pending_spawns.drain(..) {
                    let PendingSpawn {
                        delta,
                        resolved_training_io,
                    } = pending;
                    let map_spawn = delta.provenance_parent.is_some();
                    if spawns_total >= MAX_RUNTIME_SPAWNS {
                        // A map_output shard hitting the cap is a WRONG ANSWER
                        // (a dropped element), so fail the plan loudly — unlike
                        // an HPO trial, which is best-effort and may be dropped.
                        if delta.provenance_parent.is_some() {
                            first_error = Some(PlanError::Other(format!(
                                "map fan-out exceeded the runtime spawn cap \
                                 ({MAX_RUNTIME_SPAWNS} nodes); a dropped shard would be a wrong answer"
                            )));
                            break;
                        }
                        tracing::warn!(
                            "runtime spawn cap {MAX_RUNTIME_SPAWNS} reached; dropping further HPO spawns"
                        );
                        break;
                    }
                    let inherited_partition = delta
                        .provenance_parent
                        .and_then(|parent| {
                            node_at(&view, &appended, orig_n, parent).partition.clone()
                        })
                        .or_else(|| {
                            view.nodes
                                .iter()
                                .chain(appended.iter())
                                .find_map(|node| node.partition.clone())
                        });
                    let spawn_label = delta.label.clone();
                    let order_before = order.len();
                    match inject_spawn(
                        delta,
                        resolved_training_io,
                        inherited_partition,
                        run_seed,
                        &env,
                        env.memory_budget_gib,
                        orig_n,
                        &mut appended,
                        &mut all_edges,
                        &mut order,
                        &mut node_idx_of,
                        &mut indeg,
                        &mut succs,
                        &mut ready,
                        &mut outputs,
                        &mut logical_outputs,
                    ) {
                        Ok(k) => {
                            spawns_total += k;
                            // Tell the policy which topo positions its spawn
                            // got, so it can attribute their steps (HPO trial
                            // bookkeeping); `order` grew by exactly these.
                            if let Some(policy) = control.as_ref() {
                                let nodes: Vec<(u32, &str)> = order[order_before..]
                                    .iter()
                                    .map(|gid| {
                                        (
                                            node_idx_of.get(gid).copied().unwrap_or(0),
                                            node_at(&view, &appended, orig_n, *gid).stage.name(),
                                        )
                                    })
                                    .collect();
                                policy.on_spawned(spawn_label.as_deref(), &nodes);
                            }
                        }
                        Err(SpawnInjectionError::TrainingIo(error)) => {
                            // A child profile/calibration refusal is an
                            // admission failure, not a best-effort HPO shape
                            // error. Succeeding after silently dropping that
                            // trial would make the admitted search differ from
                            // the executed search, so fail the plan before any
                            // child node reaches the ready set.
                            first_error = Some(error);
                            env.cancel.cancel();
                            break;
                        }
                        Err(SpawnInjectionError::Structural(error)) if map_spawn => {
                            // A malformed map shard is a wrong answer (one list
                            // element would disappear), so it is fatal just like
                            // the map spawn-cap path above.
                            first_error = Some(error);
                            env.cancel.cancel();
                            break;
                        }
                        Err(SpawnInjectionError::Structural(error)) => {
                            tracing::warn!("ignored malformed spawn delta: {error}");
                        }
                    }
                }
            }
            // Spawn ready nodes up to the in-flight cap (unless we're
            // already failing — then stop spawning and just drain).
            if first_error.is_none() {
                if cache_aware
                    && let Err(error) = refresh_cache_warm_hints(
                        &ready,
                        &pruned,
                        &view,
                        &appended,
                        orig_n,
                        &all_edges,
                        &logical_outputs,
                        &node_idx_of,
                        &env.job_dir,
                        env.cache.clone(),
                        env.bypass_cache,
                        &env.cancel,
                        deadline,
                        started,
                        &mut schedule_hints,
                        &mut cache_probes,
                        &mut prepared_cache_hits,
                    )
                    .await
                {
                    first_error.get_or_insert(error);
                    env.cancel.cancel();
                }
                while first_error.is_none()
                    && in_flight.load(std::sync::atomic::Ordering::Relaxed) < max_in_flight
                {
                    // A wide ready set can keep this loop busy across the plan
                    // deadline, and external cancellation can race the probe's
                    // final check. Check before readiness work, then again at
                    // the concrete dispatch/spawn boundaries below.
                    if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
                        first_error = Some(error);
                        env.cancel.cancel();
                        break;
                    }
                    // Cache-hit first when enabled, then user priority and
                    // critical path; ties retain historical smallest NodeId.
                    let Some(node_id) = next_ready(&ready, &schedule_hints) else {
                        break;
                    };
                    ready.remove(&node_id);
                    // #4: a node pruned by a KILL-on-NaN upstream must never be
                    // scheduled — its input can't materialize. (A pruned node
                    // can land in `ready` if it was already there when the kill
                    // happened; skip it here.)
                    if pruned.contains(&node_id) {
                        continue;
                    }
                    let node = node_at(&view, &appended, orig_n, node_id);
                    let node_partition = node.partition.clone();
                    let node_idx = node_idx_of[&node_id];
                    // Per-node kill slot: holds a child of the plan token,
                    // retained in `node_tokens` so the control watcher can fire
                    // it alone (and a divergence retry can re-arm it).
                    let node_cancel = KillSlot::new(env.cancel.child_token());
                    let mut task = match build_task(
                        node,
                        node_idx,
                        &all_edges,
                        &outputs,
                        &logical_outputs,
                        &content_outputs,
                        node_cancel.clone(),
                    ) {
                        Ok(t) => t,
                        Err(e) => {
                            // Surface the failure on the status channel
                            // (in-flight siblings keep emitting, so a
                            // silent build error would be conspicuous).
                            env.status.emit(StageEvent::StageFailed {
                                node_idx,
                                stage_name: node.stage.name().to_string(),
                                error: format!("{e}"),
                                failure: None,
                            });
                            first_error.get_or_insert(e);
                            env.cancel.cancel();
                            break;
                        }
                    };
                    // Ordinary work always wins. If an unrelated ready node has
                    // the same cache identity as private speculative work,
                    // cancel/drop the private copy before normal single-flight
                    // admission. A selected target will later reuse the ordinary
                    // cache transition instead of duplicating the computation.
                    let mut superseded_selected = None;
                    let mut supersession_cleanup_failure = None;
                    if let Some(spec_target) = speculative_keys.remove(&task.key)
                        && let Some(state) = speculation.get_mut(&spec_target)
                    {
                        match state {
                            SpeculationState::Running {
                                cancel,
                                disposition,
                            } => {
                                let was_selected = *disposition == SpeculationDisposition::Selected;
                                cancel.cancel();
                                *disposition = SpeculationDisposition::Superseded;
                                if was_selected {
                                    superseded_selected = Some(spec_target);
                                }
                            }
                            SpeculationState::Prepared(_) => {
                                let prepared =
                                    match std::mem::replace(state, SpeculationState::Declined) {
                                        SpeculationState::Prepared(prepared) => prepared,
                                        _ => unreachable!("matched prepared speculation state"),
                                    };
                                if let Err(failure) = prepared.discard() {
                                    supersession_cleanup_failure = Some(failure);
                                }
                            }
                            SpeculationState::Eligible
                            | SpeculationState::Declined
                            | SpeculationState::Rejected => {}
                        }
                    }
                    if let Some(failure) = supersession_cleanup_failure {
                        first_error = Some(plan_error_of(failure));
                        env.cancel.cancel();
                        break;
                    }
                    // A selected target was deliberately withheld from `ready`
                    // while its private attempt ran. If ordinary work takes
                    // ownership of the same key, put that target back into the
                    // normal single-flight path so it later consumes the
                    // ordinary cache transition instead of vanishing.
                    if let Some(target) = superseded_selected
                        && enabled_condition_targets.contains(&target)
                        && indeg.get(&target).copied() == Some(0)
                        && !pruned.contains(&target)
                    {
                        ready.insert(target);
                    }
                    // Single-flight: if this exact key is already running,
                    // defer until it completes (then it cache-hits).
                    if inflight_keys.contains(&task.key) {
                        deferred.entry(task.key).or_default().push(node_id);
                        continue;
                    }
                    task.prepared_cache_hit = prepared_cache_hits.remove(&node_id);
                    let mut pipeline_launch = None;
                    if control.is_none()
                        // Force-recompute may intentionally overwrite a warm
                        // cache entry. Keep that path ordinary so cancellation
                        // rollback can never delete prior canonical state.
                        && !env.bypass_cache
                        // The coordinator counts the parent only after this
                        // branch. Pipeline overlap also runs one private child,
                        // so reserve two logical task slots in addition to
                        // every sibling already in flight.
                        && in_flight
                            .load(std::sync::atomic::Ordering::Relaxed)
                            .saturating_add(2)
                            <= max_in_flight
                        && ready.is_empty()
                        && task.prepared_cache_hit.is_none()
                        && let Some(expansion) = plan
                            .expansions()
                            .iter()
                            .find(|expansion| expansion.parent == node_id && expansion.pipeline)
                            .cloned()
                    {
                        let cache_cold = env.bypass_cache
                            || matches!(
                                cache_presence_probe_off_thread(env.cache.clone(), task.key).await,
                                Ok(Ok(false))
                            );
                        if cache_cold {
                            match try_prepare_pipeline_launch(
                                &mut task,
                                &expansion,
                                PipelineLaunchContext {
                                    inherited_partition: node_partition,
                                    env: &env,
                                    orig_n,
                                    appended_len: appended.len(),
                                    order_len: order.len(),
                                    inflight_keys: &inflight_keys,
                                    spawn_capacity: MAX_RUNTIME_SPAWNS.saturating_sub(spawns_total),
                                },
                            ) {
                                Ok(PipelineLaunchDecision::Launch(launch)) => {
                                    for child in &launch.children {
                                        inflight_keys.insert(child.key);
                                        node_key_of.insert(child.node.id, child.key);
                                    }
                                    pipeline_reserved_parents.insert(node_id);
                                    pipeline_launch = Some(launch);
                                }
                                Ok(PipelineLaunchDecision::ResolvedFallback(profiles)) => {
                                    debug_assert!(
                                        pipeline_fallback_profiles
                                            .insert(node_id, profiles)
                                            .is_none(),
                                        "one parent may have only one resolved pipeline fallback"
                                    );
                                }
                                Ok(PipelineLaunchDecision::Declined) => {}
                                Err(
                                    SpawnInjectionError::TrainingIo(error)
                                    | SpawnInjectionError::Structural(error),
                                ) => {
                                    first_error = Some(error);
                                    env.cancel.cancel();
                                    break;
                                }
                            }
                        }
                    }
                    inflight_keys.insert(task.key);
                    node_key_of.insert(node_id, task.key);
                    // Retain the kill token only for an actually-spawned node
                    // (a deferred node `continue`s above; its token is dropped
                    // and a fresh one is built when it re-enters `ready`).
                    node_tokens.insert(node_id, node_cancel);
                    // Retain unconditionally: the control watcher uses it for
                    // divergence checks, and the completion path uses it to
                    // preserve advisory-stage semantics even when conditional
                    // control forced the parallel executor without a policy.
                    node_stages.insert(node_id, task.stage.clone());

                    let env_c = env.clone();
                    if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
                        first_error = Some(error);
                        env.cancel.cancel();
                        break;
                    }
                    if speculation_runtime_enabled {
                        match AdmissionRequest::for_task(&task, &env) {
                            Ok(request) => {
                                ordinary_admission_demands.insert(node_id, request);
                            }
                            Err(error) => {
                                first_error = Some(PlanError::Other(error));
                                env.cancel.cancel();
                                break;
                            }
                        }
                    }
                    if let Some(launch) = pipeline_launch {
                        let extra = PipelineInFlightExtra::reserve(in_flight.clone());
                        join.spawn(async move {
                            let _extra = extra;
                            SchedulerTaskResult::Pipeline(
                                run_pipeline_parent(task, env_c, launch, deadline, started).await,
                            )
                        });
                    } else if let Some(group) = internal_fusion_groups.get(&node_id).cloned() {
                        let remaining = group
                            .node_ids
                            .iter()
                            .skip(1)
                            .map(|id| (view.nodes[*id as usize].clone(), node_idx_of[id]))
                            .collect();
                        join.spawn(
                            run_fused_group(
                                task,
                                remaining,
                                env_c,
                                group.admission,
                                deadline,
                                started,
                            )
                            .map(SchedulerTaskResult::Ordinary),
                        );
                    } else {
                        join.spawn(
                            async move { run_node(task, env_c).await.map(|outcome| vec![outcome]) }
                                .map(SchedulerTaskResult::Ordinary),
                        );
                    }
                    in_flight.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }

            // Speculation is strictly opportunistic: ordinary ready work is
            // offered first, and only a task slot still spare after exhausting
            // that ready set may host a data-ready private candidate. The
            // optimizer witness is necessary but runtime admission/cache state
            // may still decline without changing plan semantics.
            if first_error.is_none()
                && in_flight.load(std::sync::atomic::Ordering::Relaxed) < max_in_flight
            {
                let candidate = speculation_candidates.iter().copied().find(|target| {
                    matches!(speculation.get(target), Some(SpeculationState::Eligible))
                        && indeg.get(target).copied() == Some(0)
                        && !pruned.contains(target)
                        && !enabled_condition_targets.contains(target)
                });
                if let Some(target) = candidate {
                    let node = node_at(&view, &appended, orig_n, target);
                    let node_idx = node_idx_of[&target];
                    let cancel = env.cancel.child_token();
                    let task = build_task(
                        node,
                        node_idx,
                        &all_edges,
                        &outputs,
                        &logical_outputs,
                        &content_outputs,
                        KillSlot::new(cancel.clone()),
                    );
                    match task {
                        Err(_) => {
                            speculation.insert(target, SpeculationState::Declined);
                        }
                        Ok(task)
                            if inflight_keys.contains(&task.key)
                                || speculative_keys.contains_key(&task.key) =>
                        {
                            speculation.insert(target, SpeculationState::Declined);
                        }
                        // With host admission (#138) a speculative lease would
                        // bypass the host's ledger: decline.
                        Ok(_) if env.host_admission.is_some() => {
                            speculation.insert(target, SpeculationState::Declined);
                        }
                        Ok(task) => {
                            let key = task.key;
                            let Ok(request) = AdmissionRequest::for_task(&task, &env) else {
                                speculation.insert(target, SpeculationState::Declined);
                                continue;
                            };
                            if !admission_is_spare_after_ordinary(
                                &request,
                                &ordinary_admission_demands,
                                &env.resources,
                                env.gpu.as_ref(),
                                env.memory.as_ref(),
                            ) {
                                speculation.insert(target, SpeculationState::Declined);
                                continue;
                            }
                            let cache_cold = env.bypass_cache
                                || matches!(
                                    cache_presence_probe_off_thread(env.cache.clone(), key).await,
                                    Ok(Ok(false))
                                );
                            if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
                                speculation.insert(target, SpeculationState::Declined);
                                first_error = Some(error);
                                env.cancel.cancel();
                                continue;
                            }
                            if !cache_cold {
                                speculation.insert(target, SpeculationState::Declined);
                            } else if let Some(lease) = try_preacquire_admission(&request, &env) {
                                let scratch_root = env.job_dir.join(".speculation").join(format!(
                                    "{target}-{}-{}",
                                    key.to_hex(),
                                    SPECULATION_NONCE.fetch_add(1, AtomicOrdering::Relaxed)
                                ));
                                speculation.insert(
                                    target,
                                    SpeculationState::Running {
                                        cancel: cancel.clone(),
                                        disposition: SpeculationDisposition::Pending,
                                    },
                                );
                                speculative_keys.insert(key, target);
                                let env_c = env.clone();
                                join.spawn(async move {
                                    let result =
                                        match std::panic::AssertUnwindSafe(prepare_speculative(
                                            task,
                                            env_c,
                                            cancel,
                                            lease,
                                            scratch_root,
                                        ))
                                        .catch_unwind()
                                        .await
                                        {
                                            Ok(result) => result.map(Box::new),
                                            Err(_) => Err(NodeFailure::Other(format!(
                                                "speculative node task panicked for target {target}"
                                            ))),
                                        };
                                    SchedulerTaskResult::Speculative {
                                        target,
                                        key,
                                        result,
                                    }
                                });
                                in_flight.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                speculation.insert(target, SpeculationState::Declined);
                            }
                        }
                    }
                }
            }

            if in_flight.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                break; // nothing running and nothing spawnable → done
            }

            // Await the next completed node. With a control policy set (#4),
            // concurrently watch the live StageStep stream and apply runtime
            // graph control (KILL-on-NaN) on the SAME coordinator thread, so a
            // kill decision can never race the FW-2 promote / scheduler state.
            // With no policy, this is a plain `join_next` → byte-identical.
            let joined = match control_rx.as_mut() {
                None => join.join_next().await,
                Some(rx) => {
                    loop {
                        tokio::select! {
                            // `biased`: always make scheduling progress first —
                            // a completed node takes priority over a step event.
                            biased;
                            j = join.join_next() => break j,
                            ev = rx.recv() => {
                                match ev {
                                    Ok(StageEvent::StageStep { node_idx, stage_name, update }) => {
                                        if let Some(policy) = control.as_ref() {
                                            let m = StepMetrics {
                                                node_idx,
                                                stage_name: &stage_name,
                                                update: &update,
                                            };
                                            // Resolve the emitting node id once: topo idx → node id.
                                            let nid = order.get(node_idx as usize).copied();
                                            // S1 / P7: consult the EMITTING node's
                                            // `Stage::divergence_check` IN ADDITION to the policy.
                                            // A domain-aware threshold (loss > k·EMA, grad spike)
                                            // is a divergence too — same kill + retry path as a
                                            // `KillBranch`. This is the ONLY invocation site of
                                            // `divergence_check` (it was previously dead code).
                                            let stage_diverged = nid
                                                .and_then(|n| node_stages.get(&n))
                                                .map(|s| s.divergence_check(&update))
                                                .unwrap_or(false);
                                            match policy.on_step(&m) {
                                                // A stage-side divergence still kills even if the
                                                // policy said Continue (e.g. the default null policy
                                                // is never wired, but KillOnNaN's Continue + a
                                                // threshold override must still fire).
                                                Control::Continue if stage_diverged => {
                                                    record_divergence_and_kill(
                                                        nid, node_idx, &stage_name, &update,
                                                        &node_tokens, &mut kill_flagged, &env,
                                                    );
                                                }
                                                Control::Continue => {}
                                                // A `KillBranch` on a DIVERGED step (non-finite
                                                // metric, or the stage's own `divergence_check`)
                                                // is a divergence kill: record it + cancel the
                                                // token so `run_node` retries it (auto-resume).
                                                Control::KillBranch
                                                    if stage_diverged || m.has_non_finite() =>
                                                {
                                                    record_divergence_and_kill(
                                                        nid, node_idx, &stage_name, &update,
                                                        &node_tokens, &mut kill_flagged, &env,
                                                    );
                                                }
                                                // Any other `KillBranch` is the documented
                                                // branch prune: HPO early stopping (ASHA /
                                                // median / percentile / PBT cull) kills a
                                                // HEALTHY trial whose metric is finite. Routing
                                                // it through the divergence path turned every
                                                // early stop into a retry and then a terminal
                                                // `Diverged` that failed the whole HPO job.
                                                Control::KillBranch => {
                                                    prune_kill(nid, &node_tokens, &kill_flagged);
                                                }
                                                // Queue the delta; it is injected at
                                                // the top of the loop (never mid-select!).
                                                // The QUEUE is capped so a runaway policy
                                                // can't grow it unbounded between joins.
                                                Control::Spawn(delta) if first_error.is_none() => {
                                                    if spawns_total + pending_spawns.len()
                                                        < MAX_RUNTIME_SPAWNS
                                                    {
                                                        pending_spawns.push(PendingSpawn {
                                                            delta: *delta,
                                                            resolved_training_io: None,
                                                        });
                                                    } else {
                                                        tracing::warn!(
                                                            "runtime spawn cap reached; dropping a Spawn from node {node_idx}"
                                                        );
                                                    }
                                                }
                                                // Already failing → drain to exit; don't
                                                // queue a delta the drain would just drop.
                                                Control::Spawn(_) => {}
                                            }
                                        }
                                    }
                                    // S1 race fix: a node's `StageRetrying` is the
                                    // ATTEMPT BOUNDARY — `run_node` emits it right
                                    // before it re-arms the kill slot and `continue`s
                                    // into the next attempt. Clear the kill latch so
                                    // the node is killable again ONLY once its NEW
                                    // attempt has actually begun. The single broadcast
                                    // preserves emission order and `run_node` joins the
                                    // stage's stdout reader before emitting this event,
                                    // so ALL of the prior attempt's stale NaN StageSteps
                                    // precede this in the stream and are already
                                    // consumed-and-skipped (the latch was set) — no
                                    // straggler step can clear-then-refire the kill.
                                    Ok(StageEvent::StageRetrying { node_idx, .. }) => {
                                        if let Some(&nid) = order.get(node_idx as usize) {
                                            kill_flagged.remove(&nid);
                                        }
                                    }
                                    // Lifecycle echoes + step-gap markers: ignored
                                    // by the watcher (the writer owns those).
                                    Ok(_) => {}
                                    // Dropped step spam under load is fine: divergence
                                    // PERSISTS (a NaN loss stays NaN), so a kill signal
                                    // dropped on lag re-arrives on the very next step —
                                    // it is not a single-shot edge (see KillOnNaN docs).
                                    //
                                    // But the divergence latch's CLEAR signal
                                    // (`StageRetrying`) also rides this lossy broadcast.
                                    // Under sustained backpressure that overran the ring, a
                                    // node's `StageRetrying` boundary could be evicted
                                    // before we reach it — wedging `kill_flagged` SET, which
                                    // would silently disable the divergence kill for that
                                    // node's NEXT attempt. A `Lagged` reliably co-occurs
                                    // with exactly that overrun, so clear the latch
                                    // defensively. This cannot resurrect the stale-refire
                                    // race: the dropped events were the OLDEST (the prior
                                    // attempt's stale NaN steps), so no straggler survives
                                    // the lag to spuriously re-kill a healthy attempt —
                                    // re-killing now requires a SUBSEQUENTLY-OBSERVED
                                    // non-finite step, which is by definition the current
                                    // attempt genuinely diverging.
                                    Err(broadcast::error::RecvError::Lagged(_)) => {
                                        kill_flagged.clear();
                                    }
                                    // The hub Sender lives in `env` for the whole
                                    // run, so Closed cannot occur before the drain
                                    // below; treat defensively as "stop watching".
                                    Err(broadcast::error::RecvError::Closed) => {
                                        break join.join_next().await;
                                    }
                                }
                                // Loop back to keep awaiting a completed node.
                            }
                        }
                    }
                }
            };
            in_flight.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            let completion = match joined {
                Some(Ok(completion)) => completion,
                Some(Err(join_err)) => {
                    // Task panicked. Record as the first error, cancel.
                    first_error
                        .get_or_insert(PlanError::Other(format!("node task panicked: {join_err}")));
                    env.cancel.cancel();
                    continue;
                }
                None => break,
            };
            let res = match completion {
                SchedulerTaskResult::Ordinary(result) => result,
                SchedulerTaskResult::Pipeline(result) => match result {
                    Err(failure) => Err(failure),
                    Ok(mut pipeline) => (|| -> Result<Vec<NodeOutcome>, NodeFailure> {
                        let parent_id = pipeline.parent.node_id;
                        // The producer task may finish at the same instant as a
                        // plan deadline/external cancellation. Private spill
                        // state is still disposable here; reject it before any
                        // dormant child topology or canonical output becomes
                        // visible.
                        if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
                            let cleanup =
                                pipeline.prepared.take().map_or(Ok(()), |mut prepared| {
                                    discard_pipeline_prepared(&mut prepared)
                                });
                            return match cleanup {
                                Ok(()) => Err(NodeFailure::Plan(error)),
                                Err(failure) => Err(failure),
                            };
                        }
                        let Some(spilled) = pipeline.prepared.take() else {
                            // No private batch survived validation. Abandon
                            // every predicted key through the full
                            // single-flight wake-up seam before recomputing
                            // canonical identities from the authoritative list.
                            for child in &pipeline.children {
                                abandon_inflight_key(
                                    child.node.id,
                                    child.key,
                                    &mut inflight_keys,
                                    &mut node_key_of,
                                    &mut deferred,
                                    &mut cache_probes,
                                    &mut prepared_cache_hits,
                                    &mut ready,
                                    &pruned,
                                );
                            }

                            let actual_len = pipeline.elements.len();
                            if actual_len > pipeline.spawn_capacity {
                                pipeline_reserved_parents.remove(&parent_id);
                                return Err(NodeFailure::Plan(PlanError::Other(format!(
                                    "map fan-out exceeded the runtime spawn cap \
                                     ({MAX_RUNTIME_SPAWNS} nodes); a dropped shard would be a wrong answer"
                                ))));
                            }
                            let prototype =
                                pipeline.children.first().cloned().ok_or_else(|| {
                                    NodeFailure::Other(
                                        "non-empty pipeline manifest reserved no child template"
                                            .into(),
                                    )
                                })?;
                            let base_id = prototype.node.id;
                            let base_idx = prototype.node_idx;
                            let profile_prototype = pipeline
                                .profiles
                                .first()
                                .map(|(_, selected)| selected.clone());
                            pipeline.children = (0..actual_len)
                                .map(|index| {
                                    let offset = index as NodeId;
                                    let mut child = prototype.clone();
                                    child.node.id = base_id + offset;
                                    child.node_idx = base_idx + offset;
                                    child.input_logical =
                                        map_element_logical(&pipeline.parent.logical, index);
                                    child.key = node_cache_key(&child.node, child.input_logical);
                                    child
                                })
                                .collect();
                            pipeline.profiles =
                                profile_prototype.map_or_else(Vec::new, |selected| {
                                    pipeline
                                        .children
                                        .iter()
                                        .map(|child| (child.node.id, selected.clone()))
                                        .collect()
                                });
                            let children = commit_pipeline_children(
                                PreparedPipelineChildren {
                                    children: pipeline.children,
                                    profiles: pipeline.profiles,
                                },
                                &env,
                                &mut appended,
                                &mut order,
                                &mut node_idx_of,
                                &mut indeg,
                                &mut succs,
                            )
                            .map_err(|error| match error {
                                SpawnInjectionError::Structural(error)
                                | SpawnInjectionError::TrainingIo(error) => {
                                    NodeFailure::Plan(error)
                                }
                            })?;
                            spawns_total += children.len();
                            for (child, element) in children.iter().zip(pipeline.elements) {
                                outputs.insert(child.node.id, element);
                                logical_outputs.insert(child.node.id, child.input_logical);
                                ready.insert(child.node.id);
                            }
                            return Ok(vec![pipeline.parent]);
                        };
                        let mut spilled = VecDeque::from(spilled);

                        // `parent.output` retains the authoritative ListOf just
                        // as ordinary fan-out does. The separately decoded
                        // element vector was needed only for manifest/input
                        // validation in `run_pipeline_parent`; release it before
                        // child outputs begin accumulating so publication
                        // replaces input residency instead of retaining both
                        // complete batches.
                        drop(std::mem::take(&mut pipeline.elements));

                        // Validate every private payload before committing the
                        // dynamic nodes, but drop each decoded record before
                        // opening the next. This preserves ordinary fallback
                        // for pre-publication corruption without retaining an
                        // O(manifest cardinality) duplicate batch outside the
                        // canonical output map.
                        let load_failure = spilled
                            .iter()
                            .find_map(|child| child.validate_payload().err());
                        if let Some(load_failure) = load_failure {
                            for child in &pipeline.children {
                                abandon_inflight_key(
                                    child.node.id,
                                    child.key,
                                    &mut inflight_keys,
                                    &mut node_key_of,
                                    &mut deferred,
                                    &mut cache_probes,
                                    &mut prepared_cache_hits,
                                    &mut ready,
                                    &pruned,
                                );
                            }
                            pipeline_reserved_parents.remove(&parent_id);
                            let mut remaining = Vec::from(spilled);
                            discard_pipeline_prepared(&mut remaining)?;
                            allow_pipeline_load_fallback(load_failure)?;
                            pipeline_fallback_profiles
                                .insert(parent_id, local_pipeline_profiles(&pipeline.profiles));
                            Ok(vec![pipeline.parent])
                        } else {
                            // Validation is synchronous and may be substantial.
                            // Recheck immediately before topology commit;
                            // cancellation during validation must not publish a
                            // canonical child.
                            if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
                                for child in &pipeline.children {
                                    abandon_inflight_key(
                                        child.node.id,
                                        child.key,
                                        &mut inflight_keys,
                                        &mut node_key_of,
                                        &mut deferred,
                                        &mut cache_probes,
                                        &mut prepared_cache_hits,
                                        &mut ready,
                                        &pruned,
                                    );
                                }
                                pipeline_reserved_parents.remove(&parent_id);
                                let mut remaining = Vec::from(spilled);
                                return match discard_pipeline_prepared(&mut remaining) {
                                    Ok(()) => Err(NodeFailure::Plan(error)),
                                    Err(failure) => Err(failure),
                                };
                            }
                            let child_count = pipeline.children.len();
                            let committed = commit_pipeline_children(
                                PreparedPipelineChildren {
                                    children: pipeline.children,
                                    profiles: pipeline.profiles,
                                },
                                &env,
                                &mut appended,
                                &mut order,
                                &mut node_idx_of,
                                &mut indeg,
                                &mut succs,
                            );
                            if let Err(error) = committed {
                                let mut remaining = Vec::from(spilled);
                                discard_pipeline_prepared(&mut remaining)?;
                                let error = match error {
                                    SpawnInjectionError::Structural(error)
                                    | SpawnInjectionError::TrainingIo(error) => error,
                                };
                                return Err(NodeFailure::Plan(error));
                            }
                            spawns_total += child_count;
                            let mut outcomes = Vec::with_capacity(child_count + 1);
                            outcomes.push(pipeline.parent);
                            while !spilled.is_empty() {
                                if let Some(error) = plan_stop_error(deadline, started, &env.cancel)
                                {
                                    let mut remaining = Vec::from(spilled);
                                    return match discard_pipeline_prepared(&mut remaining) {
                                        Ok(()) => Err(NodeFailure::Plan(error)),
                                        Err(failure) => Err(failure),
                                    };
                                }
                                let child = spilled
                                    .pop_front()
                                    .expect("pipeline spill queue was non-empty");
                                // The prevalidation pass makes corruption here
                                // an integrity failure after topology commit,
                                // not an optional fallback. Rehydrate only this
                                // child so resident private payload stays O(1).
                                let prepared = match child.into_resident() {
                                    Ok(prepared) => prepared,
                                    Err(failure) => {
                                        let mut remaining = Vec::from(spilled);
                                        discard_pipeline_prepared(&mut remaining)?;
                                        return Err(failure);
                                    }
                                };
                                let child_id = prepared.node_id;
                                match publish_speculative(prepared, &env, deadline, started, true) {
                                    Ok(outcome) if outcome.node_id == child_id => {
                                        outcomes.push(outcome);
                                    }
                                    Ok(outcome) => {
                                        let mut remaining = Vec::from(spilled);
                                        discard_pipeline_prepared(&mut remaining)?;
                                        return Err(NodeFailure::Other(format!(
                                            "pipeline child publication changed node id {child_id} to {}",
                                            outcome.node_id
                                        )));
                                    }
                                    Err(failure) => {
                                        let mut remaining = Vec::from(spilled);
                                        discard_pipeline_prepared(&mut remaining)?;
                                        return Err(failure);
                                    }
                                }
                            }
                            Ok(outcomes)
                        }
                    })(),
                },
                SchedulerTaskResult::Speculative {
                    target,
                    key,
                    result,
                } => {
                    let state = speculation
                        .remove(&target)
                        .unwrap_or(SpeculationState::Declined);
                    match state {
                        SpeculationState::Running {
                            disposition: SpeculationDisposition::Pending,
                            ..
                        } => match result {
                            Ok(prepared) => {
                                speculation.insert(target, SpeculationState::Prepared(prepared));
                                continue;
                            }
                            Err(failure @ NodeFailure::SpeculationCleanup { .. }) => {
                                if speculative_keys.get(&key).copied() == Some(target) {
                                    speculative_keys.remove(&key);
                                }
                                Err(failure)
                            }
                            Err(_) => {
                                if speculative_keys.get(&key).copied() == Some(target) {
                                    speculative_keys.remove(&key);
                                }
                                speculation.insert(target, SpeculationState::Declined);
                                continue;
                            }
                        },
                        SpeculationState::Running {
                            disposition: SpeculationDisposition::Selected,
                            ..
                        } => {
                            if speculative_keys.get(&key).copied() == Some(target) {
                                speculative_keys.remove(&key);
                            }
                            match result {
                                Ok(prepared) => {
                                    if let Some(error) =
                                        plan_stop_error(deadline, started, &env.cancel)
                                    {
                                        match prepared.discard() {
                                            Ok(()) => Err(NodeFailure::Plan(error)),
                                            Err(failure) => Err(failure),
                                        }
                                    } else {
                                        match publish_speculative(
                                            *prepared, &env, deadline, started, false,
                                        ) {
                                            Ok(outcome) => {
                                                node_key_of.insert(target, key);
                                                Ok(vec![outcome])
                                            }
                                            Err(error) => Err(error),
                                        }
                                    }
                                }
                                Err(failure @ NodeFailure::SpeculationCleanup { .. }) => {
                                    Err(failure)
                                }
                                Err(_) => {
                                    speculation.insert(target, SpeculationState::Declined);
                                    if indeg.get(&target).copied() == Some(0)
                                        && !pruned.contains(&target)
                                    {
                                        ready.insert(target);
                                    }
                                    continue;
                                }
                            }
                        }
                        SpeculationState::Running {
                            disposition: SpeculationDisposition::Rejected,
                            ..
                        }
                        | SpeculationState::Rejected => {
                            if speculative_keys.get(&key).copied() == Some(target) {
                                speculative_keys.remove(&key);
                            }
                            speculation.insert(target, SpeculationState::Rejected);
                            match discard_speculation_result(result) {
                                Ok(()) => continue,
                                Err(failure) => Err(failure),
                            }
                        }
                        SpeculationState::Running {
                            disposition: SpeculationDisposition::Superseded,
                            ..
                        } => {
                            if speculative_keys.get(&key).copied() == Some(target) {
                                speculative_keys.remove(&key);
                            }
                            speculation.insert(target, SpeculationState::Declined);
                            match discard_speculation_result(result) {
                                Ok(()) => continue,
                                Err(failure) => Err(failure),
                            }
                        }
                        SpeculationState::Prepared(prepared) => {
                            if speculative_keys.get(&key).copied() == Some(target) {
                                speculative_keys.remove(&key);
                            }
                            let retained_cleanup = prepared.discard();
                            let result_cleanup = discard_speculation_result(result);
                            match retained_cleanup.and(result_cleanup) {
                                Ok(()) => continue,
                                Err(failure) => Err(failure),
                            }
                        }
                        SpeculationState::Eligible | SpeculationState::Declined => {
                            if speculative_keys.get(&key).copied() == Some(target) {
                                speculative_keys.remove(&key);
                            }
                            match discard_speculation_result(result) {
                                Ok(()) => continue,
                                Err(failure) => Err(failure),
                            }
                        }
                    }
                }
            };

            match res {
                Ok(outcomes) => {
                    let mut outcomes = VecDeque::from(outcomes);
                    while let Some(outcome) = outcomes.pop_front() {
                        ordinary_admission_demands.remove(&outcome.node_id);
                        completed += 1;
                        let was_cache_hit = outcome.cache_hit;
                        if was_cache_hit {
                            n_hits += 1;
                        } else {
                            n_misses += 1;
                        }
                        // Token no longer needed once the node is done (#4).
                        node_tokens.remove(&outcome.node_id);
                        // S1: drop the stage handle alongside (no leak across nodes).
                        node_stages.remove(&outcome.node_id);
                        // S1 race fix: clear any leftover kill latch. A
                        // divergence-then-recovered node was flagged on each diverging
                        // attempt and cleared at the following `StageRetrying`; the
                        // successful attempt set no flag, so this is usually a no-op —
                        // but the explicit remove keeps the set from leaking across
                        // nodes regardless of the per-attempt history.
                        kill_flagged.remove(&outcome.node_id);
                        // O(1) reverse lookup of the key this node ran under.
                        let key = node_key_of.remove(&outcome.node_id);
                        outputs.insert(outcome.node_id, outcome.output);
                        logical_outputs.insert(outcome.node_id, outcome.logical);
                        content_outputs.insert(outcome.node_id, outcome.content_id);

                        // Release any nodes deferred behind this key — they
                        // can now cache-hit. Re-add them to the ready set.
                        if let Some(k) = key {
                            // Completion is the only relevant cache transition for
                            // this exact key. Always invalidate it: even a cache hit
                            // may have raced a prior scheduling miss, and retaining
                            // that stale `None` could misorder or remotely dispatch
                            // a same-key waiter. Unrelated keys remain memoized.
                            cache_probes.remove(&k);
                            inflight_keys.remove(&k);
                            if let Some(waiters) = deferred.remove(&k) {
                                for w in waiters {
                                    ready.insert(w);
                                }
                            }
                        }

                        // Decrement successors' in-degrees; newly-zero → ready.
                        if first_error.is_none()
                            && let Some(ss) = succs.get(&outcome.node_id)
                        {
                            for &s in ss {
                                if let Some(d) = indeg.get_mut(&s) {
                                    *d -= 1;
                                    let condition_allows = !condition_by_target.contains_key(&s)
                                        || enabled_condition_targets.contains(&s);
                                    if *d == 0
                                        && condition_allows
                                        && !fused_internal_nodes.contains(&s)
                                    {
                                        ready.insert(s);
                                    }
                                }
                            }
                        }

                        // Resolve boolean control only after the selector's
                        // ordinary artifact has been published. A matching
                        // target becomes schedulable once its data inputs are
                        // ready; a losing target and every data descendant are
                        // accounted as pruned without running or emitting a
                        // lifecycle event. The control relation never enters
                        // `all_edges`, `build_task`, or the node cache key.
                        if first_error.is_none()
                            && let Some(targets) = condition_targets.get(&outcome.node_id)
                        {
                            let decision = outputs
                                .get(&outcome.node_id)
                                .cloned()
                                .expect("completed selector output was just inserted")
                                .into_typed::<BranchDecision>();
                            match decision {
                                Ok(decision) => {
                                    for &(target, when) in targets {
                                        if decision.value == when {
                                            enabled_condition_targets.insert(target);
                                            let mut schedule_ordinary = true;
                                            if let Some(state) = speculation.remove(&target) {
                                                match state {
                                                    SpeculationState::Prepared(prepared) => {
                                                        let key = prepared.key;
                                                        if speculative_keys.get(&key).copied()
                                                            == Some(target)
                                                        {
                                                            speculative_keys.remove(&key);
                                                        }
                                                        if let Some(error) = plan_stop_error(
                                                            deadline,
                                                            started,
                                                            &env.cancel,
                                                        ) {
                                                            first_error =
                                                                Some(match prepared.discard() {
                                                                    Ok(()) => error,
                                                                    Err(failure) => {
                                                                        plan_error_of(failure)
                                                                    }
                                                                });
                                                            env.cancel.cancel();
                                                            break;
                                                        }
                                                        match publish_speculative(
                                                            *prepared, &env, deadline, started,
                                                            false,
                                                        ) {
                                                            Ok(outcome) => {
                                                                node_key_of.insert(target, key);
                                                                outcomes.push_back(outcome);
                                                                schedule_ordinary = false;
                                                            }
                                                            Err(error) => {
                                                                first_error =
                                                                    Some(plan_error_of(error));
                                                                env.cancel.cancel();
                                                                break;
                                                            }
                                                        }
                                                    }
                                                    SpeculationState::Running {
                                                        cancel,
                                                        disposition: SpeculationDisposition::Pending,
                                                    } => {
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Running {
                                                                cancel,
                                                                disposition:
                                                                    SpeculationDisposition::Selected,
                                                            },
                                                        );
                                                        schedule_ordinary = false;
                                                    }
                                                    SpeculationState::Running {
                                                        cancel,
                                                        disposition,
                                                    } => {
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Running {
                                                                cancel,
                                                                disposition,
                                                            },
                                                        );
                                                        schedule_ordinary = disposition
                                                            == SpeculationDisposition::Superseded;
                                                    }
                                                    SpeculationState::Eligible
                                                    | SpeculationState::Declined
                                                    | SpeculationState::Rejected => {
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Declined,
                                                        );
                                                    }
                                                }
                                            }
                                            if schedule_ordinary
                                                && indeg.get(&target).copied() == Some(0)
                                                && !pruned.contains(&target)
                                            {
                                                ready.insert(target);
                                            }
                                        } else {
                                            if let Some(state) = speculation.remove(&target) {
                                                match state {
                                                    SpeculationState::Running {
                                                        cancel, ..
                                                    } => {
                                                        cancel.cancel();
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Running {
                                                                cancel,
                                                                disposition:
                                                                    SpeculationDisposition::Rejected,
                                                            },
                                                        );
                                                    }
                                                    SpeculationState::Prepared(prepared) => {
                                                        let key = prepared.key;
                                                        if speculative_keys.get(&key).copied()
                                                            == Some(target)
                                                        {
                                                            speculative_keys.remove(&key);
                                                        }
                                                        if let Err(failure) = prepared.discard() {
                                                            first_error =
                                                                Some(plan_error_of(failure));
                                                            env.cancel.cancel();
                                                            break;
                                                        }
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Rejected,
                                                        );
                                                    }
                                                    SpeculationState::Eligible
                                                    | SpeculationState::Declined
                                                    | SpeculationState::Rejected => {
                                                        speculation.insert(
                                                            target,
                                                            SpeculationState::Rejected,
                                                        );
                                                    }
                                                }
                                            }
                                            let reason = format!(
                                                "condition node {} resolved to {}, expected {}",
                                                outcome.node_id, decision.value, when
                                            );
                                            let mut stack = vec![target];
                                            while let Some(node_id) = stack.pop() {
                                                if pruned.insert(node_id) {
                                                    ready.remove(&node_id);
                                                    // Graph-input nodes are pre-seeded with their
                                                    // INPUT envelope under the same id. Remove it
                                                    // when the branch is rejected so final-output
                                                    // selection cannot mistake an unexecuted root's
                                                    // unit input for a produced artifact.
                                                    outputs.remove(&node_id);
                                                    logical_outputs.remove(&node_id);
                                                    if let Some(&node_idx) =
                                                        node_idx_of.get(&node_id)
                                                    {
                                                        let node = node_at(
                                                            &view, &appended, orig_n, node_id,
                                                        );
                                                        env.status.emit(StageEvent::StagePruned {
                                                            node_idx,
                                                            stage_name: node
                                                                .stage
                                                                .name()
                                                                .to_string(),
                                                            reason: reason.clone(),
                                                        });
                                                    }
                                                    if let Some(children) = succs.get(&node_id) {
                                                        stack.extend(children.iter().copied());
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(error) => {
                                    first_error = Some(PlanError::Other(format!(
                                        "condition node {} produced an invalid BranchDecision: {error}",
                                        outcome.node_id
                                    )));
                                    env.cancel.cancel();
                                }
                            }
                        }

                        // ADR 0078 `map_output`: if this node drives a fan-out,
                        // queue one template instance per list element. This runs
                        // on the LOSSLESS completion seam (the output is promoted
                        // into `outputs` above) — never a dropped step event — so a
                        // fan-out can't be missed. The deltas are injected at the
                        // top of the next loop iteration (the single-threaded
                        // schedule-mutation seam) via `pending_spawns`.
                        if first_error.is_none()
                            && !pipeline_reserved_parents.contains(&outcome.node_id)
                        {
                            let mut resolved_pipeline_fallback =
                                pipeline_fallback_profiles.remove(&outcome.node_id);
                            for exp in plan.expansions() {
                                if exp.parent != outcome.node_id {
                                    continue;
                                }
                                // The parent's output + logical hash were promoted
                                // into the maps immediately above; a miss is an
                                // internal invariant break, not a silent skip (a
                                // fallback would collide unrelated fan-outs' cache
                                // keys).
                                let (Some(list_env), Some(parent_logical)) = (
                                    outputs.get(&outcome.node_id).cloned(),
                                    logical_outputs.get(&outcome.node_id).copied(),
                                ) else {
                                    first_error = Some(PlanError::Other(format!(
                                        "map over node {}: parent output/logical-hash missing after \
                                     its completion (internal invariant)",
                                        outcome.node_id
                                    )));
                                    break;
                                };
                                // Decode the parent's `list` output into its element
                                // artifacts (erased — the executor doesn't know the
                                // concrete element type).
                                let elements =
                                    match crate::framework::artifact::decode_list_children(list_env)
                                    {
                                        Ok(v) => v,
                                        Err(e) => {
                                            first_error = Some(PlanError::Other(format!(
                                                "map over node {}: parent output is not a valid list: {e}",
                                                outcome.node_id
                                            )));
                                            break;
                                        }
                                    };
                                let base_label = exp.label.clone().unwrap_or_else(|| "map".into());
                                let resolved_training_io = if exp.pipeline {
                                    resolved_pipeline_fallback.take()
                                } else {
                                    None
                                };
                                for (i, elem) in elements.into_iter().enumerate() {
                                    // Invariant: each element's kind is the element
                                    // kind the template was compiled against (the
                                    // parent produced `ListOf<Item>` where
                                    // `Item::KIND == elem_kind`). Cheap guard
                                    // against a producer/template kind drift.
                                    debug_assert_eq!(
                                        elem.kind, exp.template.elem_kind,
                                        "map element kind must match the template's element kind"
                                    );
                                    let label = format!("{base_label}[{i}]");
                                    let subplan = exp.template.instantiate(label.clone());
                                    let elem_logical = map_element_logical(&parent_logical, i);
                                    pending_spawns.push(PendingSpawn {
                                        delta: crate::framework::control::SpawnDelta {
                                            subplan,
                                            label: Some(label),
                                            root_seeds: vec![(
                                                exp.template.root,
                                                elem,
                                                elem_logical,
                                            )],
                                            provenance_parent: Some(outcome.node_id),
                                        },
                                        resolved_training_io: resolved_training_io.clone(),
                                    });
                                }
                            }
                        }
                    }
                }
                Err(NodeFailure::Killed { node_id }) => {
                    // #4 KILL-on-NaN: an INTENTIONAL branch prune, NOT a plan
                    // failure — other branches keep running. The killed node's
                    // GPU/memory permits already dropped when run_node returned.
                    node_tokens.remove(&node_id);
                    node_stages.remove(&node_id);
                    ordinary_admission_demands.remove(&node_id);
                    // S1 race fix: clear the kill latch for the pruned node.
                    kill_flagged.remove(&node_id);
                    // Free its single-flight key. Same-key deferred waiters are
                    // duplicate-COMPUTATION siblings (not descendants — a
                    // descendant folds this output into a DIFFERENT key); the
                    // kill left no cacheable output, so release them to run on
                    // their own (the policy will kill them too if they diverge).
                    if let Some(k) = node_key_of.remove(&node_id) {
                        inflight_keys.remove(&k);
                        if let Some(waiters) = deferred.remove(&k) {
                            for w in waiters {
                                if !pruned.contains(&w) {
                                    ready.insert(w);
                                }
                            }
                        }
                    }
                    // Prune the killed node + every node reachable from it
                    // (their input can never materialize). DFS via a Vec stack;
                    // visitation order is irrelevant for a reachability prune.
                    // A pruned node already in `ready` is removed here; one
                    // re-added later by a completing OTHER parent is skipped at
                    // spawn (the `pruned` check).
                    let mut stack = vec![node_id];
                    while let Some(d) = stack.pop() {
                        if pruned.insert(d) {
                            ready.remove(&d);
                            // Graph-input roots carry a prelude seed under their
                            // own id. Once control pruning reaches one, that seed
                            // is not a produced result and must not survive into
                            // final-output selection.
                            outputs.remove(&d);
                            logical_outputs.remove(&d);
                            if let Some(ss) = succs.get(&d) {
                                stack.extend(ss.iter().copied());
                            }
                            if let Some(targets) = condition_targets.get(&d) {
                                stack.extend(targets.iter().map(|(target, _)| *target));
                            }
                        }
                    }
                }
                Err(NodeFailure::Cancelled) => {
                    // A sibling cancelled (or this node observed the token
                    // after a peer failed). Never the PRIMARY error — only
                    // record Cancelled if nothing else failed. (No node id to
                    // remove — the `Cancelled` variant carries none; the maps are
                    // coordinator-local and dropped when `execute` returns on the
                    // ensuing fail-fast drain, so no cross-node leak.)
                    if first_error.is_none() {
                        first_error = Some(PlanError::Cancelled);
                        env.cancel.cancel();
                    }
                }
                Err(f) => {
                    // S1 race fix: a `Stage` failure carries the topo idx, so map
                    // it back to the node id and clear its in-flight maps + kill
                    // latch. Capture whether the failing stage is ADVISORY (ADR
                    // 0071) BEFORE removing it from `node_stages`.
                    let mut advisory: Option<(u32, String, String, NodeId)> = None;
                    // Keep-going (#137): under ContinueIndependent an ordinary
                    // stage failure stops only the failed node's dependants.
                    let mut keep_going: Option<(u32, String, String, NodeId)> = None;
                    if let NodeFailure::Stage { idx, stage, source } = &f
                        && let Some(&nid) = order.get(*idx as usize)
                    {
                        // An isolated plan (HPO) treats every terminal stage
                        // failure like an advisory one: the failing branch is
                        // pruned and its siblings keep running.
                        let is_adv = isolate_stage_failures
                            || node_stages
                                .get(&nid)
                                .map(|s| s.is_advisory())
                                .unwrap_or(false)
                                && !strict_advisory();
                        node_tokens.remove(&nid);
                        node_stages.remove(&nid);
                        ordinary_admission_demands.remove(&nid);
                        kill_flagged.remove(&nid);
                        if is_adv {
                            advisory = Some((*idx, stage.clone(), source.to_string(), nid));
                        } else if continue_independent && !matches!(source, StageError::Cancelled) {
                            // A cancelled stage is a stop request, not a node
                            // failure: it keeps the fail-fast path below.
                            keep_going = Some((*idx, stage.clone(), source.to_string(), nid));
                        }
                    }
                    if let Some((idx, stage, reason, nid)) = advisory {
                        // Advisory failure: WARN, prune descendants exactly like a
                        // KILL (their input can't materialize), but do NOT fail the
                        // plan — other branches keep running.
                        if isolate_stage_failures {
                            tracing::warn!(
                                "stage '{stage}' (node {idx}) failed; its branch is pruned and \
                                 the rest of the plan continues: {reason}"
                            );
                        } else {
                            tracing::warn!("advisory stage '{stage}' failed (non-fatal): {reason}");
                        }
                        // No StageFailure downcast happens on this path today
                        // (reason is only stringified above) — nothing to thread
                        // through yet (ADR 0072 B-series wires real origins into
                        // cookbook StageFailures).
                        warnings.push(StageWarning {
                            idx,
                            stage,
                            reason,
                            origin: None,
                        });
                        if let Some(k) = node_key_of.remove(&nid) {
                            inflight_keys.remove(&k);
                            if let Some(waiters) = deferred.remove(&k) {
                                for w in waiters {
                                    if !pruned.contains(&w) {
                                        ready.insert(w);
                                    }
                                }
                            }
                        }
                        let mut stack = vec![nid];
                        while let Some(d) = stack.pop() {
                            if pruned.insert(d) {
                                ready.remove(&d);
                                outputs.remove(&d);
                                logical_outputs.remove(&d);
                                if let Some(ss) = succs.get(&d) {
                                    stack.extend(ss.iter().copied());
                                }
                                if let Some(targets) = condition_targets.get(&d) {
                                    stack.extend(targets.iter().map(|(target, _)| *target));
                                }
                            }
                        }
                    } else if let Some((idx, stage, reason, nid)) = keep_going {
                        // The failed node already emitted StageFailed. Prune its
                        // descendants as the advisory path does, name the failed
                        // node in a StageUpstreamFailed for each, and leave the
                        // plan token alone so independent branches keep running.
                        // The plan still fails at the end (NodesFailed).
                        tracing::warn!(
                            "stage '{stage}' (node {idx}) failed: {reason}; the nodes that \
                             depend on it will not run, the rest of the plan continues"
                        );
                        failed.push((idx as usize, stage));
                        if let Some(k) = node_key_of.remove(&nid) {
                            inflight_keys.remove(&k);
                            if let Some(waiters) = deferred.remove(&k) {
                                for w in waiters {
                                    if !pruned.contains(&w) {
                                        ready.insert(w);
                                    }
                                }
                            }
                        }
                        let mut stack = vec![nid];
                        while let Some(d) = stack.pop() {
                            if pruned.insert(d) {
                                ready.remove(&d);
                                outputs.remove(&d);
                                logical_outputs.remove(&d);
                                if d != nid {
                                    not_run += 1;
                                    if let Some(&node_idx) = node_idx_of.get(&d) {
                                        let node = node_at(&view, &appended, orig_n, d);
                                        env.status.emit(StageEvent::StageUpstreamFailed {
                                            node_idx,
                                            stage_name: node.stage.name().to_string(),
                                            upstream_idx: idx,
                                        });
                                    }
                                }
                                if let Some(ss) = succs.get(&d) {
                                    stack.extend(ss.iter().copied());
                                }
                                if let Some(targets) = condition_targets.get(&d) {
                                    stack.extend(targets.iter().map(|(target, _)| *target));
                                }
                            }
                        }
                    } else if matches!(
                        &f,
                        NodeFailure::SpeculationCleanup { .. }
                            | NodeFailure::SpeculationRollback { .. }
                    ) {
                        let cleanup_error = plan_error_of(f);
                        first_error = Some(match first_error.take() {
                            Some(error) => PlanError::Other(format!(
                                "{error}; additionally, speculative cleanup failed: {cleanup_error}"
                            )),
                            None => cleanup_error,
                        });
                        env.cancel.cancel();
                    } else if first_error.is_none() {
                        first_error = Some(plan_error_of(f));
                        env.cancel.cancel(); // fail-fast: cancel siblings
                    }
                    // else: a later error after we've already started
                    // failing — drop it; the first error wins.
                }
            }
        }

        // All tasks drained. Prepared optional work has no JoinSet entry, so it
        // must be closed explicitly on both success and failure paths. If an
        // earlier error exists, preserve it in the aggregate while making the
        // cleanup integrity failure visible to the caller.
        if let Err(failure) = discard_retained_speculation(&mut speculation, &mut speculative_keys)
        {
            let cleanup_error = plan_error_of(failure);
            first_error = Some(match first_error.take() {
                Some(error) => PlanError::Other(format!(
                    "{error}; additionally, speculative cleanup failed: {cleanup_error}"
                )),
                None => cleanup_error,
            });
        }

        // Keep-going (#137): every independent branch ran; the plan still fails
        // because some node did. Any other error takes precedence.
        if first_error.is_none() && !failed.is_empty() {
            // Completion order varies between runs; report in plan order.
            failed.sort_unstable_by_key(|(idx, _)| *idx);
            first_error = Some(PlanError::NodesFailed { failed, not_run });
        }
        if let Some(err) = first_error {
            return Err(finish_writer_after_error(env, writer_handle, err).await);
        }

        // On the success path every node is either completed OR pruned by a
        // KILL-on-NaN (#4); a real failure returns above via `first_error`, so
        // a Cancelled node can't reach here uncounted. (`completed` counts Ok
        // outcomes; `pruned` holds killed nodes + descendants — disjoint sets.)
        debug_assert_eq!(
            completed + pruned.len(),
            order.len(),
            "parallel executor must account for every node (completed + pruned) on success"
        );
        // Release builds don't run the debug_assert — surface an accounting
        // mismatch (a real bug) in the log rather than silently returning an
        // incomplete result. Not fatal: a `None` final output from a pruned
        // terminal node is a LEGITIMATE outcome, so we never panic here.
        if completed + pruned.len() != order.len() {
            tracing::error!(
                "executor node accounting mismatch: completed={} pruned={} total={} \
                 (final output may be incomplete)",
                completed,
                pruned.len(),
                order.len()
            );
        }
        // If the terminal node was pruned, there is no final output — a killed
        // branch legitimately changed the graph (the caller sees the missing
        // output + the StageFailed events in status.jsonl). EXCEPT when an
        // advisory stage did the pruning (ADR 0156): surface the last completed
        // node in topo order (the upstream train ckpt for a linear train→gate plan)
        // so the operator gets it live.
        let final_output = if warnings.is_empty() {
            conditional_terminal
                .or_else(|| order.last().copied())
                .and_then(|id| outputs.remove(&id))
        } else if let Some(candidates) = conditional_output_candidates.as_ref() {
            order
                .iter()
                .rev()
                .filter(|id| candidates.contains(id))
                .find_map(|id| outputs.remove(id))
        } else {
            order.iter().rev().find_map(|id| outputs.remove(id))
        };
        finish_writer(env, writer_handle).await?;

        Ok(PlanResult {
            final_output,
            n_stages: order.len(),
            n_cache_hits: n_hits,
            n_cache_misses: n_misses,
            elapsed: started.elapsed(),
            warnings,
        })
    }
}
