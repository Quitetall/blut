// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Sequential executor (one node at a time, topo order) and linear fusion.

use super::*;

// ════════════════════════════════════════════════════════════════════
// Sequential executor — one node at a time, topo order.
// ════════════════════════════════════════════════════════════════════

pub struct SequentialExecutor;

impl SequentialExecutor {
    /// Execute the plan to completion, one stage at a time.
    pub async fn execute(plan: CompiledPlan, mut ctx: ExecCtx) -> Result<PlanResult, PlanError> {
        let plan = if ctx.prepared_execution.is_some() {
            plan
        } else {
            prepare_plan_for_requested_executor(plan, &mut ctx, PreparedExecutorMode::Sequential)?
        };
        execute_prepared_plan(plan, ctx).await
    }

    pub(super) async fn execute_prepared(
        plan: CompiledPlan,
        mut ctx: ExecCtx,
    ) -> Result<PlanResult, PlanError> {
        let prepared = take_prepared_execution(&mut ctx, PreparedExecutorMode::Sequential)?;
        debug_assert!(prepared.schedule_hints.is_empty());
        let started = Instant::now();
        let order = plan.topo_order()?;
        let view = plan.exec_view();
        debug_assert_eq!(
            order.len(),
            view.nodes.len(),
            "topo_order must cover all nodes"
        );
        let deadline = ctx.deadline;
        let Prelude {
            writer_handle,
            env,
            mut outputs,
            mut logical_outputs,
            mut content_outputs,
        } = prelude(ctx, &plan)?;

        let mut n_hits = 0usize;
        let mut n_misses = 0usize;
        let mut warnings: Vec<StageWarning> = Vec::new();

        for (idx, node_id) in order.iter().enumerate() {
            // Plan-level deadline (D2): coarse between-stage check; a
            // stage mid-run is bounded by its own hard timeout instead.
            if let Some(dl) = deadline
                && Instant::now() >= dl
            {
                env.cancel.cancel();
                let error = PlanError::DeadlineExceeded {
                    elapsed: started.elapsed(),
                };
                return Err(finish_writer_after_error(env, writer_handle, error).await);
            }
            if env.cancel.is_cancelled() {
                env.status.emit(StageEvent::StageFailed {
                    node_idx: idx as u32,
                    stage_name: "<cancelled>".into(),
                    error: "plan cancelled before stage".into(),
                    failure: None,
                });
                return Err(
                    finish_writer_after_error(env, writer_handle, PlanError::Cancelled).await,
                );
            }

            let node = &view.nodes[*node_id as usize];
            // Per-node kill slot (#4). Sequential wires no control policy, so it
            // only ever fires via the plan token → identical to the prior
            // single-token behaviour (never re-armed).
            let node_cancel = KillSlot::new(env.cancel.child_token());
            let task = match build_task(
                node,
                idx as u32,
                view.edges,
                &outputs,
                &logical_outputs,
                &content_outputs,
                node_cancel,
            ) {
                Ok(t) => t,
                Err(e) => {
                    return Err(finish_writer_after_error(env, writer_handle, e).await);
                }
            };

            match run_node(task, env.clone()).await {
                Ok(outcome) => {
                    if outcome.cache_hit {
                        n_hits += 1;
                    } else {
                        n_misses += 1;
                    }
                    outputs.insert(outcome.node_id, outcome.output);
                    logical_outputs.insert(outcome.node_id, outcome.logical);
                    content_outputs.insert(outcome.node_id, outcome.content_id);
                }
                Err(f) => {
                    // ADR 0156: an advisory stage's failure is a non-fatal warning,
                    // not a plan failure — record it and STOP (the remaining topo
                    // nodes are its descendants and can't run). `strict_advisory()`
                    // forces the old fail-hard behaviour for CI.
                    if let NodeFailure::Stage { idx, stage, source } = &f
                        && node.stage.is_advisory()
                        && !strict_advisory()
                    {
                        tracing::warn!("advisory stage '{stage}' failed (non-fatal): {source}");
                        warnings.push(StageWarning {
                            idx: *idx,
                            stage: stage.clone(),
                            reason: source.to_string(),
                            // No StageFailure downcast happens on this path today
                            // (source is only stringified above) — nothing to
                            // thread through yet (ADR 0072 B-series wires real
                            // origins into cookbook StageFailures).
                            origin: None,
                        });
                        break;
                    }
                    let error = plan_error_of(f);
                    return Err(finish_writer_after_error(env, writer_handle, error).await);
                }
            }
        }

        // If an advisory stage pruned the terminal node, surface the last COMPLETED
        // node in topo order (the upstream train ckpt in the canonical linear
        // train→gate plan) rather than None (ADR 0156).
        let final_output = if warnings.is_empty() {
            order.last().and_then(|id| outputs.remove(id))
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

/// Resolve the optimizer's explicit Plan -> Plan witness into the special
/// whole-plan fast path. Runtime policy may refine a witness, never invent one.
pub(super) fn full_linear_fusion_order(plan: &CompiledPlan) -> Option<Vec<NodeId>> {
    let mut groups = plan.fused_subchains();
    let members = groups.next()?;
    if groups.next().is_some()
        || members.len() != plan.nodes.len()
        || plan
            .initial
            .keys()
            .any(|node_id| Some(node_id) != members.first())
    {
        return None;
    }
    Some(members.to_vec())
}

#[derive(Clone)]
pub(super) struct FusionGroup {
    pub(super) node_ids: Vec<NodeId>,
    pub(super) admission: AdmissionRequest,
}

/// Refine optimizer-recorded structural candidates into maximal equal-admission
/// runtime groups. A fixed dummy input produces a digest of every static cache
/// key component; tails whose identity also exists outside their group retain
/// ordinary coordinator boundaries so duplicate-key single-flight cannot race.
pub(super) fn internal_linear_fusion_groups(
    plan: &CompiledPlan,
    memory_budget_gib: u32,
    cpu_admission: bool,
) -> HashMap<NodeId, FusionGroup> {
    let request_for = |id: NodeId| {
        let node = &plan.nodes[id as usize];
        AdmissionRequest::for_stage(
            node.stage.as_ref(),
            &node.args,
            memory_budget_gib,
            None,
            node.control.needs.as_ref(),
            cpu_admission,
        )
        .ok()
    };
    let static_ids: Vec<InvocationKey> = plan
        .nodes
        .iter()
        .map(|node| node_cache_key(node, ContentHash([0; 32])))
        .collect();
    let mut global_counts = HashMap::<InvocationKey, usize>::new();
    for identity in &static_ids {
        *global_counts.entry(*identity).or_default() += 1;
    }
    let mut groups = HashMap::new();

    for candidate in plan.fused_subchains() {
        let mut start = 0;
        while start < candidate.len() {
            let admission = request_for(candidate[start]);
            let mut end = start + 1;
            while end < candidate.len() && request_for(candidate[end]) == admission {
                end += 1;
            }
            let node_ids = candidate[start..end].to_vec();
            if node_ids.len() >= 2 {
                let mut local_counts = HashMap::<InvocationKey, usize>::new();
                for node_id in &node_ids {
                    *local_counts
                        .entry(static_ids[*node_id as usize])
                        .or_default() += 1;
                }
                let tail_can_collide = node_ids.iter().skip(1).any(|node_id| {
                    let identity = static_ids[*node_id as usize];
                    global_counts[&identity] > local_counts[&identity]
                });
                if !tail_can_collide && let Some(admission) = admission {
                    groups.insert(
                        node_ids[0],
                        FusionGroup {
                            node_ids,
                            admission,
                        },
                    );
                }
            }
            start = end;
        }
    }
    groups
}

#[cfg(feature = "p2p")]
pub(super) fn fusion_runtime_is_local(ctx: &ExecCtx) -> bool {
    ctx.execution_adapter.is_none()
}

#[cfg(not(feature = "p2p"))]
pub(super) fn fusion_runtime_is_local(_ctx: &ExecCtx) -> bool {
    true
}

/// Execute one eligible linear plan without returning to the ready-queue
/// coordinator between nodes. Every node still goes through `build_task` and
/// `run_node`, so its normal cache key, FW-2 promotion, sidecars, events, and
/// output artifact remain the source of truth. One lazily-acquired shared
/// admission lease spans every actual stage run in the chain; all-hit chains
/// acquire nothing.
pub(super) async fn execute_fused_linear_plan(
    plan: CompiledPlan,
    ctx: ExecCtx,
    order: Vec<NodeId>,
    admission_request: AdmissionRequest,
    started: Instant,
) -> Result<PlanResult, PlanError> {
    let view = plan.exec_view();
    let deadline = ctx.deadline;
    let Prelude {
        writer_handle,
        env,
        mut outputs,
        mut logical_outputs,
        mut content_outputs,
    } = prelude(ctx, &plan)?;
    let mut n_hits = 0usize;
    let mut n_misses = 0usize;
    let mut admission = FusionAdmission::new(admission_request);
    let mut in_process_input = None;

    if env.cancel.is_cancelled() {
        env.status.emit(StageEvent::StageFailed {
            node_idx: 0,
            stage_name: "<cancelled>".into(),
            error: "plan cancelled before stage".into(),
            failure: None,
        });
        return Err(finish_writer_after_error(env, writer_handle, PlanError::Cancelled).await);
    }

    for (idx, node_id) in order.iter().enumerate() {
        if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
            env.cancel.cancel();
            drop(admission);
            return Err(finish_writer_after_error(env, writer_handle, error).await);
        }
        let node = &view.nodes[*node_id as usize];
        let task = match build_task(
            node,
            idx as u32,
            view.edges,
            &outputs,
            &logical_outputs,
            &content_outputs,
            KillSlot::new(env.cancel.child_token()),
        ) {
            Ok(task) => task,
            Err(error) => {
                env.cancel.cancel();
                drop(admission);
                return Err(finish_writer_after_error(env, writer_handle, error).await);
            }
        };
        let fused_stage_name = task.stage.name();
        let run_result = std::panic::AssertUnwindSafe(run_node_with_admission(
            task,
            env.clone(),
            Some(&mut admission),
            None,
            true,
            in_process_input.take(),
        ))
        .catch_unwind()
        .await;
        match run_result {
            Ok(Ok(mut outcome)) => {
                if outcome.cache_hit {
                    n_hits += 1;
                } else {
                    n_misses += 1;
                }
                in_process_input = outcome.in_process_output.take();
                outputs.insert(outcome.node_id, outcome.output);
                logical_outputs.insert(outcome.node_id, outcome.logical);
                content_outputs.insert(outcome.node_id, outcome.content_id);
            }
            Ok(Err(failure)) => {
                env.cancel.cancel();
                drop(admission);
                let error = plan_error_of(failure);
                return Err(finish_writer_after_error(env, writer_handle, error).await);
            }
            Err(_) => {
                env.cancel.cancel();
                drop(admission);
                let error = PlanError::Other(format!(
                    "node task panicked in fused node {idx} ({fused_stage_name})"
                ));
                return Err(finish_writer_after_error(env, writer_handle, error).await);
            }
        }
    }

    let final_output = order.last().and_then(|id| outputs.remove(id));
    drop(admission);
    finish_writer(env, writer_handle).await?;
    Ok(PlanResult {
        final_output,
        n_stages: order.len(),
        n_cache_hits: n_hits,
        n_cache_misses: n_misses,
        elapsed: started.elapsed(),
        warnings: Vec::new(),
    })
}

/// Execute one coordinator-selected internal fusion group. The first task is
/// built by the coordinator from external predecessor state; later tasks are
/// built here from the preceding fused outcomes. All outcomes return together
/// so scheduler mutation remains coordinator-owned.
pub(super) async fn run_fused_group(
    first_task: NodeTask,
    remaining: Vec<(crate::framework::plan::PlanNode, u32)>,
    env: Arc<NodeEnv>,
    admission_request: AdmissionRequest,
    deadline: Option<Instant>,
    started: Instant,
) -> Result<Vec<NodeOutcome>, NodeFailure> {
    let mut admission = FusionAdmission::new(admission_request);
    let mut outputs = HashMap::new();
    let mut logical_outputs = HashMap::new();
    let mut content_outputs = HashMap::new();
    let mut outcomes = Vec::with_capacity(remaining.len() + 1);
    let mut in_process_input = None;
    let mut next_task = Some(first_task);
    let mut remaining = remaining.into_iter();

    loop {
        if let Some(error) = plan_stop_error(deadline, started, &env.cancel) {
            return Err(NodeFailure::Plan(error));
        }
        let task = next_task.take().expect("fusion group task initialized");
        let node_idx = task.node_idx;
        let stage_name = task.stage.name().to_string();
        let run_result = std::panic::AssertUnwindSafe(run_node_with_admission(
            task,
            env.clone(),
            Some(&mut admission),
            None,
            true,
            in_process_input.take(),
        ))
        .catch_unwind()
        .await;
        let mut outcome = match run_result {
            Ok(result) => result?,
            Err(_) => {
                return Err(NodeFailure::Other(format!(
                    "node task panicked in fused node {node_idx} ({stage_name})"
                )));
            }
        };
        in_process_input = outcome.in_process_output.take();

        let Some((node, next_idx)) = remaining.next() else {
            outcomes.push(outcome);
            break;
        };
        // The optimizer proves a linear subchain, so the next fused member has
        // exactly this outcome as its sole predecessor. Keep scratch maps only
        // for task construction, then clear them: `outcomes` is the one retained
        // copy returned to the coordinator, matching ordinary-path residency.
        let predecessor = outcome.node_id;
        outputs.insert(predecessor, outcome.output.clone());
        logical_outputs.insert(predecessor, outcome.logical);
        content_outputs.insert(predecessor, outcome.content_id);
        let edge = [crate::framework::plan::PlanEdge {
            from: predecessor,
            to: node.id,
        }];
        next_task = Some(
            build_task(
                &node,
                next_idx,
                &edge,
                &outputs,
                &logical_outputs,
                &content_outputs,
                KillSlot::new(env.cancel.child_token()),
            )
            .map_err(NodeFailure::Plan)?,
        );
        outputs.clear();
        logical_outputs.clear();
        content_outputs.clear();
        outcomes.push(outcome);
    }

    Ok(outcomes)
}
