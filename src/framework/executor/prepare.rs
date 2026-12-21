// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Plan preparation: executor-mode selection, built-in control install and
//! the select-once training-IO profile resolver.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreparedExecutorMode {
    Sequential,
    Parallel,
}

/// Private proof that optimization and execution-only profile selection have
/// already run against this plan's final node-id space.
pub(super) struct PreparedExecution {
    pub(super) mode: PreparedExecutorMode,
    pub(super) schedule_hints: HashMap<NodeId, crate::framework::dag_opt::ScheduleHint>,
}

#[derive(Clone)]
pub(super) struct TrainingIoResolver {
    pub(super) default_hints: crate::framework::async_io::TrainingIoHints,
    pub(super) budget_bytes: u64,
    pub(super) force_inline_reason: Option<crate::framework::async_io::TrainingIoDowngradeReason>,
    pub(super) whole_job_base_bytes: Option<u64>,
    pub(super) node_admission: Option<TrainingIoNodeAdmissionResolver>,
}

#[derive(Clone)]
pub(super) struct ResolvedTrainingIoNode {
    pub(super) profile: crate::framework::async_io::TrainingIoProfile,
    pub(super) hints: crate::framework::async_io::TrainingIoHints,
}

pub(super) fn install_builtin_control(ctx: &mut ExecCtx) {
    if ctx.control.is_none() && crate::config::env_flag("BLUT_KILL_ON_NAN") {
        ctx.control = Some(Arc::new(crate::framework::control::KillOnNaN));
    }
}

pub(super) fn plan_requires_parallel(plan: &CompiledPlan, ctx: &ExecCtx) -> bool {
    // Keep-going (#137) lives in the parallel coordinator's failure arm; the
    // sequential executor stops at the first failure.
    ctx.control.is_some()
        || plan.has_condition_gates()
        || !plan.expansions().is_empty()
        || ctx.failure_policy == FailurePolicy::ContinueIndependent
        || plan.nodes.iter().any(admission_sizes_node)
}

/// Whether admission, not plan order, should decide when `node` runs: it
/// declares non-empty `needs`, or it is a command node (#137). The sequential
/// executor would run such nodes one at a time even when the host has room
/// for several.
pub(super) fn admission_sizes_node(node: &crate::framework::plan::PlanNode) -> bool {
    use crate::commands::stage::{CommandGpuStage, CommandStage};
    use crate::framework::stage::Stage;
    let has_needs = node
        .control
        .needs
        .as_ref()
        .is_some_and(|needs| *needs != blut_types::admission::ResourceNeeds::default());
    let name = node.stage.name();
    has_needs || name == CommandStage::NAME || name == CommandGpuStage::NAME
}

pub(super) fn auto_executor_mode(plan: &CompiledPlan, ctx: &ExecCtx) -> PreparedExecutorMode {
    if plan_requires_parallel(plan, ctx)
        || std::env::var("BLUT_EXECUTOR")
            .map(|value| value.eq_ignore_ascii_case("parallel"))
            .unwrap_or(false)
    {
        PreparedExecutorMode::Parallel
    } else {
        PreparedExecutorMode::Sequential
    }
}

pub(super) fn requested_executor_mode(
    requested: PreparedExecutorMode,
    plan: &CompiledPlan,
    ctx: &ExecCtx,
) -> PreparedExecutorMode {
    if requested == PreparedExecutorMode::Parallel || plan_requires_parallel(plan, ctx) {
        PreparedExecutorMode::Parallel
    } else {
        PreparedExecutorMode::Sequential
    }
}

/// Optimize (when parallel), select every training-I/O profile exactly once,
/// and retain the executor/scheduling witness privately on `ctx`.
pub(crate) fn prepare_plan_for_execution(
    plan: CompiledPlan,
    ctx: &mut ExecCtx,
) -> Result<CompiledPlan, PlanError> {
    install_builtin_control(ctx);
    let mode = auto_executor_mode(&plan, ctx);
    prepare_plan_with_mode(plan, ctx, mode)
}

/// Crate-private prepared-plan seam for launchers whose scheduling contract is
/// intrinsically parallel even when the runtime control policy is absent (for
/// example a static HPO trial batch). It still executes the exact same
/// optimize/select-once path and records one private mode witness for
/// `execute_plan`; this is not a second profile-selection mechanism.
pub(crate) fn prepare_plan_for_parallel_execution(
    plan: CompiledPlan,
    ctx: &mut ExecCtx,
) -> Result<CompiledPlan, PlanError> {
    prepare_plan_for_requested_executor(plan, ctx, PreparedExecutorMode::Parallel)
}

pub(super) fn prepare_plan_for_requested_executor(
    plan: CompiledPlan,
    ctx: &mut ExecCtx,
    requested: PreparedExecutorMode,
) -> Result<CompiledPlan, PlanError> {
    install_builtin_control(ctx);
    let mode = requested_executor_mode(requested, &plan, ctx);
    prepare_plan_with_mode(plan, ctx, mode)
}

pub(super) fn prepare_plan_with_mode(
    plan: CompiledPlan,
    ctx: &mut ExecCtx,
    mode: PreparedExecutorMode,
) -> Result<CompiledPlan, PlanError> {
    if ctx.prepared_execution.is_some() {
        return Err(PlanError::Other(
            "execution context already owns a prepared plan witness".into(),
        ));
    }
    if !ctx.training_io_profiles.is_empty() {
        return Err(PlanError::Other(
            "training I/O profiles are executor-selected and cannot be preloaded".into(),
        ));
    }
    if ctx.training_io_resolver.is_some() {
        return Err(PlanError::Other(
            "training I/O resolver is executor-owned and cannot be preloaded".into(),
        ));
    }

    // The optimizer is the sole owner of post-DCE node ids. Candidate methods
    // therefore run only after this transform and never need a second pass.
    let (plan, schedule_hints) = match mode {
        PreparedExecutorMode::Sequential => (plan, HashMap::new()),
        PreparedExecutorMode::Parallel => match ctx.dag_optimizer.as_ref() {
            Some(optimizer) => optimizer.optimize(plan),
            None => (plan, HashMap::new()),
        },
    };
    resolve_training_io_profiles_once(&plan, ctx)?;
    ctx.prepared_execution = Some(PreparedExecution {
        mode,
        schedule_hints,
    });
    Ok(plan)
}

pub(super) fn take_prepared_execution(
    ctx: &mut ExecCtx,
    expected: PreparedExecutorMode,
) -> Result<PreparedExecution, PlanError> {
    let prepared = ctx.prepared_execution.take().ok_or_else(|| {
        PlanError::Other("executor received a plan without a preparation witness".into())
    })?;
    if prepared.mode != expected {
        return Err(PlanError::Other(format!(
            "prepared executor mode mismatch: expected {expected:?}, found {:?}",
            prepared.mode
        )));
    }
    Ok(prepared)
}

pub(super) fn resolve_training_io_profiles_once(
    plan: &CompiledPlan,
    ctx: &mut ExecCtx,
) -> Result<(), PlanError> {
    let resolver = TrainingIoResolver::from_ctx(ctx)?;
    let selected_nodes = resolver.resolve_static_plan(plan)?;
    ctx.training_io_profiles = selected_nodes
        .iter()
        .map(|(&node_id, selected)| (node_id, selected.profile.clone()))
        .collect();
    ctx.training_io_node_hints = selected_nodes
        .into_iter()
        .map(|(node_id, selected)| (node_id, selected.hints))
        .collect();
    ctx.training_io_resolver = Some(resolver);
    Ok(())
}

impl TrainingIoResolver {
    pub(super) fn from_ctx(ctx: &ExecCtx) -> Result<Self, PlanError> {
        use crate::framework::async_io::{TrainingIoDowngradeReason, TrainingIoHints};

        let hints = TrainingIoHints {
            admitted_decode_workers: ctx.admitted_workers,
            admitted_batch_size: ctx.admitted_batch_size,
            cache_warm: ctx.fb_warm,
        };
        let executor_budget_bytes = u64::from(ctx.memory_budget_gib)
            .checked_mul(crate::broker::footprint::GIB)
            .ok_or_else(|| PlanError::Other("training I/O memory budget overflow".into()))?;
        let budget_bytes = ctx
            .training_io_selection_budget_bytes
            .map_or(executor_budget_bytes, |live| {
                live.min(executor_budget_bytes)
            });

        let force_inline_reason = if ctx.sync_io {
            Some(TrainingIoDowngradeReason::UserForced)
        } else if ctx.launch_target != crate::config::launcher::LaunchTarget::Local {
            Some(TrainingIoDowngradeReason::UnsupportedLauncher)
        } else if ctx.training_io_selection_budget_bytes.is_none() {
            Some(TrainingIoDowngradeReason::SnapshotUnavailable)
        } else {
            ctx.training_io_downgrade_reason.clone()
        };

        Ok(Self {
            default_hints: hints,
            budget_bytes,
            force_inline_reason,
            whole_job_base_bytes: ctx.training_io_whole_job_base_bytes,
            node_admission: ctx.training_io_node_admission_resolver.clone(),
        })
    }

    /// Resolve a complete node batch from the already-captured launch facts.
    /// Candidate declaration and optional calibration each run exactly once per
    /// declaring node. This method performs no resource/snapshot probe.
    pub(super) fn resolve_static_plan(
        &self,
        plan: &CompiledPlan,
    ) -> Result<HashMap<NodeId, ResolvedTrainingIoNode>, PlanError> {
        let pipeline_parents = plan
            .expansions
            .iter()
            .filter(|expansion| expansion.pipeline)
            .map(|expansion| expansion.parent)
            .collect();
        self.resolve_plan_with_global_floor(plan, self.whole_job_base_bytes, &pipeline_parents)
    }

    pub(super) fn resolve_injected_plan(
        &self,
        plan: &CompiledPlan,
    ) -> Result<HashMap<NodeId, ResolvedTrainingIoNode>, PlanError> {
        // A launcher's one whole-job floor describes the prepared parent job,
        // not an arbitrary later PBT/TPE/map child. Injected nodes must use
        // their own stage-derived base plus an optional child-specific floor
        // from the captured callback.
        self.resolve_plan_with_global_floor(plan, None, &HashSet::new())
    }

    pub(super) fn resolve_plan_with_global_floor(
        &self,
        plan: &CompiledPlan,
        whole_job_base_bytes: Option<u64>,
        pipeline_parents: &HashSet<NodeId>,
    ) -> Result<HashMap<NodeId, ResolvedTrainingIoNode>, PlanError> {
        use crate::framework::async_io::{TrainingIoHints, select_training_io_profile_with_reason};

        let mut declarations = Vec::with_capacity(plan.nodes.len());
        for node in &plan.nodes {
            let admission_recipe_args = node
                .admission_scope_args
                .as_deref()
                .or(node.admission_recipe_args.as_deref())
                .unwrap_or(plan.recipe_args());
            let decision = self
                .node_admission
                .as_ref()
                .map(|resolve| resolve(node.stage.name(), &node.args, admission_recipe_args))
                .transpose()
                .map_err(|error| {
                    PlanError::Other(format!(
                        "node {} ({}) training I/O calibration refused: {error}",
                        node.id,
                        node.stage.name()
                    ))
                })?
                .flatten();
            let hints = decision.map_or(self.default_hints, |decision| TrainingIoHints {
                admitted_decode_workers: decision.admitted_decode_workers,
                admitted_batch_size: decision.admitted_batch_size,
                cache_warm: decision.cache_warm,
            });
            let calibrated_floor =
                decision.and_then(|decision| decision.calibrated_base_floor_bytes);
            let selection_budget = decision.and_then(|decision| decision.selection_budget_bytes);
            let mut candidates = node.stage.training_io_candidates(&node.args, hints);
            let pipeline_filtered = !pipeline_parents.contains(&node.id)
                && candidates
                    .iter()
                    .any(|candidate| !candidate.pipeline.is_inline());
            if pipeline_filtered {
                candidates.retain(|candidate| candidate.pipeline.is_inline());
            }
            declarations.push((
                node,
                hints,
                calibrated_floor,
                selection_budget,
                candidates,
                pipeline_filtered,
            ));
        }
        let declaring_count = declarations
            .iter()
            .filter(|(_, _, _, _, candidates, _)| !candidates.is_empty())
            .count();
        if whole_job_base_bytes.is_some() && declaring_count > 1 {
            return Err(PlanError::Other(format!(
                "calibrated whole-job async-I/O admission supports exactly one declaring node, found {declaring_count}"
            )));
        }

        let mut selected_profiles = HashMap::new();
        for (node, hints, calibrated_floor, selection_budget, candidates, pipeline_filtered) in
            declarations
        {
            if candidates.is_empty() {
                continue;
            }

            let stage_base_bytes = node.stage.training_io_sync_base_bytes(&node.args, hints);
            // Calibration is a conservative floor, not a replacement for
            // stage-owned structure such as DDP rank replication. The same
            // rule applies to a global launcher floor and a child-aware HPO
            // floor captured in this resolver.
            let base_bytes = [
                Some(stage_base_bytes),
                whole_job_base_bytes,
                calibrated_floor,
            ]
            .into_iter()
            .flatten()
            .max()
            .expect("stage base is always present");

            let node_budget = selection_budget
                .map(|limit| limit.min(self.budget_bytes))
                .unwrap_or(self.budget_bytes);
            let mut selected = select_training_io_profile_with_reason(
                base_bytes,
                node_budget,
                &candidates,
                self.force_inline_reason.clone(),
            )
            .map_err(|error| {
                PlanError::Other(format!(
                    "node {} ({}) training I/O admission refused: {error}",
                    node.id,
                    node.stage.name()
                ))
            })?;
            if pipeline_filtered && selected.downgrade_reason.is_none() {
                selected.downgrade_reason = Some(
                    crate::framework::async_io::TrainingIoDowngradeReason::PipelineUnavailable,
                );
            }
            selected_profiles.insert(
                node.id,
                ResolvedTrainingIoNode {
                    profile: selected,
                    hints,
                },
            );
        }

        Ok(selected_profiles)
    }
}
