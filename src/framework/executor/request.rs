// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Building local and remote `ExecutionRequest`s for a node task.

use super::*;

/// Why a seeded node never leaves this machine. The remote wires (an
/// execution request, an SSH run) carry args and input but not the seed, so a
/// peer would run the stage without it and its output would be stored under a
/// key that names a seed it never used.
pub(super) const SEEDED_STAYS_LOCAL: &str =
    "it is seeded, and a remote run would not be given its seed";

/// Why a node of a launch whose tenant or launch custody is restricted never
/// leaves this machine ([`NodeEnv::may_leave_box`]).
pub(super) const STAYS_FOR_CUSTODY: &str =
    "its tenant or launch custody is restricted, and restricted data never leaves this machine";

/// The custody every way of `plan` off the box obeys, with the tenant
/// ([`NodeEnv::may_leave_box`], `StageContext::may_leave_box`): the launch
/// custody the launcher recorded ([`ExecCtx::with_custody`]). A caller that
/// gave none (a library caller of `execute_plan`) gets the export boundary's
/// judgement of the plan's arguments, every node's and map template's
/// included ([`crate::export::launch_custody`] over
/// [`crate::export::plan_judged_args`], Restricted when it cannot judge),
/// made the first time a dispatch, a cluster launch target or a stage asks
/// whether anything may leave.
pub(super) fn plan_custody(
    ctx: &ExecCtx,
    plan: &CompiledPlan,
) -> crate::framework::stage::LaunchCustody {
    match ctx.custody {
        Some(custody) => crate::framework::stage::LaunchCustody::given(custody),
        None => crate::framework::stage::LaunchCustody::of_plan(&ctx.tenant, plan),
    }
}

pub(super) fn execution_deadline(task: &NodeTask, env: &NodeEnv) -> ExecutionDeadline {
    let plan_remaining = env
        .deadline
        .map(|deadline| deadline.saturating_duration_since(Instant::now()));
    let mut hard = task.timeout.hard.unwrap_or(DEFAULT_REMOTE_TIMEOUT);
    if let Some(remaining) = plan_remaining {
        hard = hard.min(remaining);
    }
    ExecutionDeadline::from_now(task.timeout.soft, hard)
}

/// The class a request that runs here carries: Restricted when the tenant is
/// restricted or the launch custody is known to be. It never leaves, and the
/// local adapter does not act on it, so it does not have the boundary judge
/// a run whose launcher gave no custody.
pub(super) fn local_class(env: &NodeEnv) -> DataClassification {
    let restricted = env.tenant.is_restricted()
        || env.custody.known() == Some(blut_types::trust::DataClass::Restricted);
    if restricted {
        DataClassification::Restricted
    } else {
        DataClassification::Internal
    }
}

pub(super) fn build_local_request(
    task: &NodeTask,
    env: &NodeEnv,
    attempt: u32,
) -> ExecutionRequest {
    let resources = task.stage.resources();
    ExecutionRequest {
        protocol_version: EXECUTION_PROTOCOL_VERSION,
        execution_id: format!(
            "exec-{}-{}-{}",
            task.node_idx,
            attempt,
            uuid::Uuid::new_v4()
        ),
        tenant: env.tenant.clone(),
        stage_name: task.stage.name().to_string(),
        stage_schema: task.stage.schema(),
        invocation_key: task.key,
        args_hash: ContentHash::of_bytes(&task.canon_args),
        args: task.args.clone(),
        input: None,
        expected_content_id: None,
        resources: ExecutionResources {
            cpu_cores: task.stage.cpu_cores(),
            memory_gib: task.stage.memory_gib(),
            gpu: resources.contains(&Resource::Gpu),
            gpu_vram_gib: None,
        },
        data_class: local_class(env),
        deadline: execution_deadline(task, env),
        queue_class: Some(env.class),
    }
}

/// Decide where one attempt of `task` runs when an execution adapter is
/// installed, and build its portable request if it leaves this machine.
///
/// `Ok(None)` keeps the attempt here. That is correct, not a fall-through, for
/// a stage that declares it must stay ([`Stage::placement`]), restricted data,
/// a restricted tenant, or a training-I/O node, and each such decision is
/// logged with its reason. `Err` names an eligible stage whose input could not
/// be made portable: under `--launcher p2p` that fails the stage, because
/// running it here would be the silent local run the placement refuses.
///
/// [`Stage::placement`]: crate::framework::Stage::placement
#[cfg(feature = "p2p")]
pub(super) fn build_remote_request(
    task: &NodeTask,
    env: &NodeEnv,
    attempt: u32,
) -> Result<Option<ExecutionRequest>, String> {
    let (Some(policy), Some(_adapter)) =
        (env.dispatch_policy.as_ref(), env.execution_adapter.as_ref())
    else {
        return Ok(None);
    };
    let stays = |reason: &str| {
        tracing::info!(
            "stage {} (node {}) runs on this machine: {reason}",
            task.stage.name(),
            task.node_idx
        );
        Ok(None)
    };
    if !env.may_leave_box() {
        return stays(STAYS_FOR_CUSTODY);
    }
    if task.seed.is_some() {
        return stays(SEEDED_STAYS_LOCAL);
    }
    if env.training_io_node(task.node_id).is_some() {
        return stays("it uses this machine's admitted training I/O");
    }
    let Some(data_class) = policy.remote_class(task.stage.as_ref(), &task.args) else {
        return stays(match task.stage.placement_erased(&task.args) {
            crate::framework::stage::StagePlacement::Remote { .. } => {
                "its data is restricted, and restricted data never leaves this machine"
            }
            _ => "the stage does not declare that it may run on another machine",
        });
    };
    let input = capture(
        task.stage.as_ref(),
        task.input.clone(),
        &env.job_dir,
        ArtifactRole::Input,
        None,
    )
    .map_err(|error| {
        format!(
            "stage {} (node {}) may run on a peer, but its input could not be packed \
             for transfer: {error}",
            task.stage.name(),
            task.node_idx
        )
    })?;
    let resources = task.stage.resources();
    Ok(Some(ExecutionRequest {
        protocol_version: EXECUTION_PROTOCOL_VERSION,
        execution_id: format!(
            "exec-{}-{}-{}",
            task.node_idx,
            attempt,
            uuid::Uuid::new_v4()
        ),
        tenant: env.tenant.clone(),
        stage_name: task.stage.name().to_string(),
        stage_schema: task.stage.schema(),
        invocation_key: task.key,
        args_hash: ContentHash::of_bytes(&task.canon_args),
        args: task.args.clone(),
        input: Some(input),
        expected_content_id: None,
        resources: ExecutionResources {
            cpu_cores: task.stage.cpu_cores(),
            memory_gib: task.stage.memory_gib(),
            gpu: resources.contains(&Resource::Gpu),
            gpu_vram_gib: None,
        },
        data_class: data_class.into(),
        deadline: execution_deadline(task, env),
        queue_class: Some(env.class),
    }))
}

/// Why [`build_remote_request`] kept `task` local, for the `--launcher cloud`
/// refusal. Re-derives the same conditions in the same order; only reached on
/// that failure path.
#[cfg(feature = "cloud")]
pub(super) fn cloud_unplaceable_reason(task: &NodeTask, env: &NodeEnv) -> String {
    if env.execution_adapter.is_none() || env.dispatch_policy.is_none() {
        return "no cloud execution adapter is installed".into();
    }
    if !env.may_leave_box() {
        return STAYS_FOR_CUSTODY.into();
    }
    if task.seed.is_some() {
        return SEEDED_STAYS_LOCAL.into();
    }
    if env.training_io_node(task.node_id).is_some() {
        return "it was admitted with a training I/O profile, which is local-only".into();
    }
    if env.dispatch_policy.as_ref().is_some_and(|policy| {
        policy
            .remote_class(task.stage.as_ref(), &task.args)
            .is_none()
    }) {
        return "the dispatch policy keeps it local".into();
    }
    match capture(
        task.stage.as_ref(),
        task.input.clone(),
        &env.job_dir,
        ArtifactRole::Input,
        None,
    ) {
        Err(error) => format!(
            "its input cannot be shipped (every file must be inside the job directory): {error}"
        ),
        Ok(_) => "it runs fused with the stage before it".into(),
    }
}
