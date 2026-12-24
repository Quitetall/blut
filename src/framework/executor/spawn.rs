// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Runtime spawn injection and pipeline-child launch preparation.

use super::*;

/// Distinguishes a best-effort malformed HPO delta from a fail-closed
/// training-I/O admission refusal.
pub(super) enum SpawnInjectionError {
    Structural(PlanError),
    /// An admission refusal, which fails the plan: a child's training-I/O
    /// profile or calibration, or a spawn whose custody tightening the
    /// job's log could not record (docs/EXPORT_BOUNDARY.md §4.2).
    TrainingIo(PlanError),
}

/// Reserve the exact canonical node ids/status indices for one manifest-sized
/// single-node map fan-out before its producer starts. The nodes stay dormant:
/// no root artifact, ready-set entry, cache write, directory, or lifecycle
/// event exists until the producer succeeds. Reserving up front gives private
/// early consumers the same `node_idx` and cache key the ordinary fan-out will
/// use, while the single-expansion optimizer rule keeps allocation order equal
/// to the default path.
pub(super) struct PreparedPipelineChildren {
    pub(super) children: Vec<PipelineChildSpec>,
    pub(super) profiles: Vec<(NodeId, ResolvedTrainingIoNode)>,
}

pub(super) fn local_pipeline_profiles(
    profiles: &[(NodeId, ResolvedTrainingIoNode)],
) -> HashMap<NodeId, ResolvedTrainingIoNode> {
    profiles
        .first()
        .map(|(_, selected)| HashMap::from([(0, selected.clone())]))
        .unwrap_or_default()
}

/// Result of the optional pipeline launch probe. `ResolvedFallback` is
/// distinct from `Declined`: once the child template's cookbook declaration
/// and calibration callback has run, ordinary fan-out must reuse that immutable
/// answer rather than invoking user code a second time.
pub(super) enum PipelineLaunchDecision {
    Declined,
    ResolvedFallback(HashMap<NodeId, ResolvedTrainingIoNode>),
    Launch(PipelineLaunch),
}

pub(super) struct PendingSpawn {
    pub(super) delta: crate::framework::control::SpawnDelta,
    /// `Some(empty)` is meaningful: the template was resolved and declared no
    /// training-I/O profile. `None` means this is an ordinary control/map spawn
    /// whose declaration has not run yet.
    pub(super) resolved_training_io: Option<HashMap<NodeId, ResolvedTrainingIoNode>>,
}

pub(super) struct PipelineReservationContext<'a> {
    pub(super) inherited_partition: Option<blut_types::partition::PartitionKey>,
    pub(super) env: &'a NodeEnv,
    pub(super) orig_n: usize,
    pub(super) appended_len: usize,
    pub(super) order_len: usize,
}

pub(super) struct PipelineLaunchContext<'a> {
    pub(super) inherited_partition: Option<blut_types::partition::PartitionKey>,
    pub(super) env: &'a NodeEnv,
    pub(super) orig_n: usize,
    pub(super) appended_len: usize,
    pub(super) order_len: usize,
    pub(super) inflight_keys: &'a HashSet<InvocationKey>,
    pub(super) spawn_capacity: usize,
}

pub(super) fn prepare_pipeline_children(
    expansion: &crate::framework::plan::MapExpansion,
    element_hashes: &[ContentHash],
    parent_logical: ContentHash,
    context: PipelineReservationContext<'_>,
) -> Result<PreparedPipelineChildren, SpawnInjectionError> {
    if expansion.template.nodes.len() != 1 || !expansion.template.edges.is_empty() {
        return Err(SpawnInjectionError::Structural(PlanError::Other(
            "pipeline witness requires a one-node map template".into(),
        )));
    }
    let base = (context.orig_n + context.appended_len) as NodeId;
    let base_label = expansion.label.clone().unwrap_or_else(|| "map".into());
    let mut reserved = Vec::with_capacity(element_hashes.len());
    let mut selected_profiles = Vec::new();

    // Every instance has the same one-node template, arguments, partition,
    // captured hints, and launch snapshot. Resolve that declaration exactly
    // once, then clone the concrete immutable profile onto each canonical
    // instance id. This also lets an invalid manifest cardinality be reconciled
    // without invoking cookbook calibration a second time.
    let mut representative = expansion
        .template
        .instantiate(format!("{base_label}[pipeline-template]"));
    if let Some(partition) = context.inherited_partition.clone() {
        representative = representative.with_partition(partition);
    }
    let local_profiles = context
        .env
        .training_io_resolver
        .resolve_injected_plan(&representative)
        .map_err(SpawnInjectionError::TrainingIo)?;
    let (mut nodes, edges, initial) = representative
        .into_parts()
        .map_err(SpawnInjectionError::Structural)?;
    if nodes.len() != 1 || !edges.is_empty() || !initial.is_empty() {
        return Err(SpawnInjectionError::Structural(PlanError::Other(
            "pipeline map template changed after optimizer certification".into(),
        )));
    }
    if local_profiles.keys().any(|local_id| *local_id != 0) {
        return Err(SpawnInjectionError::TrainingIo(PlanError::Other(
            "pipeline template resolved a non-root training I/O profile".into(),
        )));
    }
    let representative_profile = local_profiles.get(&0).cloned();
    let template_node = nodes.pop().expect("one-node pipeline template");

    // Build the full dormant batch before mutating coordinator topology. Any
    // structural arithmetic refusal therefore leaves no partial reservation.
    for (index, _element_hash) in element_hashes.iter().enumerate() {
        let gid = base + index as NodeId;
        let mut node = template_node.clone();
        node.id = gid;
        let node_idx = context.order_len as u32 + index as u32;
        let input_logical = map_element_logical(&parent_logical, index);
        let key = node_cache_key(&node, input_logical);
        if let Some(selected) = representative_profile.clone() {
            selected_profiles.push((gid, selected));
        }
        reserved.push(PipelineChildSpec {
            node,
            node_idx,
            input_logical,
            key,
        });
    }
    Ok(PreparedPipelineChildren {
        children: reserved,
        profiles: selected_profiles,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn commit_pipeline_children(
    prepared: PreparedPipelineChildren,
    env: &NodeEnv,
    appended: &mut Vec<crate::framework::plan::PlanNode>,
    order: &mut Vec<NodeId>,
    node_idx_of: &mut HashMap<NodeId, u32>,
    indeg: &mut HashMap<NodeId, usize>,
    succs: &mut HashMap<NodeId, Vec<NodeId>>,
) -> Result<Vec<PipelineChildSpec>, SpawnInjectionError> {
    env.install_training_io_profiles(prepared.profiles)
        .map_err(SpawnInjectionError::TrainingIo)?;
    let reserved = prepared.children;
    for child in &reserved {
        let gid = child.node.id;
        appended.push(child.node.clone());
        indeg.insert(gid, 0);
        succs.insert(gid, Vec::new());
        node_idx_of.insert(gid, child.node_idx);
        order.push(gid);
    }
    Ok(reserved)
}

pub(super) fn try_prepare_pipeline_launch(
    task: &mut NodeTask,
    expansion: &crate::framework::plan::MapExpansion,
    context: PipelineLaunchContext<'_>,
) -> Result<PipelineLaunchDecision, SpawnInjectionError> {
    use crate::framework::async_io::IoMode;
    let PipelineLaunchContext {
        inherited_partition,
        env,
        orig_n,
        appended_len,
        order_len,
        inflight_keys,
        spawn_capacity,
    } = context;

    if !expansion.pipeline
        || task.retry != crate::framework::retry::RetryPolicy::NONE
        || env.launch_target != crate::config::launcher::LaunchTarget::Local
    {
        return Ok(PipelineLaunchDecision::Declined);
    }
    let Some(selected) = env.training_io_node(task.node_id) else {
        return Ok(PipelineLaunchDecision::Declined);
    };
    let (capacity, max_item_bytes) = match selected.profile.pipeline {
        IoMode::Inline => return Ok(PipelineLaunchDecision::Declined),
        IoMode::Bounded {
            capacity,
            max_item_bytes,
        } if capacity > 0 && max_item_bytes > 0 => (capacity, max_item_bytes),
        IoMode::Bounded { .. } => return Ok(PipelineLaunchDecision::Declined),
    };
    let Some(element_kind) = task.stage.output_element_kind() else {
        return Ok(PipelineLaunchDecision::Declined);
    };
    let manifest_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        task.stage.pipeline_manifest_erased(&task.input, &task.args)
    }));
    let manifest = match manifest_result {
        Err(_) => {
            tracing::warn!(
                "pipeline manifest for stage '{}' panicked; declining optional overlap",
                task.stage.name()
            );
            return Ok(PipelineLaunchDecision::Declined);
        }
        Ok(result) => match result {
            Ok(Some(manifest)) if !manifest.element_hashes.is_empty() => manifest,
            Ok(_) => return Ok(PipelineLaunchDecision::Declined),
            Err(error) => {
                tracing::warn!(
                    "pipeline manifest for stage '{}' declined: {error}",
                    task.stage.name()
                );
                return Ok(PipelineLaunchDecision::Declined);
            }
        },
    };
    if manifest.element_hashes.len() > spawn_capacity {
        return Ok(PipelineLaunchDecision::Declined);
    }
    let predicted_parent_logical =
        crate::framework::artifact::list_content_hash_from_element_hashes(
            manifest.element_hashes.iter().copied(),
        );
    let prepared = prepare_pipeline_children(
        expansion,
        &manifest.element_hashes,
        predicted_parent_logical,
        PipelineReservationContext {
            inherited_partition,
            env,
            orig_n,
            appended_len,
            order_len,
        },
    )?;
    let resolved_fallback = || local_pipeline_profiles(&prepared.profiles);
    let mut predicted_keys = HashSet::with_capacity(prepared.children.len());
    for child in &prepared.children {
        if child.key == task.key
            || inflight_keys.contains(&child.key)
            || !predicted_keys.insert(child.key)
            || child.node.retry.unwrap_or_else(|| child.node.stage.retry())
                != crate::framework::retry::RetryPolicy::NONE
        {
            return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
        }
    }
    let profiles: HashMap<NodeId, &ResolvedTrainingIoNode> = prepared
        .profiles
        .iter()
        .map(|(node_id, selected)| (*node_id, selected))
        .collect();
    let mut child_request = None;
    for child in &prepared.children {
        let request = AdmissionRequest::for_stage(
            child.node.stage.as_ref(),
            &child.node.args,
            env.memory_budget_gib,
            profiles
                .get(&child.node.id)
                .map(|selected| &selected.profile),
            child.node.control.needs.as_ref(),
            env.node_cpu_admission,
        )
        .map_err(|error| SpawnInjectionError::Structural(PlanError::Other(error)))?;
        if child_request
            .as_ref()
            .is_some_and(|selected: &AdmissionRequest| selected != &request)
        {
            return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
        }
        child_request.get_or_insert(request);
    }
    let Some(child_request) = child_request else {
        return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
    };
    let parent_request = AdmissionRequest::for_task(task, env)
        .map_err(|error| SpawnInjectionError::Structural(PlanError::Other(error)))?;
    let Some(combined) =
        AdmissionRequest::combine_pipeline(parent_request, child_request, env.memory_budget_gib)
    else {
        return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
    };
    // With host admission (#138) every node, GPU or not, goes through the
    // host's ledger in acquire_admission; a pre-acquired private lease would
    // bypass it, so the pipelined lane declines.
    if env.host_admission.is_some() {
        return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
    }
    let Some(lease) = try_preacquire_admission(&combined, env) else {
        return Ok(PipelineLaunchDecision::ResolvedFallback(resolved_fallback()));
    };
    let (emitter, receiver) = crate::framework::stage::pipeline_channel(
        capacity,
        max_item_bytes,
        element_kind,
        task.stage.name(),
    );
    task.pipeline_emitter = Some(emitter);
    let producer_stage = task.stage.clone();
    let stages_root = env.job_dir.join("stages");
    let producer_final_stage_dir =
        stages_root.join(format!("{}-{}", task.node_idx, task.stage.name()));
    let producer_tmp_stage_dir = stages_root.join(format!(
        ".tmp-{}-{}-{}",
        task.node_idx,
        task.stage.name(),
        task.key.to_hex()
    ));
    Ok(PipelineLaunchDecision::Launch(PipelineLaunch {
        receiver,
        admission: Arc::new(lease),
        manifest,
        predicted_parent_logical,
        children: prepared.children,
        profiles: prepared.profiles,
        producer_stage,
        producer_tmp_stage_dir,
        producer_final_stage_dir,
        spawn_capacity,
        max_item_bytes,
    }))
}

impl std::fmt::Display for SpawnInjectionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Structural(error) | Self::TrainingIo(error) => error.fmt(formatter),
        }
    }
}

/// Inject a `Spawn` delta into the running parallel schedule (v0.20). The
/// sub-plan's local node ids `0..k` are relabelled to globals `base + l`
/// (`base = orig_n + appended.len()`), its nodes moved into `appended`, its
/// edges/in-degrees/successors/topo-order extended, its graph-inputs seeded as
/// root outputs, and its roots inserted into `ready`. Returns the count
/// injected. Rejects cyclic/empty sub-plans and any declaration larger than the
/// RAM envelope reserved before this execution began. Structural HPO errors
/// remain best-effort; training-I/O admission errors are distinguished so the
/// caller can fail closed before a child runs.
#[allow(clippy::too_many_arguments)]
pub(super) fn inject_spawn(
    delta: crate::framework::control::SpawnDelta,
    resolved_training_io: Option<HashMap<NodeId, ResolvedTrainingIoNode>>,
    inherited_partition: Option<blut_types::partition::PartitionKey>,
    inherited_seed: Option<u64>,
    env: &NodeEnv,
    memory_budget_gib: u32,
    orig_n: usize,
    appended: &mut Vec<crate::framework::plan::PlanNode>,
    all_edges: &mut Vec<crate::framework::plan::PlanEdge>,
    order: &mut Vec<NodeId>,
    node_idx_of: &mut HashMap<NodeId, u32>,
    indeg: &mut HashMap<NodeId, usize>,
    succs: &mut HashMap<NodeId, Vec<NodeId>>,
    ready: &mut BTreeSet<NodeId>,
    outputs: &mut HashMap<NodeId, ErasedArtifact>,
    logical_outputs: &mut HashMap<NodeId, ContentHash>,
) -> Result<usize, SpawnInjectionError> {
    use crate::framework::plan::PlanEdge;
    let crate::framework::control::SpawnDelta {
        mut subplan,
        root_seeds,
        ..
    } = delta;
    // A runtime-created node is still part of the partitioned execution that
    // created it. Bind the whole sub-plan before extracting its nodes so PBT,
    // TPE, and map shards cannot reuse another cell's cache entries.
    if let Some(partition) = inherited_partition {
        subplan = subplan.with_partition(partition);
    }
    // ... and to the run's seed, as a map template is: a seeded node the
    // policy left unbound runs with it and is keyed on it, so two seeds never
    // share a spawned trial's entry. A node the policy bound keeps its seed.
    if let Some(seed) = inherited_seed {
        subplan = subplan.with_inherited_seed(seed);
    }
    // Reject a runtime sub-plan whose largest declared stage exceeds the
    // whole-job RAM reservation. Silently clamping that stage to the smaller
    // semaphore would not reduce its real memory use and would let TPE/PBT
    // suggestions escape the envelope acquired before execution began.
    let spawn_gib = subplan
        .declared_footprint()
        .ram_bytes
        .div_ceil(crate::broker::footprint::GIB)
        .clamp(1, u64::from(u32::MAX)) as u32;
    if spawn_gib > memory_budget_gib {
        // STRUCTURAL, not TrainingIo: an oversized best-effort HPO suggestion is
        // dropped with a warning (the search continues), while the same error on
        // a REQUIRED map shard fails the plan — the map_spawn arm downstream
        // distinguishes the two. TrainingIo would make every oversized
        // suggestion fatal.
        return Err(SpawnInjectionError::Structural(PlanError::Other(format!(
            "runtime spawn requires {spawn_gib} GiB but this job reserved only {memory_budget_gib} GiB"
        ))));
    }

    // Local topo order (also the cycle/empty check) BEFORE we mutate anything.
    let local_order = subplan
        .topo_order()
        .map_err(SpawnInjectionError::Structural)?;
    // Spawn admission (docs/EXPORT_BOUNDARY.md §4.2): the sub-plan is judged
    // and recorded before it is injected, and one that is not Open tightens
    // an Open job, which runs on Restricted (O12). A tightening the job's
    // log cannot record cancels the run, and the sub-plan is not injected.
    // A run without a recorded custody is Restricted already.
    if let Some(run) = env.custody.run() {
        run.admit_spawn(&subplan).map_err(|error| {
            SpawnInjectionError::TrainingIo(PlanError::Other(error.to_string()))
        })?;
    }
    let base = (orig_n + appended.len()) as NodeId;
    // Resolve every declaring node from the SAME immutable launch witness as
    // the static plan. This happens before any structural mutation or ready-set
    // insertion, so a missing/oversized child profile fails closed rather than
    // running without its retained-byte bill.
    let local_profiles = match resolved_training_io {
        Some(profiles) => profiles,
        None => env
            .training_io_resolver
            .resolve_injected_plan(&subplan)
            .map_err(SpawnInjectionError::TrainingIo)?,
    };
    let (nodes, edges, initial) = subplan
        .into_parts()
        .map_err(SpawnInjectionError::Structural)?;
    let k = nodes.len();
    env.install_training_io_profiles(
        local_profiles
            .into_iter()
            .map(|(local_id, selected)| (base + local_id, selected)),
    )
    .map_err(SpawnInjectionError::TrainingIo)?;

    // Move nodes in LOCAL-ID ORDER so `appended[base - orig_n + l].id == base + l`
    // — the invariant `node_at` relies on. (Compiled sub-plans have node.id == its
    // index; assert it so a future builder change can't silently break the map.)
    for (local_id, mut node) in nodes.into_iter().enumerate() {
        debug_assert_eq!(
            node.id as usize, local_id,
            "spawned sub-plan node ids must be dense 0..k in index order"
        );
        let gid = base + local_id as NodeId;
        node.id = gid;
        appended.push(node);
        indeg.entry(gid).or_insert(0);
        succs.entry(gid).or_default();
    }
    // Relabel + wire edges.
    for e in &edges {
        let g = PlanEdge {
            from: base + e.from,
            to: base + e.to,
        };
        all_edges.push(g);
        *indeg.entry(g.to).or_insert(0) += 1;
        succs.entry(g.from).or_default().push(g.to);
    }
    // Seed the sub-plan's graph-inputs as root outputs (mirrors `prelude`).
    for (local_id, art) in initial {
        let gid = base + local_id;
        let lh = content_hash_from_erased(&art);
        outputs.insert(gid, art);
        logical_outputs.insert(gid, lh);
    }
    // Seed explicit root inputs (ADR 0078 `map_output`: the list element).
    // The seed carries its OWN logical hash (derived from the parent's logical
    // hash + element index) so children of a nondeterministic parent keep
    // stable cache keys across reruns.
    for (local_id, art, logical) in root_seeds {
        let gid = base + local_id;
        outputs.insert(gid, art);
        logical_outputs.insert(gid, logical);
    }
    // Extend topo order (node_idx == position) in the sub-plan's topo order.
    for &lid in &local_order {
        let gid = base + lid;
        node_idx_of.insert(gid, order.len() as u32);
        order.push(gid);
    }
    // Roots (global in-degree 0) become runnable now.
    for l in 0..k as NodeId {
        let gid = base + l;
        if indeg.get(&gid).copied().unwrap_or(0) == 0 {
            ready.insert(gid);
        }
    }
    Ok(k)
}
