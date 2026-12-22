// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Admission for HPO trials: each trial's recipe arguments, its selected
//! footprint, and the node resolver a dynamic search admits trials through.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HpoTrialAdmission {
    pub(super) resolved_footprint: crate::broker::Footprint,
    pub(super) sync_footprint: crate::broker::Footprint,
    pub(super) node: crate::framework::executor::TrainingIoNodeAdmission,
}

/// Resolve one trial's launch facts from the HPO job's immutable tenant
/// snapshot. This is also the callback body retained for runtime PBT/TPE
/// children, so fresh and injected trials cannot drift or re-probe.
pub(super) fn hpo_trial_admission(
    recipe: &str,
    recipe_args: &serde_json::Value,
    declared: Option<&(String, blut_types::envelope::ResourceEnvelope)>,
    snapshot: &crate::broker::ResourceSnapshot,
) -> HpoTrialAdmission {
    let admitted_workers = admitted_workers_for(recipe, recipe_args, declared, snapshot);
    let admitted_batch_size = admitted_workers.and_then(|workers| {
        admitted_batch_size_for(recipe, recipe_args, declared, workers, snapshot)
    });
    // ADR 0133 Phase D: the trial footprint resolves through the typed seam;
    // an undeclared trial bills the loud 2 GiB floor (strict-mode enforcement
    // happens at the outer launch gate, not per HPO trial).
    let tuned = admitted_workers.map(|w| (w, admitted_batch_size));
    let warm = warm_context(recipe_args);
    let resolved_footprint =
        plan_footprint_declared(declared, recipe, tuned, warm).unwrap_or_else(|| {
            tracing::debug!(
                "HPO trial recipe '{recipe}' declares no resource envelope; admission \
                 bills the 2G compatibility floor"
            );
            crate::broker::Footprint {
                ram_bytes: 2 * 1024 * 1024 * 1024,
                vram_mib: 0,
            }
        });
    let resolved_workers = admitted_workers.unwrap_or_else(|| {
        declared
            .and_then(|(_, e)| {
                e.cost_terms
                    .iter()
                    .find(|t| t.dimension == "workers")
                    .map(|t| t.declared_units)
            })
            .unwrap_or(crate::broker::footprint::UNCALIBRATED_WORKER_CAP)
    });
    let sync_footprint = sync_base_footprint(
        recipe_args,
        declared,
        admitted_batch_size,
        resolved_workers,
        resolved_footprint,
    );
    HpoTrialAdmission {
        resolved_footprint,
        sync_footprint,
        node: crate::framework::executor::TrainingIoNodeAdmission {
            admitted_decode_workers: admitted_workers,
            admitted_batch_size,
            cache_warm: warm_context(recipe_args),
            calibrated_base_floor_bytes: Some(sync_footprint.ram_bytes),
            selection_budget_bytes: None,
        },
    }
}

pub(super) fn hpo_trial_recipe_args(
    plan: &crate::framework::plan::CompiledPlan,
    trials: &[crate::hpo::TrialPlan],
) -> anyhow::Result<Vec<std::sync::Arc<serde_json::Value>>> {
    let nodes = plan.exec_view().nodes;
    trials
        .iter()
        .map(|trial| {
            nodes
                .get(trial.node_offset as usize)
                .and_then(|node| node.admission_scope_args.clone())
                .ok_or_else(|| {
                    anyhow!(
                        "HPO trial {} has no component admission provenance",
                        trial.trial_id
                    )
                })
        })
        .collect()
}

pub(super) fn hpo_trial_index(
    node: &crate::framework::plan::PlanNode,
    trial_recipe_args: &[std::sync::Arc<serde_json::Value>],
) -> Option<usize> {
    let admission_args = node.admission_scope_args.as_ref()?;
    trial_recipe_args
        .iter()
        .position(|trial_args| std::sync::Arc::ptr_eq(trial_args, admission_args))
}

pub(super) fn hpo_trial_of_topo(
    plan: &crate::framework::plan::CompiledPlan,
    trial_recipe_args: &[std::sync::Arc<serde_json::Value>],
) -> anyhow::Result<Vec<Option<u32>>> {
    let nodes = plan.exec_view().nodes;
    plan.topo_order()
        .map_err(|error| anyhow!("hpo plan topo order: {error}"))?
        .into_iter()
        .map(|node_id| {
            let node = &nodes[node_id as usize];
            let trial = hpo_trial_index(node, trial_recipe_args).ok_or_else(|| {
                anyhow!(
                    "optimized HPO node {} ({}) lost trial admission provenance",
                    node.id,
                    node.stage.name()
                )
            })?;
            u32::try_from(trial)
                .map(Some)
                .map_err(|_| anyhow!("HPO trial index {trial} exceeds u32"))
        })
        .collect()
}

/// Reserve the worst exact selected trial envelope. The executor gates
/// concurrency across trials, so HPO holds one whole-job tenant reservation;
/// its size is the component-wise maximum of the independently selected trial
/// envelopes. A trial with no declaring stage retains its exact legacy bill.
pub(super) fn hpo_selected_footprint(
    plan: &crate::framework::plan::CompiledPlan,
    trial_recipe_args: &[std::sync::Arc<serde_json::Value>],
    trials: &[HpoTrialAdmission],
    profiles: &std::collections::HashMap<
        crate::framework::plan::NodeId,
        crate::framework::TrainingIoProfile,
    >,
) -> anyhow::Result<crate::broker::Footprint> {
    if trial_recipe_args.len() != trials.len() {
        return Err(anyhow!(
            "HPO admission bookkeeping mismatch: {} trial args, {} trial envelopes",
            trial_recipe_args.len(),
            trials.len()
        ));
    }
    let nodes = plan.exec_view().nodes;
    let mut selected_ram = vec![None::<u64>; trials.len()];
    let mut declaring_nodes = vec![0usize; trials.len()];
    for (&node_id, profile) in profiles {
        let node = nodes
            .get(node_id as usize)
            .ok_or_else(|| anyhow!("selected HPO profile refers to missing node {node_id}"))?;
        let trial = hpo_trial_index(node, trial_recipe_args).ok_or_else(|| {
            anyhow!(
                "selected HPO node {} ({}) has no trial admission provenance",
                node.id,
                node.stage.name()
            )
        })?;
        declaring_nodes[trial] += 1;
        if declaring_nodes[trial] > 1 {
            return Err(anyhow!(
                "HPO trial {trial} declares async-I/O profiles on more than one node; exact whole-trial admission currently supports one declaring training node"
            ));
        }
        if profile.sync_base_bytes < trials[trial].sync_footprint.ram_bytes {
            return Err(anyhow!(
                "HPO trial {trial} selected profile base {} bytes is below calibrated floor {} bytes",
                profile.sync_base_bytes,
                trials[trial].sync_footprint.ram_bytes
            ));
        }
        let exact = profile
            .sync_base_bytes
            .checked_add(profile.billed_overhead_bytes)
            .ok_or_else(|| anyhow!("HPO trial {trial} async-I/O footprint overflow"))?;
        selected_ram[trial] = Some(exact);
    }

    let mut worst = crate::broker::Footprint {
        ram_bytes: 0,
        vram_mib: 0,
    };
    for (trial, selected) in trials.iter().zip(selected_ram) {
        worst.ram_bytes = worst
            .ram_bytes
            .max(selected.unwrap_or(trial.resolved_footprint.ram_bytes));
        worst.vram_mib = worst.vram_mib.max(trial.resolved_footprint.vram_mib);
    }
    Ok(worst)
}

/// The recipe's compile function, used to read a runtime-injected trial's OWN
/// declared resource envelope.
pub(super) type HpoCompileFn = fn(
    serde_json::Value,
) -> std::result::Result<
    crate::framework::plan::CompiledPlan,
    crate::framework::error::RecipeError,
>;

pub(super) fn hpo_node_admission_resolver(
    recipe: String,
    snapshot: crate::broker::ResourceSnapshot,
    initial: impl IntoIterator<Item = (std::sync::Arc<serde_json::Value>, HpoTrialAdmission)>,
    dynamic_limit: std::sync::Arc<std::sync::OnceLock<crate::broker::Footprint>>,
    compile_fn: Option<HpoCompileFn>,
) -> anyhow::Result<crate::framework::executor::TrainingIoNodeAdmissionResolver> {
    let mut initial_cache = std::collections::HashMap::new();
    for (recipe_args, admission) in initial {
        let key = crate::framework::CacheHandle::canonical_json_bytes(recipe_args.as_ref());
        if let Some(previous) = initial_cache.insert(key, admission)
            && previous != admission
        {
            return Err(anyhow!(
                "identical defaulted HPO recipe args resolved to conflicting admission facts"
            ));
        }
    }
    let cache = std::sync::Arc::new(std::sync::Mutex::new(initial_cache));
    Ok(std::sync::Arc::new(
        move |_stage_name, _node_args, recipe_args| {
            let key = crate::framework::CacheHandle::canonical_json_bytes(recipe_args);
            let admission = if let Some(admission) = cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&key)
                .copied()
            {
                admission
            } else {
                // Runtime-injected trial (a TPE / surrogate suggestion or a PBT
                // clone). Bill it its OWN declared envelope, read by compiling the
                // recipe over the child's args — exactly how an initial trial is
                // billed. Passing no envelope billed every child the 2 GiB
                // compatibility floor: a recipe declaring less than that was
                // refused against the held reservation on its first suggestion,
                // and one declaring more was under-billed.
                let declared = compile_fn
                    .and_then(|compile| compile(recipe_args.clone()).ok())
                    .and_then(|plan| plan.max_declared_envelope_in(0..plan.n_nodes() as u32));
                let admission =
                    hpo_trial_admission(&recipe, recipe_args, declared.as_ref(), &snapshot);
                let mut cached = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *cached.entry(key).or_insert(admission)
            };
            constrain_dynamic_hpo_admission(admission, dynamic_limit.get()).map(Some)
        },
    ))
}

/// A runtime PBT/TPE child must fit inside the one immutable reservation held
/// for this HPO job. Its resolved footprint and known VRAM cannot
/// exceed the initial worst trial, while profile selection receives the same
/// RAM ceiling so retained async bytes downgrade to Inline or refuse.
pub(super) fn constrain_dynamic_hpo_admission(
    admission: HpoTrialAdmission,
    limit: Option<&crate::broker::Footprint>,
) -> Result<crate::framework::executor::TrainingIoNodeAdmission, String> {
    let mut node = admission.node;
    let Some(limit) = limit else {
        return Ok(node);
    };
    // Compare like with like: the held limit is built from each initial
    // trial's resolved (or profile-selected) footprint, so a child is held to
    // its resolved footprint too. The sync footprint of a stage with no cost
    // terms is floored at 2 GiB for containment sizing only; counting it here
    // refused every child of a recipe that declares less than that. A
    // profile-declaring child is still bounded through `selection_budget_bytes`.
    let required_ram = admission.resolved_footprint.ram_bytes;
    if required_ram > limit.ram_bytes {
        return Err(format!(
            "runtime HPO child needs {required_ram} RAM bytes, above the held {}-byte tenant reservation",
            limit.ram_bytes
        ));
    }
    let required_vram = admission
        .resolved_footprint
        .vram_mib
        .max(admission.sync_footprint.vram_mib);
    if limit.vram_mib != 0 && required_vram > limit.vram_mib {
        return Err(format!(
            "runtime HPO child needs {required_vram} MiB VRAM, above the held {}-MiB reservation",
            limit.vram_mib
        ));
    }
    node.selection_budget_bytes = Some(limit.ram_bytes);
    Ok(node)
}

/// Returns the job id of the run that executed, or `None` for the read-only
/// subcommands. `blut study run` needs the id to read the trial stream back
/// out; resolving "the latest hpo job" afterwards would race a concurrent run.
/// The per-trial overlays plus the factory that compiles a suggested config
/// into a sub-plan.
///
/// Shared by the `tpe` and `surrogate` branches ON PURPOSE. Both need the same
/// three things — the overlays, the recipe's `compile_fn`, and a closure that
/// applies an overlay over the base args — and when this was duplicated, "one
/// application path" (the module-ownership invariant that CLI, TUI, local and
/// remote share one application module) was enforced by convention and a
/// test on the output. A shared helper enforces it structurally: the two
/// branches cannot drift on how a proposed trial becomes a node, because there
/// is only one place that decides.
pub(super) fn fresh_trial_factory(
    reg: &crate::framework::Catalog,
    name: &str,
    base_args: &serde_json::Value,
    trials: &[crate::hpo::TrialPlan],
) -> Result<(Vec<crate::hpo::Overlay>, crate::hpo::FreshFactory)> {
    let overlays: Vec<crate::hpo::Overlay> = trials.iter().map(|t| t.overlay.clone()).collect();
    let def = reg
        .find(name)
        .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
    let cfn = def.compile_fn;
    let base = base_args.clone();
    let factory: crate::hpo::FreshFactory = std::sync::Arc::new(move |overlay| {
        let mut a = base.clone();
        crate::hpo::apply_overlay(&mut a, overlay);
        cfn(a).map_err(|e| format!("{e}"))
    });
    Ok((overlays, factory))
}
