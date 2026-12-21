// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut hpo` — run/show/best over the HPO manifest.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

#[derive(Subcommand, Debug)]
// `Run` carries the full launch config (many flags) while `Show`/`Best` are
// tiny — a one-shot parse, so the size spread is harmless (boxing would only
// fight clap's derive).
#[allow(clippy::large_enum_variant)]
pub(super) enum HpoCommand {
    /// Tune a recipe's hyperparameters: run trials, stop the weak ones early.
    ///
    /// Samples trials from a search space, runs them as parallel nodes in one
    /// plan, and adaptively stops the underperformers.
    Run {
        /// Recipe name (the trial's base; the search space overlays its args).
        name: String,
        /// Base args as inline JSON (the fixed part; search dims overlay it).
        #[arg(long, default_value = "{}")]
        args: String,
        /// Search-space YAML file: a `dims:` map of dotted arg path →
        /// distribution, e.g. `lr: { dist: log_uniform, low: 1.0e-5, high: 1.0e-2 }`.
        /// `dist` is uniform | log_uniform | int_uniform | q_uniform (adds `q`) |
        /// choice (`choices: [...]`).
        #[arg(long)]
        space: Option<String>,
        /// Inline search dim(s): `--param 'lr=loguniform(1e-5,1e-2)'` (repeatable;
        /// merged over --space, later wins). At least one dim total is required.
        #[arg(long = "param", value_name = "NAME=FN(...)")]
        param: Vec<String>,
        /// Search algorithm: asha (default) | random | median | percentile |
        /// pbt (population-based; the recipe must accept a `resume_from` arg) |
        /// tpe (Parzen ask-tell) | surrogate (multi-objective GP + EHVI; needs
        /// --objectives, normally supplied by `blut study run`).
        #[arg(long, default_value = "asha")]
        algo: String,
        /// Objective metric: a dotted key read from each trial's StageStep
        /// payload (e.g. `eval.loss`). Defaults to the primary metric the
        /// recipe's cookbook declares; required when it declares none.
        #[arg(long)]
        metric: Option<String>,
        /// Optimization direction. Defaults to the direction the cookbook
        /// declares for the metric, else `max`.
        #[arg(long, value_parser = ["max", "min"])]
        mode: Option<String>,
        /// Declared objectives as JSON (`[{"name","metric","direction"}, …]`),
        /// required by `--algo surrogate`. This is how `blut study run` hands a
        /// multi-objective contract through the ONE launch path rather than
        /// standing up a second one; a single-objective run never sets it.
        #[arg(long)]
        objectives: Option<String>,
        /// Number of trials to sample.
        #[arg(long, default_value_t = 8)]
        max_trials: u32,
        /// RNG seed (reproducible sampling).
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// The StageStep key carrying the trial's BUDGET coordinate (epoch/step)
        /// — rung milestones + median comparisons key on equal budget.
        #[arg(long, default_value = "epoch")]
        metric_budget_key: String,
        /// ASHA reduction factor (keep top 1/eta at each rung).
        #[arg(long, default_value_t = 3)]
        eta: u32,
        /// ASHA min / max budget (in `metric_budget_key` units) + grace before
        /// any trial may be stopped.
        #[arg(long, default_value_t = 1)]
        min_budget: u32,
        #[arg(long, default_value_t = 0)]
        max_budget: u32,
        #[arg(long, default_value_t = 1)]
        grace: u32,
        /// median/percentile: stop a trial below this percentile of peers.
        #[arg(long, default_value_t = 50)]
        percentile: u32,
        /// Promote outputs to the global cache (shared trial-cache reuse).
        #[arg(long, default_value_t = false)]
        shared_cache: bool,
        /// Placement: local (default) | slurm | ray (per-trial; see `recipe run`).
        /// k8s, p2p and cloud are refused.
        #[arg(long, default_value = "local")]
        launcher: String,
        /// Force every declaring training stage onto its explicit Inline I/O
        /// profile. This is execution-only and does not change trial/cache identity.
        #[arg(long, default_value_t = false)]
        sync_io: bool,
        // ADR 0096.
        /// Tenant (`project[/domain]`) that owns this HPO job, cache,
        /// lineage row, and RAM sub-envelope.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Experiment/campaign name for lineage grouping. Defaults to the recipe.
        #[arg(long)]
        experiment: Option<String>,
        /// Print how the run ended as JSON, on the last line of stdout.
        #[arg(long)]
        json: bool,
    },
    /// Show a tuning job's trials, best first, with each trial's status.
    ///
    /// Read from `<job_dir>/hpo.json` and the job's status stream, so it works
    /// during a run and after it.
    Show {
        /// Job id (the `blut hpo run` output, or `blut jobs`). Defaults to the
        /// most recent HPO job.
        job: Option<String>,
        /// Emit JSON instead of the text table.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Print the best trial's hyperparameters, ready for `recipe run --args`.
    Best {
        /// Job id. Defaults to the most recent HPO job.
        job: Option<String>,
        /// Emit JSON (the overlay as an object) instead of the text summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

/// The objective of an HPO run: `--metric`, else the primary metric the
/// recipe's cookbook declares; `--mode`, else the direction the cookbook
/// declares for that metric, else `max`. The engine names no metric of its
/// own, so a recipe that declares none needs `--metric`.
pub(super) fn hpo_objective(
    reg: &crate::framework::Catalog,
    recipe: &str,
    metric: Option<String>,
    mode: Option<String>,
) -> Result<(String, String)> {
    let metric = metric
        .or_else(|| reg.primary_metric(recipe))
        .ok_or_else(|| {
            anyhow!(
                "{}",
                super::runs::no_metric_message("blut hpo run", Some(recipe), &[])
            )
        })?;
    let mode = mode.unwrap_or_else(|| {
        match reg.metric_maximizes(&metric) {
            Some(false) => "min",
            _ => "max",
        }
        .to_string()
    });
    Ok((metric, mode))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HpoTrialAdmission {
    resolved_footprint: crate::broker::Footprint,
    sync_footprint: crate::broker::Footprint,
    node: crate::framework::executor::TrainingIoNodeAdmission,
}

/// Resolve one trial's launch facts from the HPO job's immutable tenant
/// snapshot. This is also the callback body retained for runtime PBT/TPE
/// children, so fresh and injected trials cannot drift or re-probe.
fn hpo_trial_admission(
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

fn hpo_trial_recipe_args(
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

fn hpo_trial_index(
    node: &crate::framework::plan::PlanNode,
    trial_recipe_args: &[std::sync::Arc<serde_json::Value>],
) -> Option<usize> {
    let admission_args = node.admission_scope_args.as_ref()?;
    trial_recipe_args
        .iter()
        .position(|trial_args| std::sync::Arc::ptr_eq(trial_args, admission_args))
}

fn hpo_trial_of_topo(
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
fn hpo_selected_footprint(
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

/// The seed for a model-based sampler (TPE, surrogate) that runs AFTER the
/// random initial population. Both samplers fall back to random draws until
/// they have enough observations; seeded with the population's own seed, those
/// draws replayed the population exactly and re-ran trials already evaluated.
fn follow_up_seed(seed: u64) -> u64 {
    seed ^ 0x9E37_79B9_7F4A_7C15
}

/// The recipe's compile function, used to read a runtime-injected trial's OWN
/// declared resource envelope.
type HpoCompileFn = fn(
    serde_json::Value,
) -> std::result::Result<
    crate::framework::plan::CompiledPlan,
    crate::framework::error::RecipeError,
>;

fn hpo_node_admission_resolver(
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
fn constrain_dynamic_hpo_admission(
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
fn fresh_trial_factory(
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

pub(super) async fn run_hpo(
    reg: &crate::framework::Catalog,
    cmd: HpoCommand,
) -> Result<Option<String>> {
    use crate::framework::ExecCtx;
    use crate::hpo::{RandomSampler, Sampler, SearchSpace};

    // The read-only subcommands need no executor — dispatch (borrowing `cmd`) and
    // return before the launch machinery; only `Run` falls through.
    match &cmd {
        HpoCommand::Show { job, json } => return run_hpo_show(job.clone(), *json).map(|()| None),
        HpoCommand::Best { job, json } => return run_hpo_best(job.clone(), *json).map(|()| None),
        HpoCommand::Run { .. } => {}
    }
    let HpoCommand::Run {
        name,
        args,
        space,
        param,
        algo,
        metric,
        mode,
        objectives,
        max_trials,
        seed,
        metric_budget_key,
        eta,
        min_budget,
        max_budget,
        grace,
        percentile,
        shared_cache,
        launcher,
        sync_io,
        tenant,
        experiment,
        json: _,
    } = cmd
    else {
        unreachable!("non-Run HpoCommand variants dispatched above")
    };

    // Base args (the fixed part; search dims overlay each trial).
    let base_args: serde_json::Value =
        serde_json::from_str(&args).map_err(|e| anyhow!("--args is not valid JSON: {e}"))?;
    let source_args = base_args.clone();

    // Search space: YAML file (if any) then inline --param (later wins), validate.
    let mut sp = match &space {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read search-space file {path}"))?;
            SearchSpace::from_yaml(&text).map_err(|e| anyhow!("{e}"))?
        }
        None => SearchSpace::default(),
    };
    for p in &param {
        let (dim, dist) = SearchSpace::parse_param(p).map_err(|e| anyhow!("{e}"))?;
        sp.dims.insert(dim, dist);
    }
    sp.validate()
        .map_err(|e| anyhow!("invalid search space: {e}"))?;

    // Sampler — random/median/percentile/asha/pbt all sample the INITIAL
    // population randomly (they differ in the control policy below: early-stop
    // for median/asha, exploit/explore clones for pbt). TPE lands in a later
    // slice (model-based sampler).
    let mut sampler: Box<dyn Sampler> = match algo.as_str() {
        // TPE's initial population is also random (the model-based ask conditions
        // on completed trials, which arrive only at runtime via the policy).
        "random" | "median" | "percentile" | "asha" | "pbt" | "tpe" | "surrogate" => {
            Box::new(RandomSampler::new(seed))
        }
        other => {
            return Err(anyhow!(
                "--algo '{other}' is not recognized — v0.20 ships \
                 random/median/percentile/asha/pbt/tpe/surrogate"
            ));
        }
    };

    let launch_target: crate::config::launcher::LaunchTarget =
        launcher.parse().map_err(|e| anyhow!("{e}"))?;
    if launch_target == crate::config::launcher::LaunchTarget::K8s {
        return Err(anyhow!(crate::config::k8s_cluster::refuse_surface(
            "`hpo` studies"
        )));
    }
    // `study run` comes through here too.
    crate::config::launcher::check_launcher_placeable(launch_target, "`hpo` and `study` trials")
        .map_err(|e| anyhow!("{e}"))?;
    let (metric, mode) = hpo_objective(reg, &name, metric, mode)?;
    let tenant = crate::tenant::Tenant::parse(&tenant)
        .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
    // The marker records the UNION of every dataset any trial can reach: the
    // base args, plus each per-dimension `Choice`. A `Choice` may itself be a
    // `dataset://` handle, and it is substituted into the args a trial actually
    // runs — so recording only the base would leave those trials' data
    // unattributable, which is the exact hole this reporting exists to close.
    let (base_args, mut resolved_handles) =
        crate::registry_args::resolve_recipe_args_reported(base_args, &tenant, launch_target)
            .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    for (dimension, distribution) in &mut sp.dims {
        if let crate::hpo::Dist::Choice { choices } = distribution {
            for choice in choices {
                let (resolved, handles) = crate::registry_args::resolve_recipe_args_reported(
                    std::mem::take(choice),
                    &tenant,
                    launch_target,
                )
                .map_err(|e| {
                    anyhow!("registry arg resolution for HPO dimension '{dimension}': {e}")
                })?;
                *choice = resolved;
                resolved_handles.absorb(handles);
            }
        }
    }
    let tenant_admission = crate::broker::tenant_quota::TenantAdmission::prepare(tenant.clone())
        .map_err(|e| anyhow!("tenant admission: {e}"))?;

    // Fan-out: N sampled trials → one merged plan.
    let (plan, trials) = crate::hpo::plan_build::build_hpo_plan(
        reg,
        &name,
        &base_args,
        &sp,
        sampler.as_mut(),
        max_trials,
    )
    .map_err(|e| anyhow!("{e}"))?;
    eprintln!(
        "hpo {name}: {} trials, {} nodes (algo={algo}, metric={metric}, mode={mode})",
        trials.len(),
        plan.n_nodes()
    );

    // `from_components` keeps each defaulted trial recipe args behind a private,
    // admission-only Arc. The Arc identity survives optimization/DCE and remains
    // distinct even when a sampler repeats an identical overlay.
    let trial_recipe_args = hpo_trial_recipe_args(&plan, &trials)?;
    // ADR 0133: bill each trial its OWN declared envelope (node-range scoped) —
    // a small trial is never billed the biggest trial's footprint.
    let trial_envelopes: Vec<_> = trials
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let end = trials
                .get(i + 1)
                .map(|n| n.node_offset)
                .unwrap_or(plan.n_nodes() as u32);
            plan.max_declared_envelope_in(t.node_offset..end)
        })
        .collect();
    let trial_admissions: Vec<_> = trial_recipe_args
        .iter()
        .zip(&trial_envelopes)
        .map(|(args, env)| {
            hpo_trial_admission(&name, args, env.as_ref(), tenant_admission.snapshot())
        })
        .collect();
    let dynamic_admission_limit = std::sync::Arc::new(std::sync::OnceLock::new());
    let node_admission = hpo_node_admission_resolver(
        name.clone(),
        tenant_admission.snapshot().clone(),
        trial_recipe_args
            .iter()
            .cloned()
            .zip(trial_admissions.iter().copied()),
        std::sync::Arc::clone(&dynamic_admission_limit),
        reg.find(&name).map(|def| def.compile_fn),
    )?;

    // Job + ExecCtx — mirror run_one_recipe while retaining one immutable HPO
    // admission witness for both initial and runtime-injected trials.
    let job_id = crate::jobs::new_job_id();
    let job_dir = crate::paths::jobs_dir()?.join(&job_id);
    let launch = super::launch_options::LaunchOptions::default().resolve()?;
    let mut ctx = launch.apply(ExecCtx::new(job_dir.clone()));
    ctx = ctx.with_tenant(tenant.clone());
    ctx = ctx.with_sync_io(sync_io);

    if let Some(budget) = tenant_admission
        .executor_budget_gib(crate::broker::admission::DEFAULT_FLOOR_GIB)
        .map_err(|e| anyhow!("tenant admission: {e}"))?
    {
        ctx = ctx.with_memory_budget(budget);
    }
    ctx = ctx.with_launch_target(launch_target);
    ctx = ctx.with_fb_warm(warm_context(&base_args));
    if let Some(budget_bytes) =
        training_io_live_budget_bytes(tenant_admission.snapshot(), launch_target)
    {
        ctx = ctx.with_training_io_selection_budget_bytes(budget_bytes);
    }
    ctx = ctx.with_training_io_node_admission_resolver(node_admission);
    // Trials are independent branches of one plan: one that crashes is
    // recorded as failed and pruned, never a reason to cancel its siblings.
    ctx = ctx.with_isolated_stage_failures();
    if shared_cache && let Some(global) = crate::framework::CacheHandle::default_global_path() {
        std::fs::create_dir_all(&global)
            .with_context(|| format!("create global cache dir {}", global.display()))?;
        let cache_handle = (*ctx.cache)
            .clone()
            .with_global(global)
            .with_tenant(&tenant);
        ctx.cache = std::sync::Arc::new(cache_handle);
    }

    // Force the HPO fan-out through the parallel optimizer, then select every
    // initial declaring node exactly once in the post-DCE id space. The normal
    // execute entry point consumes this private witness and cannot prepare a
    // second time.
    let plan = crate::framework::executor::prepare_plan_for_parallel_execution(plan, &mut ctx)
        .map_err(|error| anyhow!("hpo '{name}' execution preparation: {error}"))?;
    let footprint = hpo_selected_footprint(
        &plan,
        &trial_recipe_args,
        &trial_admissions,
        &ctx.training_io_profiles,
    )?;
    dynamic_admission_limit
        .set(footprint)
        .map_err(|_| anyhow!("HPO dynamic admission limit was already initialized"))?;

    // Trial→topo is derived only after optimization because lifecycle node_idx
    // is a post-DCE topo position. Arc provenance keeps repeated overlays
    // distinct without putting trial identity into cache keys.
    let trial_of_topo = hpo_trial_of_topo(&plan, &trial_recipe_args)?;
    let hpo_manifest = {
        use crate::hpo::{HpoManifest, TrialRec};
        let mut nodes_per_trial = vec![0u32; trials.len()];
        for trial in trial_of_topo.iter().flatten() {
            let count = nodes_per_trial
                .get_mut(*trial as usize)
                .ok_or_else(|| anyhow!("optimized HPO topo refers to unknown trial {trial}"))?;
            *count = count
                .checked_add(1)
                .ok_or_else(|| anyhow!("HPO trial {trial} node count overflow"))?;
        }
        let recs: Vec<TrialRec> = trials
            .iter()
            .enumerate()
            .map(|(i, trial)| TrialRec {
                trial_id: trial.trial_id,
                overlay: trial.overlay.clone(),
                n_nodes: nodes_per_trial[i],
            })
            .collect();
        HpoManifest {
            recipe: name.to_string(),
            algo: algo.clone(),
            metric: metric.clone(),
            mode: mode.clone(),
            budget_key: metric_budget_key.clone(),
            trials: recs,
            trial_of_topo: trial_of_topo.clone(),
        }
    };
    // The live trial map a spawning policy (TPE, surrogate, PBT) shares with
    // `hpo.json`: every trial it spawns is recorded there as it is injected,
    // so the leaderboard and a study's front rank it like an initial trial.
    let trial_book = std::sync::Arc::new(crate::hpo::TrialBook::persisted(
        hpo_manifest.clone(),
        job_dir.clone(),
    ));

    // Early-stop scheduler. The scheduler maps each StageStep's topo node_idx ->
    // trial, reads the objective + budget, and KillBranch-es underperformers:
    // median/percentile cut at the p-th percentile of peers at the same budget;
    // ASHA culls to the top 1/eta only at rung milestones. Random has
    // control=None (no early stop).
    if matches!(algo.as_str(), "median" | "percentile" | "asha") {
        use crate::hpo::{AshaStop, EarlyStop, HpoScheduler, MedianStop};
        let strategy: Box<dyn EarlyStop> = match algo.as_str() {
            "asha" => {
                if min_budget == 0 {
                    return Err(anyhow!("asha needs --min-budget >= 1 (the first rung)"));
                }
                if max_budget <= min_budget {
                    return Err(anyhow!(
                        "asha needs --max-budget ({max_budget}) > --min-budget ({min_budget})"
                    ));
                }
                let asha = AshaStop::from_budgets(min_budget as u64, max_budget as u64, eta);
                eprintln!("hpo: asha rungs={:?} eta={eta}", asha.rungs);
                Box::new(asha)
            }
            "median" => Box::new(MedianStop {
                percentile: 50.0,
                min_peers: 2,
            }),
            _ => Box::new(MedianStop {
                percentile: percentile as f64,
                min_peers: 2,
            }),
        };
        let sched = HpoScheduler::new(
            trial_of_topo,
            metric.clone(),
            metric_budget_key.clone(),
            mode == "max",
            grace as u64,
            strategy,
        );
        ctx = ctx.with_control(with_nan_safety(std::sync::Arc::new(sched)));
        eprintln!(
            "hpo: {algo} early-stop (metric={metric} {mode}, budget-key={metric_budget_key}, grace={grace})"
        );
    } else if algo == "pbt" {
        // Population-Based Training: at each rung a below-quantile trial is
        // KillBranch'd and a perturbed clone of the best survivor is Spawn'd,
        // warm-started from the winner's checkpoint dir (`--resume-from`, baked
        // into the clone's args by the factory below).
        use crate::hpo::{PbtConfig, PbtPolicy, PbtTrial};
        if min_budget == 0 || max_budget <= min_budget {
            return Err(anyhow!(
                "pbt needs --min-budget >= 1 and --max-budget > --min-budget (the rungs)"
            ));
        }
        let rungs = crate::hpo::AshaStop::rung_ladder(min_budget as u64, max_budget as u64, eta);
        // Each trial's checkpoint dir = its TERMINAL node's stage dir
        // (`<job_dir>/stages/<topo_idx>-<stage>`); a clone resumes from the
        // winner's. The terminal node is the last topo position the trial owns.
        let pg = plan
            .graph_structure()
            .map_err(|e| anyhow!("pbt: plan graph: {e}"))?;
        let mut terminal_topo: Vec<Option<usize>> = vec![None; trials.len()];
        for (p, t) in trial_of_topo.iter().enumerate() {
            if let Some(t) = t {
                terminal_topo[*t as usize] = Some(p); // topo ascending → last wins
            }
        }
        let pbt_trials: Vec<PbtTrial> = trials
            .iter()
            .enumerate()
            .map(|(i, tp)| {
                let resume_dir = terminal_topo[i]
                    .and_then(|p| pg.nodes.get(p))
                    .map(|n| {
                        job_dir
                            .join("stages")
                            .join(format!("{}-{}", n.idx, n.stage_name))
                    })
                    .unwrap_or_else(|| job_dir.clone());
                PbtTrial {
                    overlay: tp.overlay.clone(),
                    resume_dir,
                }
            })
            .collect();
        // The clone factory: perturbed overlay + `resume_from` arg → recompile.
        // `compile_fn` is a plain fn pointer (`'static`), so it captures cleanly.
        let def = reg
            .find(&name)
            .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
        let cfn = def.compile_fn;
        // Every PBT clone is the recipe recompiled with a `resume_from` arg. A
        // recipe that does not take one ran the initial population, culled it,
        // and then only logged "clone factory failed" for every clone: PBT
        // degraded to a percentile cull without saying so. Refuse up front.
        pbt_preflight(&name, cfn, &base_args, trials.first().map(|t| &t.overlay))?;
        let base_for_factory = base_args.clone();
        let factory: crate::hpo::TrialFactory = std::sync::Arc::new(move |overlay, resume| {
            let mut a = base_for_factory.clone();
            crate::hpo::apply_overlay(&mut a, overlay);
            if let Some(obj) = a.as_object_mut() {
                obj.insert(
                    "resume_from".into(),
                    serde_json::json!(resume.resume_dir.to_string_lossy()),
                );
            }
            cfn(a).map_err(|e| format!("{e}"))
        });
        let cfg = PbtConfig {
            metric_key: metric.clone(),
            budget_key: metric_budget_key.clone(),
            maximize: mode == "max",
            rungs: rungs.clone(),
            bottom_quantile: percentile as f64,
            min_peers: 2,
            max_spawns: (max_trials as usize).saturating_mul(8).max(1),
        };
        let sched = PbtPolicy::new(trial_of_topo, pbt_trials, sp.clone(), cfg, factory, seed)
            .with_trial_book(std::sync::Arc::clone(&trial_book));
        ctx = ctx.with_control(with_nan_safety(std::sync::Arc::new(sched)));
        eprintln!(
            "hpo: pbt rungs={rungs:?} (metric={metric} {mode}, cull<p{percentile}, resume-on-promote)"
        );
    } else if algo == "tpe" {
        // TPE: the fan-out is the random initial population; as each trial
        // completes (reaches --max-budget) the policy tells the Parzen model and
        // Spawns a fresh suggested trial (no resume — TPE explores fresh).
        use crate::hpo::{TpeConfig, TpePolicy, TpePolicyConfig, TpeSampler};
        if max_budget == 0 {
            return Err(anyhow!(
                "tpe needs --max-budget >= 1 (the per-trial completion budget)"
            ));
        }
        let (trial_overlays, factory) = fresh_trial_factory(reg, &name, &base_args, &trials)?;
        let sampler = TpeSampler::new(
            TpeConfig {
                maximize: mode == "max",
                ..TpeConfig::default()
            },
            follow_up_seed(seed),
        );
        let cfg = TpePolicyConfig {
            metric_key: metric.clone(),
            budget_key: metric_budget_key.clone(),
            max_budget: max_budget as u64,
            max_spawns: (max_trials as usize).max(1),
        };
        let sched = TpePolicy::new(
            trial_of_topo,
            trial_overlays,
            sp.clone(),
            cfg,
            sampler,
            factory,
        )
        .with_trial_book(std::sync::Arc::clone(&trial_book));
        ctx = ctx.with_control(with_nan_safety(std::sync::Arc::new(sched)));
        eprintln!(
            "hpo: tpe (metric={metric} {mode}, complete@{max_budget}, ≤{max_trials} suggested)"
        );
    } else if algo == "surrogate" {
        // ADR 0109's multi-objective driver. Shares the tpe branch's shape
        // exactly — same overlays, same compile_fn factory, same control seam —
        // so a study and an HPO run cannot diverge on how a proposed trial
        // becomes a node.
        if max_budget == 0 {
            // `budget >= max_budget` is vacuously true at 0 on a u64, so every
            // trial would count as COMPLETE on its first reporting step and the
            // surrogate would fit on epoch-0 values while calling them results.
            // The tpe branch guards the same way.
            return Err(anyhow!(
                "surrogate needs --max-budget >= 1 (the per-trial completion budget); \
                 at 0 a trial is 'complete' on its first step and the model learns \
                 from unfinished trials"
            ));
        }
        let objectives_json = objectives.as_deref().ok_or_else(|| {
            anyhow!(
                "--algo surrogate needs --objectives: it scores candidates by                  expected hypervolume improvement over a declared objective                  VECTOR, and there is no meaningful default. `blut study run`                  supplies it from the study spec."
            )
        })?;
        let objs: Vec<crate::hpo::study::Objective> = serde_json::from_str(objectives_json)
            .map_err(|e| anyhow!("--objectives is not a valid objective list: {e}"))?;

        let (trial_overlays, factory) = fresh_trial_factory(reg, &name, &base_args, &trials)?;
        let names: Vec<String> = objs.iter().map(|o| o.name.clone()).collect();
        let cfg = crate::hpo::SurrogateConfig {
            objectives: objs,
            budget_key: metric_budget_key.clone(),
            max_budget: max_budget as u64,
            max_spawns: (max_trials as usize).max(1),
            ..crate::hpo::SurrogateConfig::default()
        };
        // Construction REFUSES a study it cannot actually search (not exactly
        // two objectives, empty space, no spawn budget) rather than degrading
        // to random — surfaced here as a launch error, before any trial runs.
        let sched = crate::hpo::SurrogatePolicy::new(
            trial_of_topo,
            trial_overlays,
            sp.clone(),
            cfg,
            factory,
            follow_up_seed(seed),
        )
        .map_err(|e| anyhow!("{e}"))?
        .with_trial_book(std::sync::Arc::clone(&trial_book));
        ctx = ctx.with_control(with_nan_safety(std::sync::Arc::new(sched)));
        eprintln!(
            "hpo: surrogate/EHVI (objectives={}, complete@{max_budget}, ≤{max_trials} suggested)",
            names.join(", ")
        );
    }

    // Preparation and algorithm validation above are side-effect free with
    // respect to the job registry. Materialize only when this launch is ready
    // to enter the same reservation/lock/execution path as a prepared recipe.
    let materialized_job_dir = crate::paths::job_dir(&job_id)?;
    debug_assert_eq!(materialized_job_dir, job_dir);
    crate::jobs::write_tenant(&job_id, &tenant)
        .with_context(|| format!("persist tenant for {job_id}"))?;
    crate::jobs::write_experiment(&job_id, experiment.as_deref().unwrap_or(&name))
        .with_context(|| format!("persist experiment for {job_id}"))?;
    hpo_manifest
        .write_to(&job_dir)
        .with_context(|| format!("write hpo manifest for {job_id}"))?;

    // A block, so nothing here is held across the awaits below.
    {
        let marker = RecipeMarker {
            name: name.to_string(),
            args: base_args.clone(),
            source_args: Some(source_args),
            resolved_handles,
            launcher: Some(launch_target.as_str().to_string()),
        };
        marker.write_to(&job_dir)?;
        crate::jobs::write_state(&job_id, JobState::Running)
            .with_context(|| format!("write Running state for {job_id}"))?;
        // A search is a run of the recipe (D10): one RunStarted, one RunEnded.
        let run_facts =
            crate::run_record::surface_facts(reg, &name, crate::run_ledger::Intent::Probe);
        crate::run_record::start_run(
            &job_id,
            &tenant,
            &crate::run_record::LaunchFacts {
                recipe: &name,
                args: &base_args,
                experiment: experiment.as_deref(),
                run_facts: Some(&run_facts),
                handles: Some(&marker.resolved_handles),
            },
        )
        .with_context(|| format!("record the start of {job_id} in the run ledger"))?;
    }
    let _driver = crate::jobs::record_driver(&job_id);
    crate::python_kill::bind_current_job(job_id.clone());
    install_cancel_handler(ctx.cancel.clone());

    // Admission gate on a SINGLE trial's footprint — the executor's per-stage
    // memory admission gates concurrency ACROSS trials, so the box can't OOM
    // even with the full fan-out in flight (memory-admission, unchanged).
    let super::launch_admission::LaunchGuards {
        reservation: _tenant_reservation,
        lock,
        ticker: _presence_ticker,
        supersede: _supersede,
    } = match super::launch_admission::reserve_and_lock(
        super::launch_admission::LaunchLockRequest {
            runs_here: true,
            tenant_admission: &tenant_admission,
            footprint: &footprint,
            device_index: None,
            holder: format!("blut-hpo:{job_id}"),
            job_id: &job_id,
            launch: &launch,
        },
    ) {
        Ok(guards) => guards,
        Err(error) => {
            crate::python_kill::unbind_current_job();
            let _ = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::State,
            );
            return Err(match error {
                super::launch_admission::LaunchLockError::Admission(reason) => {
                    anyhow!("hpo '{name}' admission refused: {reason}")
                }
                super::launch_admission::LaunchLockError::Lock(e) => {
                    anyhow!("acquire_exclusive: {e}")
                }
            });
        }
    };
    eprintln!("job    {job_id}");
    eprintln!("dir    {}", job_dir.display());
    if let Some(lock) = &lock {
        tracing::debug!("lock   {}", lock.path().display());
    }

    persist_plan_graph(&plan, &job_dir);
    let result = crate::framework::execute_plan(plan, ctx).await;
    drop(lock);
    crate::python_kill::unbind_current_job();
    match result {
        Ok(_) => {
            // Trials run isolated: a crashed trial is recorded as failed and the
            // rest of the search continues, so the plan succeeding says nothing
            // about the search. It succeeded if at least one trial completed and
            // reported the objective; a search that ranked nothing (every trial
            // failed, or a typo'd `--metric`) exits non-zero.
            let lines = crate::jobs::read_status_lines(&job_id).unwrap_or_default();
            let manifest_now = crate::hpo::HpoManifest::read_from(&job_dir)
                .unwrap_or_else(|| hpo_manifest.clone());
            let outcome = hpo_outcome(&manifest_now, &metric, &lines, &job_id);
            let state = if outcome.is_ok() {
                JobState::Done
            } else {
                JobState::Failed
            };
            crate::run_record::finish_run(&job_id, state, &crate::run_record::OutcomeSrc::State)
                .with_context(|| format!("write final state for {job_id}"))?;
            let ledger_state = if outcome.is_ok() { "done" } else { "failed" };
            if let Err(e) = crate::lineage_db::ingest_job(&job_id, &name, ledger_state) {
                tracing::warn!("lineage index {job_id}: {e}");
            }
            let summary = outcome?;
            for (trial, err) in &summary.failed {
                eprintln!("hpo: trial {trial} failed (recorded; the search continued): {err}");
            }
            eprintln!(
                "hpo done: {} trials ({} completed, {} stopped early, {} failed; job {job_id}). \
                 Leaderboard: `blut hpo show {job_id}`; winning config: `blut hpo best {job_id}`.",
                summary.total,
                summary.completed,
                summary.stopped,
                summary.failed.len()
            );
            Ok(Some(job_id))
        }
        Err(e) => {
            let _ = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::Plan(&e),
            );
            if let Err(ie) = crate::lineage_db::ingest_job(&job_id, &name, "failed") {
                tracing::warn!("lineage index {job_id}: {ie}");
            }
            // See the `plan execution failed` site in `run_plan_cmd` — same
            // chain-preservation rationale (ADR 0072 A2).
            Err(anyhow::Error::from(e).context("hpo plan execution failed"))
        }
    }
}

/// Refuse `--algo pbt` for a recipe that cannot be warm-started: one whose
/// args compile without `resume_from` but not with it.
fn pbt_preflight(
    name: &str,
    compile: HpoCompileFn,
    base_args: &serde_json::Value,
    overlay: Option<&crate::hpo::Overlay>,
) -> Result<()> {
    let mut args = base_args.clone();
    if let Some(overlay) = overlay {
        crate::hpo::apply_overlay(&mut args, overlay);
    }
    if compile(args.clone()).is_err() {
        // The plain trial does not compile either; the ordinary trial compile
        // reports that with its own message.
        return Ok(());
    }
    if let Some(obj) = args.as_object_mut() {
        obj.insert("resume_from".into(), serde_json::json!("pbt-preflight"));
    }
    compile(args).map(|_| ()).map_err(|e| {
        anyhow!(
            "--algo pbt warm-starts each clone by passing `resume_from` (the \
             winner's stage dir) to the recipe, and '{name}' does not accept it: {e}. \
             Add a `resume_from` arg to the recipe, or use asha / median / percentile."
        )
    })
}

/// `Some(error)` when no `StageStep` in the job's status stream carries
/// `metric` (dotted path), naming the step keys that WERE reported.
fn unreported_metric_error(
    metric: &str,
    status_lines: &[String],
    job_id: &str,
) -> Option<anyhow::Error> {
    let mut seen = std::collections::BTreeSet::new();
    for line in status_lines {
        let Ok(event) = serde_json::from_str::<crate::framework::status::StageEvent>(line) else {
            continue;
        };
        let crate::framework::status::StageEvent::StageStep { update, .. } = event else {
            continue;
        };
        // The same reader the schedulers and the leaderboard use.
        if crate::hpo::scheduler::dotted_f64(&update, metric).is_some() {
            return None;
        }
        if let Some(obj) = update.as_object() {
            seen.extend(obj.keys().cloned());
        }
    }
    let seen = if seen.is_empty() {
        "none (no trial emitted a step)".to_string()
    } else {
        seen.into_iter().collect::<Vec<_>>().join(", ")
    };
    Some(anyhow!(
        "no trial reported the objective metric '{metric}' (job {job_id}); \
         step keys reported: {seen}. Check --metric."
    ))
}

/// Resolve the HPO job to inspect: an explicit id (via `jobs::resolve_job_id`,
/// so a prefix works) or — when omitted — the most recent job carrying an
/// `hpo.json` manifest (job ids are timestamp-monotonic, sorted ascending).
pub(super) fn resolve_hpo_job(job: Option<String>) -> Result<(String, crate::hpo::HpoManifest)> {
    let load = |id: &str| -> Option<crate::hpo::HpoManifest> {
        let dir = crate::paths::job_dir(id).ok()?;
        crate::hpo::HpoManifest::read_from(&dir)
    };
    let id = match job {
        Some(q) => crate::jobs::resolve_job_id(&q).map_err(|e| anyhow!("{e}"))?,
        None => crate::jobs::list_jobs()
            .map_err(|e| anyhow!("list jobs: {e}"))?
            .into_iter()
            .rev()
            .map(|s| s.id)
            .find(|id| load(id).is_some())
            .ok_or_else(|| anyhow!("no HPO jobs found (run `blut hpo run ...` first)"))?,
    };
    let manifest =
        load(&id).ok_or_else(|| anyhow!("job '{id}' has no hpo.json (not an HPO run?)"))?;
    Ok((id, manifest))
}

/// `blut hpo show [job] [--json]` — the trial leaderboard.
pub(super) fn run_hpo_show(job: Option<String>, json: bool) -> Result<()> {
    let (id, manifest) = resolve_hpo_job(job)?;
    let lines = crate::jobs::read_status_lines(&id).map_err(|e| anyhow!("read status: {e}"))?;
    let board = crate::hpo::leaderboard(&manifest, &lines);
    let errors = failed_trial_errors(&manifest, &lines);
    if json {
        let arr: Vec<_> = board
            .iter()
            .map(|o| {
                let mut row = serde_json::json!({
                    "trial_id": o.trial_id,
                    "objective": o.objective,
                    "status": o.status,
                    "overlay": serde_json::Map::from_iter(
                        o.overlay.iter().map(|(k, v)| (k.clone(), v.clone())),
                    ),
                });
                if let Some(err) = errors.get(&o.trial_id) {
                    row["error"] = serde_json::Value::String(err.clone());
                }
                row
            })
            .collect();
        json_out::emit(
            "blut.hpo-study/v1",
            serde_json::json!({
                "job": id,
                "recipe": manifest.recipe,
                "algo": manifest.algo,
                "metric": manifest.metric,
                "mode": manifest.mode,
                "trials": arr,
            }),
        )?;
        return Ok(());
    }
    println!(
        "hpo {} (job {id}) — {} {} ({} trials)",
        manifest.recipe,
        manifest.metric,
        manifest.mode,
        board.len()
    );
    println!(
        "{:<6} {:<10} {:<10} overlay",
        "trial", manifest.metric, "status"
    );
    for o in &board {
        let obj = match o.objective {
            Some(x) => format!("{x:.4}"),
            None => "—".to_string(),
        };
        let overlay = o
            .overlay
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{:<6} {:<10} {:<10} {}", o.trial_id, obj, o.status, overlay);
    }
    for o in &board {
        if let Some(err) = errors.get(&o.trial_id) {
            println!("trial {} failed: {err}", o.trial_id);
        }
    }
    Ok(())
}

/// trial id → error, for every trial that genuinely failed.
fn failed_trial_errors(
    manifest: &crate::hpo::HpoManifest,
    lines: &[String],
) -> std::collections::BTreeMap<u32, String> {
    manifest
        .trials
        .iter()
        .zip(crate::hpo::results::trial_errors(manifest, lines))
        .filter_map(|(rec, err)| err.map(|e| (rec.trial_id, e)))
        .collect()
}

/// Decide whether a finished HPO execution produced a result. Trials run
/// with failure isolation, so the plan itself succeeds even when trials
/// crash; the job succeeds only when at least one trial COMPLETED and reported
/// the objective. `Err` carries the message to exit non-zero with.
fn hpo_outcome(
    manifest: &crate::hpo::HpoManifest,
    metric: &str,
    lines: &[String],
    job_id: &str,
) -> std::result::Result<HpoSummary, anyhow::Error> {
    let board = crate::hpo::leaderboard(manifest, lines);
    let errors = failed_trial_errors(manifest, lines);
    let total = board.len();
    let completed = board
        .iter()
        .filter(|o| o.status == "done" && o.objective.is_some())
        .count();
    let stopped = board.iter().filter(|o| o.status == "stopped").count();
    let summary = HpoSummary {
        total,
        completed,
        stopped,
        failed: errors.into_iter().collect(),
    };
    if completed > 0 {
        return Ok(summary);
    }
    if total > 0 && summary.failed.len() == total {
        let (first_id, first_err) = &summary.failed[0];
        return Err(anyhow!(
            "all {total} trials failed (job {job_id}); trial {first_id}: {first_err}"
        ));
    }
    if let Some(err) = unreported_metric_error(metric, lines, job_id) {
        return Err(if summary.failed.is_empty() {
            err
        } else {
            anyhow!("{err} ({} of {total} trials failed)", summary.failed.len())
        });
    }
    Err(anyhow!(
        "no trial completed with the objective '{metric}' (job {job_id}): {} of {total} \
         failed, {stopped} stopped early",
        summary.failed.len()
    ))
}

/// What an HPO execution produced, for the closing summary.
#[derive(Debug)]
struct HpoSummary {
    total: usize,
    completed: usize,
    stopped: usize,
    /// (trial id, error) of every trial that genuinely failed.
    failed: Vec<(u32, String)>,
}

/// `blut hpo best [job] [--json]` — the winning trial's overlay.
pub(super) fn run_hpo_best(job: Option<String>, json: bool) -> Result<()> {
    let (id, manifest) = resolve_hpo_job(job)?;
    let lines = crate::jobs::read_status_lines(&id).map_err(|e| anyhow!("read status: {e}"))?;
    let board = crate::hpo::leaderboard(&manifest, &lines);
    // A completed trial's objective is its result. A stopped, failed or
    // still-running trial's best is a partial reading at a smaller budget, so
    // it wins only when nothing has completed yet, and is labelled as such.
    let best = board
        .iter()
        .find(|o| o.objective.is_some() && o.status == "done")
        .or_else(|| board.iter().find(|o| o.objective.is_some()))
        .ok_or_else(|| anyhow!("no trial reported metric '{}' yet", manifest.metric))?;
    if best.status != "done" {
        eprintln!(
            "note: no trial has completed yet; trial {} is {} and its {} is a partial reading",
            best.trial_id, best.status, manifest.metric
        );
    }
    let overlay_obj =
        serde_json::Map::from_iter(best.overlay.iter().map(|(k, v)| (k.clone(), v.clone())));
    // The overlay alone is not the trial: it lands on the job's base args
    // (`args.json`, written by the executor). Printing only the overlay told
    // the user to re-run with the recipe defaults in place of their `--args`,
    // and a dotted dim (`optimizer.lr`) came out as a literal top-level key.
    let base = crate::jobs::job_dir_path(&id)
        .ok()
        .and_then(|dir| std::fs::read_to_string(dir.join("args.json")).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let full = reproduce_args(base, &best.overlay);
    if json {
        // `overlay` is what the trial changed; `args` is the trial's full
        // arguments, the overlay over the job's base args.
        return json_out::emit(
            "blut.hpo-best/v1",
            serde_json::json!({
                "job": id,
                "recipe": manifest.recipe,
                "metric": manifest.metric,
                "trial_id": best.trial_id,
                "status": best.status,
                "objective": best.objective,
                "overlay": overlay_obj,
                "args": full,
            }),
        );
    }
    let best_obj = best
        .objective
        .expect("find() above guarantees objective.is_some()");
    println!(
        "best trial {} — {}={best_obj:.4} (job {id})",
        best.trial_id, manifest.metric,
    );
    for (k, v) in &best.overlay {
        println!("  {k} = {v}");
    }
    println!(
        "\nreproduce: {} recipe run {} --args {}",
        invoked_binary_name(),
        manifest.recipe,
        super::update::shell_join(&[serde_json::to_string(&full).unwrap_or_else(|_| "{}".into())])
    );
    Ok(())
}

/// A trial's full recipe args: its overlay deep-merged over the job's base
/// args (an absent or unreadable base is the empty object).
fn reproduce_args(
    base: Option<serde_json::Value>,
    overlay: &[(String, serde_json::Value)],
) -> serde_json::Value {
    let mut full = base.unwrap_or_else(|| serde_json::json!({}));
    crate::hpo::apply_overlay(&mut full, &overlay.to_vec());
    full
}

/// The name this binary was invoked as (`blut`, or a cookbook binary such as
/// `blut-standard`), so a printed command can be pasted as-is.
fn invoked_binary_name() -> String {
    std::env::args_os()
        .next()
        .and_then(|arg0| {
            std::path::Path::new(&arg0)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "blut".to_string())
}

#[cfg(test)]
mod hpo_run_flag_tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use async_trait::async_trait;
    use clap::Parser;
    use schemars::JsonSchema;
    use serde::{Deserialize, Serialize};

    use super::{
        Cli, Command, HpoCommand, HpoTrialAdmission, constrain_dynamic_hpo_admission,
        hpo_node_admission_resolver, hpo_selected_footprint, hpo_trial_of_topo,
        hpo_trial_recipe_args,
    };
    use crate::broker::Footprint;
    use crate::framework::artifact::{Artifact, ContentHash};
    use crate::framework::async_io::{
        IoMode, TrainingIoCandidate, TrainingIoDowngradeReason, TrainingIoHints,
    };
    use crate::framework::error::StageError;
    use crate::framework::executor::{
        ExecCtx, TrainingIoNodeAdmission, prepare_plan_for_parallel_execution,
    };
    use crate::framework::plan::CompiledPlan;
    use crate::framework::resource::Resource;
    use crate::framework::stage::{Stage, StageContext, StageDyn};
    use crate::hpo::TrialPlan;

    const GIB: u64 = crate::broker::footprint::GIB;
    const MIB: u64 = 1024 * 1024;

    #[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
    struct AdmissionArgs {}

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct AdmissionValue;

    impl Artifact for AdmissionValue {
        const KIND: &'static str = "hpo-admission-value";
        const SCHEMA: u32 = 1;

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(Self::KIND.as_bytes())
        }

        fn primary_path(&self) -> &Path {
            Path::new("")
        }
    }

    struct AdmissionStage;

    #[async_trait]
    impl Stage for AdmissionStage {
        const NAME: &'static str = "hpo_admission_stage";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = AdmissionValue;
        type Args = AdmissionArgs;

        fn training_io_sync_base_bytes(&self, _args: &Self::Args, hints: TrainingIoHints) -> u64 {
            u64::from(hints.admitted_batch_size.unwrap_or(1)) * GIB
        }

        fn training_io_candidates(
            &self,
            _args: &Self::Args,
            hints: TrainingIoHints,
        ) -> Vec<TrainingIoCandidate> {
            let batch_bytes = match hints.admitted_batch_size {
                Some(2) => 512 * MIB,
                _ => 256 * MIB,
            };
            vec![
                TrainingIoCandidate {
                    data_replicas: 1,
                    decode_workers: 1,
                    prefetch_per_worker: 1,
                    cuda_staging_slots: 0,
                    pipeline: IoMode::Inline,
                    metrics: IoMode::Inline,
                    checkpoints: IoMode::Inline,
                    batch_bytes: Some(batch_bytes),
                    checkpoint_snapshot_bytes: Some(0),
                    fixed_overhead_bytes: Some(0),
                },
                TrainingIoCandidate {
                    data_replicas: 1,
                    decode_workers: 0,
                    prefetch_per_worker: 0,
                    cuda_staging_slots: 0,
                    pipeline: IoMode::Inline,
                    metrics: IoMode::Inline,
                    checkpoints: IoMode::Inline,
                    batch_bytes: Some(0),
                    checkpoint_snapshot_bytes: Some(0),
                    fixed_overhead_bytes: Some(0),
                },
            ]
        }

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &AdmissionArgs,
        ) -> Result<AdmissionValue, StageError> {
            Ok(AdmissionValue)
        }
    }

    fn component(recipe_args: serde_json::Value) -> CompiledPlan {
        let stage: Arc<dyn StageDyn> = Arc::new(AdmissionStage);
        CompiledPlan::from_erased_chain(
            "hpo-admission-component",
            recipe_args,
            vec![(stage, serde_json::json!({}))],
        )
        .expect("compile HPO admission component")
    }

    fn merged_plan(recipe_args: [serde_json::Value; 2]) -> (CompiledPlan, Vec<TrialPlan>) {
        let components = recipe_args.into_iter().map(component).collect();
        let (plan, offsets) = CompiledPlan::from_components(
            "hpo-admission".into(),
            serde_json::json!({}),
            components,
        );
        let trials = offsets
            .into_iter()
            .enumerate()
            .map(|(trial, node_offset)| TrialPlan {
                trial_id: trial as u32,
                overlay: Vec::new(),
                node_offset,
            })
            .collect();
        (plan, trials)
    }

    fn nested_component(recipe_args: serde_json::Value, leaf: u32) -> CompiledPlan {
        CompiledPlan::from_components(
            "nested-hpo-component".into(),
            recipe_args,
            vec![
                component(serde_json::json!({"leaf": leaf * 10})),
                component(serde_json::json!({"leaf": leaf * 10 + 1})),
            ],
        )
        .0
    }

    fn admission(batch: u32, vram_mib: u64) -> HpoTrialAdmission {
        let sync_ram = u64::from(batch) * GIB;
        HpoTrialAdmission {
            resolved_footprint: Footprint {
                ram_bytes: sync_ram,
                vram_mib,
            },
            sync_footprint: Footprint {
                ram_bytes: sync_ram,
                vram_mib,
            },
            node: TrainingIoNodeAdmission {
                admitted_decode_workers: Some(1),
                admitted_batch_size: Some(batch),
                cache_warm: false,
                calibrated_base_floor_bytes: Some(sync_ram),
                selection_budget_bytes: None,
            },
        }
    }

    fn sync_io_of(argv: &[&str]) -> bool {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Hpo {
                cmd: HpoCommand::Run { sync_io, .. },
            }) => sync_io,
            other => panic!("expected hpo run, got {other:?}"),
        }
    }

    #[test]
    fn sync_io_is_explicit_and_defaults_false() {
        assert!(!sync_io_of(&[
            "blut",
            "hpo",
            "run",
            "demo",
            "--param",
            "lr=choice(0.1,0.2)",
        ]));
        assert!(sync_io_of(&[
            "blut",
            "hpo",
            "run",
            "demo",
            "--param",
            "lr=choice(0.1,0.2)",
            "--sync-io",
        ]));
    }

    #[test]
    fn repeated_trial_args_keep_distinct_admission_provenance() {
        let repeated = serde_json::json!({"batch": 1});
        let (plan, trials) = merged_plan([repeated.clone(), repeated]);
        let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");

        assert_eq!(trial_args[0].as_ref(), trial_args[1].as_ref());
        assert!(
            !Arc::ptr_eq(&trial_args[0], &trial_args[1]),
            "identical sampled overlays still identify distinct trials"
        );
        assert_eq!(
            hpo_trial_of_topo(&plan, &trial_args).expect("trial topo"),
            vec![Some(0), Some(1)]
        );
    }

    #[test]
    fn nested_trial_components_keep_the_outer_hpo_attribution() {
        let outer_args = [
            serde_json::json!({"trial": 1}),
            serde_json::json!({"trial": 2}),
        ];
        let (plan, offsets) = CompiledPlan::from_components(
            "nested-hpo".into(),
            serde_json::json!({}),
            vec![
                nested_component(outer_args[0].clone(), 1),
                nested_component(outer_args[1].clone(), 2),
            ],
        );
        let trials: Vec<_> = offsets
            .into_iter()
            .enumerate()
            .map(|(trial, node_offset)| TrialPlan {
                trial_id: trial as u32,
                overlay: Vec::new(),
                node_offset,
            })
            .collect();
        let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("outer trial provenance");

        assert_eq!(trial_args[0].as_ref(), &outer_args[0]);
        assert_eq!(trial_args[1].as_ref(), &outer_args[1]);
        assert_eq!(
            hpo_trial_of_topo(&plan, &trial_args).expect("nested trial topo"),
            vec![Some(0), Some(0), Some(1), Some(1)]
        );
        assert_eq!(
            plan.exec_view().nodes[1]
                .admission_recipe_args
                .as_deref()
                .expect("specific leaf provenance remains available"),
            &serde_json::json!({"leaf": 11})
        );
    }

    #[test]
    fn hpo_profiles_bill_the_worst_exact_selected_trial() {
        let (plan, trials) = merged_plan([
            serde_json::json!({"batch": 1}),
            serde_json::json!({"batch": 2}),
        ]);
        let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");
        let admissions = [admission(1, 1024), admission(2, 2048)];
        let resolver = hpo_node_admission_resolver(
            "hpo-admission".into(),
            crate::broker::ResourceSnapshot::default(),
            trial_args.iter().cloned().zip(admissions),
            Arc::new(std::sync::OnceLock::new()),
            None,
        )
        .expect("node resolver");
        let temp = tempfile::tempdir().expect("tempdir");
        let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
            .with_memory_budget(4)
            .with_training_io_selection_budget_bytes(4 * GIB)
            .with_training_io_node_admission_resolver(resolver);

        let plan = prepare_plan_for_parallel_execution(plan, &mut ctx).expect("prepare HPO plan");
        assert_eq!(ctx.training_io_profiles.len(), 2);
        assert_eq!(
            hpo_trial_of_topo(&plan, &trial_args).expect("optimized trial topo"),
            vec![Some(0), Some(1)]
        );
        let footprint =
            hpo_selected_footprint(&plan, &trial_args, &admissions, &ctx.training_io_profiles)
                .expect("exact selected footprint");
        assert_eq!(footprint.ram_bytes, 2 * GIB + 512 * MIB);
        assert_eq!(footprint.vram_mib, 2048);
    }

    #[test]
    fn hpo_sync_io_selects_inline_and_bills_only_the_exact_base() {
        let (plan, trials) = merged_plan([
            serde_json::json!({"batch": 1}),
            serde_json::json!({"batch": 2}),
        ]);
        let trial_args = hpo_trial_recipe_args(&plan, &trials).expect("trial provenance");
        let admissions = [admission(1, 1024), admission(2, 2048)];
        let resolver = hpo_node_admission_resolver(
            "hpo-admission".into(),
            crate::broker::ResourceSnapshot::default(),
            trial_args.iter().cloned().zip(admissions),
            Arc::new(std::sync::OnceLock::new()),
            None,
        )
        .expect("node resolver");
        let temp = tempfile::tempdir().expect("tempdir");
        let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
            .with_memory_budget(4)
            .with_training_io_selection_budget_bytes(4 * GIB)
            .with_sync_io(true)
            .with_training_io_node_admission_resolver(resolver);

        let plan = prepare_plan_for_parallel_execution(plan, &mut ctx).expect("prepare HPO plan");
        assert_eq!(ctx.training_io_profiles.len(), 2);
        assert!(ctx.training_io_profiles.values().all(|profile| {
            profile.is_inline()
                && profile.downgrade_reason == Some(TrainingIoDowngradeReason::UserForced)
        }));
        let footprint =
            hpo_selected_footprint(&plan, &trial_args, &admissions, &ctx.training_io_profiles)
                .expect("inline selected footprint");
        assert_eq!(footprint.ram_bytes, 2 * GIB);
        assert_eq!(footprint.vram_mib, 2048);
    }

    #[test]
    fn dynamic_hpo_child_cannot_outgrow_the_held_reservation() {
        let limit = Footprint {
            ram_bytes: GIB + 128 * MIB,
            vram_mib: 2048,
        };
        let constrained = constrain_dynamic_hpo_admission(admission(1, 1024), Some(&limit))
            .expect("base fits held reservation");
        assert_eq!(constrained.selection_budget_bytes, Some(limit.ram_bytes));
        assert!(
            constrain_dynamic_hpo_admission(admission(2, 1024), Some(&limit))
                .expect_err("larger RAM child must fail closed")
                .contains("above the held")
        );
        assert!(
            constrain_dynamic_hpo_admission(admission(1, 4096), Some(&limit))
                .expect_err("larger VRAM child must fail closed")
                .contains("VRAM")
        );

        let resolver: crate::framework::executor::TrainingIoNodeAdmissionResolver =
            Arc::new(move |_stage, _node_args, _recipe_args| {
                constrain_dynamic_hpo_admission(admission(1, 1024), Some(&limit)).map(Some)
            });
        let temp = tempfile::tempdir().expect("tempdir");
        let mut ctx = ExecCtx::new(PathBuf::from(temp.path()))
            .with_memory_budget(4)
            .with_training_io_selection_budget_bytes(4 * GIB)
            .with_training_io_node_admission_resolver(resolver);
        let _plan = prepare_plan_for_parallel_execution(
            component(serde_json::json!({"batch": 1})),
            &mut ctx,
        )
        .expect("bounded child downgrades inside held reservation");
        let profile = ctx
            .training_io_profiles
            .values()
            .next()
            .expect("declaring child profile");
        assert!(profile.is_inline());
        assert_eq!(profile.sync_base_bytes, GIB);
        assert_eq!(
            profile.downgrade_reason,
            Some(TrainingIoDowngradeReason::BudgetPressure)
        );
    }

    /// A stage declaring a small envelope, standing in for a runtime TPE /
    /// surrogate / PBT child.
    struct SmallEnvelopeStage;

    #[async_trait]
    impl Stage for SmallEnvelopeStage {
        const NAME: &'static str = "hpo_small_envelope_stage";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = AdmissionValue;
        type Args = AdmissionArgs;

        fn resource_envelope(
            &self,
            _args: &AdmissionArgs,
        ) -> blut_types::envelope::ResourceEnvelope {
            blut_types::envelope::ResourceEnvelope {
                ram_bytes: 64 * MIB,
                ..Default::default()
            }
        }

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &AdmissionArgs,
        ) -> Result<AdmissionValue, StageError> {
            Ok(AdmissionValue)
        }
    }

    fn small_child_compile(
        recipe_args: serde_json::Value,
    ) -> Result<CompiledPlan, crate::framework::error::RecipeError> {
        let stage: Arc<dyn StageDyn> = Arc::new(SmallEnvelopeStage);
        Ok(CompiledPlan::from_erased_chain(
            "hpo-small-child",
            recipe_args,
            vec![(stage, serde_json::json!({}))],
        )
        .expect("compile small child"))
    }

    #[test]
    fn runtime_child_is_billed_its_own_declared_envelope() {
        // E2E regression: `blut hpo run --algo tpe` on a recipe declaring
        // 64 MiB failed on its first suggestion — the child was billed the
        // 2 GiB compatibility floor and refused against the 64 MiB held
        // reservation. With the recipe's compile fn the child is billed what
        // it declares and fits.
        let limit = Footprint {
            ram_bytes: 64 * MIB,
            vram_mib: 0,
        };
        let child_args = serde_json::json!({"suggested": 1});
        let with_envelope = hpo_node_admission_resolver(
            "hpo-small-child".into(),
            crate::broker::ResourceSnapshot::default(),
            std::iter::empty(),
            Arc::new(std::sync::OnceLock::from(limit)),
            Some(small_child_compile),
        )
        .expect("node resolver");
        assert!(
            with_envelope(
                SmallEnvelopeStage::NAME,
                &serde_json::json!({}),
                &child_args
            )
            .is_ok(),
            "a child that declares 64 MiB fits a 64 MiB reservation"
        );

        let without = hpo_node_admission_resolver(
            "hpo-small-child".into(),
            crate::broker::ResourceSnapshot::default(),
            std::iter::empty(),
            Arc::new(std::sync::OnceLock::from(limit)),
            None,
        )
        .expect("node resolver");
        assert!(
            without(
                SmallEnvelopeStage::NAME,
                &serde_json::json!({}),
                &child_args
            )
            .is_err(),
            "with no envelope the child bills the 2 GiB floor and is refused"
        );
    }

    #[test]
    fn follow_up_sampler_does_not_replay_the_initial_population() {
        // E2E regression: `blut hpo run --algo tpe --seed 5` re-ran four of its
        // six initial trials verbatim, because the TPE cold-start draws used
        // the same seeded RNG stream as the random initial population.
        use crate::hpo::{RandomSampler, Sampler, SearchSpace};
        let space = SearchSpace::from_yaml(
            "dims:\n  lr: { dist: log_uniform, low: 1.0e-5, high: 1.0e-1 }\n",
        )
        .expect("space");
        let seed = 5;
        let mut initial = RandomSampler::new(seed);
        let population: Vec<_> = (0..4).map(|_| initial.ask(&space, &[])).collect();
        let mut follow_up = crate::hpo::TpeSampler::new(
            crate::hpo::TpeConfig::default(),
            super::follow_up_seed(seed),
        );
        for _ in 0..4 {
            let proposed = follow_up.ask(&space, &[]);
            assert!(
                !population.contains(&proposed),
                "a cold-start suggestion replayed an initial trial: {proposed:?}"
            );
        }
    }

    #[test]
    fn reproduce_args_keep_the_base_args_and_nest_dotted_dims() {
        // E2E regression: `blut hpo best` printed only the overlay, dropping
        // the job's `--args '{"epochs":1}'`, so the "reproduce" command ran a
        // different configuration than the winning trial.
        let base = serde_json::json!({"epochs": 1, "optimizer": {"name": "adamw"}});
        let overlay = vec![
            ("lr".to_string(), serde_json::json!(0.001)),
            ("optimizer.wd".to_string(), serde_json::json!(0.5)),
        ];
        assert_eq!(
            super::reproduce_args(Some(base), &overlay),
            serde_json::json!({
                "epochs": 1,
                "lr": 0.001,
                "optimizer": {"name": "adamw", "wd": 0.5}
            })
        );
        assert_eq!(
            super::reproduce_args(None, &overlay[..1]),
            serde_json::json!({"lr": 0.001})
        );
    }

    #[test]
    fn a_metric_no_trial_reported_is_an_error_naming_the_keys_seen() {
        // E2E regression: `blut hpo run --metric nosuch` ran every trial,
        // ranked nothing, and exited 0.
        let step = |update: serde_json::Value| {
            serde_json::to_string(&crate::framework::status::StageEvent::StageStep {
                node_idx: 0,
                stage_name: "toy".into(),
                update,
            })
            .expect("serialize step")
        };
        let lines = vec![step(
            serde_json::json!({"epoch": 1, "val_r": 0.5, "eval": {"prd": 3.0}}),
        )];
        let err = super::unreported_metric_error("nosuch", &lines, "job-1")
            .expect("an unreported metric is an error");
        let text = err.to_string();
        assert!(
            text.contains("'nosuch'") && text.contains("epoch, eval, val_r"),
            "{text}"
        );
        assert!(super::unreported_metric_error("val_r", &lines, "job-1").is_none());
        assert!(super::unreported_metric_error("eval.prd", &lines, "job-1").is_none());
        assert!(
            super::unreported_metric_error("val_r", &[], "job-1")
                .expect("no steps at all")
                .to_string()
                .contains("no trial emitted a step")
        );
    }

    fn strict_compile(
        recipe_args: serde_json::Value,
    ) -> Result<CompiledPlan, crate::framework::error::RecipeError> {
        if recipe_args.get("resume_from").is_some() {
            return Err(crate::framework::error::RecipeError::InvalidArgs {
                field: Some("resume_from"),
                message: "unknown arg(s) 'resume_from'".into(),
            });
        }
        small_child_compile(recipe_args)
    }

    #[test]
    fn pbt_refuses_a_recipe_that_cannot_take_resume_from() {
        // E2E regression: `blut hpo run --algo pbt` on such a recipe exited 0
        // after logging "pbt clone factory failed" for every clone.
        let base = serde_json::json!({});
        let err = super::pbt_preflight("strict", strict_compile, &base, None)
            .expect_err("a recipe rejecting resume_from is refused for pbt");
        assert!(err.to_string().contains("resume_from"), "{err}");
        super::pbt_preflight("small", small_child_compile, &base, None)
            .expect("a recipe that accepts resume_from passes");
    }
}
