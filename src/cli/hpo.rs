// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut hpo` — run/show/best over the HPO manifest.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

mod admission;
mod report;

use admission::*;

/// What an hpo study gives its stages (docs/EXPORT_BOUNDARY.md §3.1), as
/// a recipe launch's inputs ([`super::recipe::plan_launch_inputs`]) over the
/// merged plan of its initial trials (every node's and map template's
/// arguments, each initial trial's recipe arguments among them) and what
/// its `marker` records, plus its `trials` and search `space`: each initial
/// trial's args, and each choice applied singly to `base` in the shape a
/// trial that draws it runs with (a path, a hash, a marker a trial added
/// at run time may still take), and the raw space.
fn hpo_inputs(
    plan: &crate::framework::plan::CompiledPlan,
    marker: &RecipeMarker,
    base: &serde_json::Value,
    space: &crate::hpo::SearchSpace,
    trials: &[crate::hpo::TrialPlan],
) -> Result<crate::custody::LaunchInputs> {
    let mut inputs = super::recipe::plan_launch_inputs(
        plan,
        Some(marker),
        &super::launch_options::LaunchOptions::default(),
        None,
    )?;
    let overlays: Vec<_> = trials.iter().map(|trial| trial.overlay.clone()).collect();
    inputs.add_hpo(base, space, &overlays)?;
    Ok(inputs)
}

#[cfg(test)]
use report::reproduce_args;
pub(super) use report::{resolve_hpo_job, run_hpo_best, run_hpo_show};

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

/// The seed for a model-based sampler (TPE, surrogate) that runs AFTER the
/// random initial population. Both samplers fall back to random draws until
/// they have enough observations; seeded with the population's own seed, those
/// draws replayed the population exactly and re-ran trials already evaluated.
fn follow_up_seed(seed: u64) -> u64 {
    seed ^ 0x9E37_79B9_7F4A_7C15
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
    // Resolved before admission: on the host queue, whether the box's free
    // RAM gates the study follows its class (LaunchOptions::live_ram).
    let launch = super::launch_options::LaunchOptions::default().resolve()?;
    let tenant_admission = crate::broker::tenant_quota::TenantAdmission::prepare_from(
        tenant.clone(),
        launch.live_ram(),
        crate::broker::tenant_quota::launch_snapshot(),
    )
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
    let marker = RecipeMarker {
        name: name.to_string(),
        args: base_args.clone(),
        source_args: Some(source_args),
        resolved_handles,
        launcher: Some(launch_target.as_str().to_string()),
    };
    let job_id = crate::jobs::new_job_id();
    let job_dir = crate::paths::jobs_dir()?.join(&job_id);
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
    // The study, judged after its plan's last launch-time change and before
    // anything of it is written (docs/EXPORT_BOUNDARY.md §4.1): the job
    // directory records it first, every dispatch off the box and the shared
    // cache tiers obey it, and a cluster launcher refuses a study that is
    // not Open.
    let custody = super::recipe::judge_launch(
        &job_id,
        &tenant,
        hpo_inputs(&plan, &marker, &base_args, &sp, &trials)?,
        Some(&plan),
        ctx.run_env(),
        false,
        launch_target,
        &format!("study '{name}'"),
    )?;
    let run = custody.run_custody();
    ctx = ctx.with_run_custody(run.clone());
    ctx.cache = std::sync::Arc::new((*ctx.cache).clone().with_custody(run));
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
    let receipt = super::recipe::record_custody(&custody, &job_id)?;
    crate::jobs::write_experiment(&job_id, experiment.as_deref().unwrap_or(&name))
        .with_context(|| format!("persist experiment for {job_id}"))?;
    // What a relative path in the args names (the launch folder): the
    // export boundary resolves them against it.
    crate::jobs::write_provenance(&job_id, crate::lineage_db::git_head_sha())
        .with_context(|| format!("persist provenance for {job_id}"))?;
    hpo_manifest
        .write_to(&job_dir)
        .with_context(|| format!("write hpo manifest for {job_id}"))?;

    // A block, so nothing here is held across the awaits below.
    {
        marker.write_to(&job_dir)?;
        crate::jobs::write_state(&job_id, JobState::Running)
            .with_context(|| format!("write Running state for {job_id}"))?;
        // A search is a run of the recipe (D10): one RunStarted, one RunEnded.
        let run_facts =
            crate::run_record::surface_facts(reg, &name, crate::run_ledger::Intent::Probe);
        crate::run_record::start_run(
            &receipt,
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

#[cfg(test)]
mod hpo_run_flag_tests;
