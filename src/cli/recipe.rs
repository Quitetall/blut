// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut recipe` — catalog list/show, declare, run, sweep + plan launch.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

#[derive(Subcommand, Debug)]
pub(super) enum RecipeCommand {
    /// List the recipes the loaded cookbooks offer.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show one recipe and the JSON schema of its arguments.
    Show {
        /// Recipe name (as listed by `recipe list`).
        name: String,
        /// Print the recipe as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Compile a recipe file into a checked plan and draw it; `--run` runs it.
    ///
    /// A recipe file is a `.toml` chain of stages by name, a `.star` script,
    /// or a `.json` plan spec. With no file, lists the recipe files under
    /// `~/.config/blut/recipes/` (`$BLUT_USER_RECIPES_DIR`).
    Declare {
        /// Path to a recipe file — `.toml` (linear chain), `.star` (Starlark
        /// script, evaluated by the `blut-dsl` helper binary), or `.json` (a
        /// PlanSpec). Omit to list discovered recipes.
        file: Option<std::path::PathBuf>,
        /// Args JSON passed to a `.star` script's `build(args)` (`.json`/`.toml`
        /// recipes carry their own args; `--args` is rejected for those).
        #[arg(long, default_value = "{}")]
        args: String,
        /// Run the recipe after it compiles, through the same admission,
        /// containment and cache as `recipe run`. Without it, the graph is only
        /// drawn. Requires a file.
        #[arg(long, default_value_t = false)]
        run: bool,
        /// Store this run's outputs in the shared cache (only with `--run`).
        #[arg(long, default_value_t = false, requires = "run")]
        shared_cache: bool,
        /// Ignore cached outputs, so every stage runs (only with `--run`).
        /// Alias: `--force`.
        #[arg(
            long = "no-cache",
            alias = "force",
            default_value_t = false,
            requires = "run"
        )]
        no_cache: bool,
        /// Run every asynchronous input/output lane synchronously (only with
        /// `--run`; cache keys do not change).
        #[arg(long, default_value_t = false, requires = "run")]
        sync_io: bool,
        /// Tenant to resolve a `registry://plan@NAME` alias against and, with
        /// `--run`, to own the job.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Experiment name the run is grouped under. Defaults to the recipe
        /// (only with `--run`).
        #[arg(long, requires = "run")]
        experiment: Option<String>,
        /// Where `--run` executes: `local` (default); `k8s`, which ships the
        /// file to a Kubernetes cluster as a BlutPlan for blut-operator and
        /// follows it (settings: `BLUT_K8S_*`, docs/OPERATOR.md); `cloud`, which
        /// submits every stage to the queue in `BLUT_CLOUD_QUEUE` for `blut cloud
        /// worker` processes (see `recipe run --help`); or `p2p`, which joins the
        /// `p2p node` mesh (`--p2p-seed`) and runs each stage that declares it may
        /// leave this machine on a peer with the same code identity (a build with
        /// the `p2p` feature).
        #[arg(long, default_value = "local")]
        launcher: String,
        #[command(flatten)]
        mesh: super::mesh_launch::MeshArgs,
        /// With `--run`, print the job id and its final state as JSON, on the
        /// last line of stdout.
        #[arg(long, requires = "run")]
        json: bool,
    },
    /// Run a recipe, or a sweep over its config.
    Run {
        /// Recipe name.
        name: String,
        /// Args as inline JSON. Ignored in config mode (--config-dir).
        #[arg(long, default_value = "{}")]
        args: String,
        /// Store this run's outputs in the shared cache for later runs.
        /// Default: the job's own cache only.
        #[arg(long, default_value_t = false)]
        shared_cache: bool,
        /// Ignore cached outputs, so every stage runs. The fresh results are
        /// still cached, so later runs hit again: this recomputes, it does not
        /// wipe the cache. Alias: `--force`.
        #[arg(long = "no-cache", alias = "force", default_value_t = false)]
        no_cache: bool,
        /// Run every asynchronous input/output lane synchronously (cache keys
        /// do not change).
        #[arg(long, default_value_t = false)]
        sync_io: bool,
        /// Hydra-style config dir (enables config mode). The composed config's
        /// top-level keys must match the recipe's flat Args fields.
        #[arg(long)]
        config_dir: Option<String>,
        /// Config name within --config-dir (required in config mode).
        #[arg(long)]
        config_name: Option<String>,
        /// Top-level config key whose subtree is the recipe's Args (default:
        /// the recipe name). Nest Args under this key so `--set`/`--sweep` can
        /// target them with dotted paths, e.g. `<key>.epochs=2`.
        #[arg(long)]
        config_key: Option<String>,
        /// Base override(s) applied to the composed config, e.g.
        /// `--set lr=1e-3 --set epochs=5` (repeatable).
        #[arg(long = "set", value_name = "KEY=VAL")]
        set: Vec<String>,
        /// Sweep axis/axes, e.g. `--sweep "lr=1e-3,1e-4" --sweep "bs=8,16"`
        /// → cartesian product (repeatable). Requires --config-dir/--config-name.
        #[arg(long, value_name = "KEY=V1,V2")]
        sweep: Vec<String>,
        /// Print the expanded combos (fingerprint + skip status) without
        /// running anything.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Where the stages run: `local` (default) runs broker-gated +
        /// cgroup-contained on THIS box (the memory-admission path); `slurm`/`ray`
        /// submit each train stage to a cluster via the configured launcher
        /// (`BLUT_SLURM_*` / `RAY_ADDRESS` env). SHARED-FS CONTRACT: the
        /// content-addressed cache + job dirs must be reachable from the
        /// compute node (NFS/Lustre); local admission still gates (conservative).
        /// `k8s` submits the whole recipe to blut-operator (docs/OPERATOR.md).
        /// `p2p` joins the `p2p node` mesh (`--p2p-seed`, a build with the `p2p`
        /// feature): each stage that declares it may leave this machine runs on
        /// a peer with the same code identity, the others run here, and the run
        /// fails if no peer can take an eligible stage.
        /// `cloud` submits every stage to the durable queue in `BLUT_CLOUD_QUEUE`
        /// (`s3://bucket[/prefix]`, credentials from `AWS_*` only, or a
        /// directory; a build with the `cloud` feature, `s3` for a bucket) for
        /// `blut cloud worker` processes, which need the same code; nothing
        /// runs on this machine, and a stage nobody claims within
        /// `BLUT_CLOUD_PICKUP_SECS` (default 300) fails the run.
        #[arg(long, default_value = "local")]
        launcher: String,
        /// Tenant (`project[/domain]`) whose namespace the run's shared cache
        /// lives under (default `default`, the flat store). A restricted
        /// tenant's namespace is sealed: its data never leaves this machine.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Experiment name the run is grouped under. Defaults to the recipe.
        #[arg(long)]
        experiment: Option<String>,
        /// Why the run is launched, as the run ledger records it: `smoke`,
        /// `probe` or `campaign`. `exp ledger gc` keeps a campaign.
        #[arg(
            long,
            default_value = "probe",
            value_parser = crate::run_record::parse_intent
        )]
        intent: crate::run_ledger::Intent,
        #[command(flatten)]
        mesh: super::mesh_launch::MeshArgs,
        /// Print the job id and its final state as JSON, on the last line of
        /// stdout. Not with `--dry-run`, a sweep or `--launcher k8s`.
        #[arg(long)]
        json: bool,
    },
    /// Declare a recipe's partitions and backfill them cell by cell.
    Partition {
        #[command(subcommand)]
        cmd: super::PartitionCommand,
    },
}

/// The recipe `name` names, a short name or `<cookbook>.<recipe>`. An unknown
/// name points at `blut recipe list`; an ambiguous one names its candidates
/// (#174).
pub(super) fn lookup_recipe(
    reg: &crate::framework::Catalog,
    name: &str,
) -> Result<&'static crate::recipes::recipe::RecipeDef> {
    reg.resolve_recipe(name).map(|r| r.def).map_err(|e| {
        anyhow!(
            "{}",
            e.describe("recipe", || format!(
                "recipe '{name}' not in catalog (see `blut recipe list`)"
            ))
        )
    })
}

pub(super) async fn run_recipe(reg: &crate::framework::Catalog, cmd: RecipeCommand) -> Result<()> {
    let json = matches!(
        cmd,
        RecipeCommand::Run { json: true, .. } | RecipeCommand::Declare { json: true, .. }
    );
    super::json_out::finish(json, run_recipe_cmd(reg, cmd).await)
}

/// [`run_recipe`]: `Some(job)` when it ran a job to its end.
async fn run_recipe_cmd(
    reg: &crate::framework::Catalog,
    cmd: RecipeCommand,
) -> Result<Option<String>> {
    match cmd {
        RecipeCommand::Partition { cmd } => super::run_partition(reg, cmd).await?,
        RecipeCommand::List { json } => {
            // Sort by (category label, name) so the catalog reads
            // top-down like the BLUT Training Cockpit menu (DATA →
            // TRAINING → EVAL → EXPORT → PIPELINE → USER).
            // A name two cookbooks register prints as `<cookbook>.<recipe>`
            // (#174); every other name prints as it always did.
            let mut sorted: Vec<(String, &'static crate::recipes::recipe::RecipeDef)> = reg
                .recipes_by_cookbook()
                .map(|(cookbook, r)| (reg.recipe_id(cookbook, r.name), r))
                .collect();
            sorted.sort_by(|(a_id, a), (b_id, b)| {
                a.category
                    .label()
                    .cmp(b.category.label())
                    .then_with(|| a_id.cmp(b_id))
            });
            // Recipes of installed cookbooks, `<cookbook>.<recipe>`, after
            // the compiled ones.
            let installed = super::cookbook::manifest_recipes(reg);
            let installed_about = |cookbook: &str, id: &str| {
                format!(
                    "recipes/{}.json of installed cookbook {cookbook}",
                    id.rsplit_once('.').map(|(_, r)| r).unwrap_or(id)
                )
            };
            if json {
                let mut arr: Vec<_> = sorted
                    .iter()
                    .map(|(id, r)| {
                        serde_json::json!({
                            "name": id,
                            "category": r.category.label(),
                            "backend": r.backend_id,
                            "input_kinds": r.input_kinds,
                            "output_kind": r.output_kind,
                            "description": r.description,
                        })
                    })
                    .collect();
                arr.extend(installed.iter().map(|(id, m)| {
                    serde_json::json!({
                        "name": id,
                        "category": "cookbook",
                        "backend": blut_types::cookbook::NODE_STAGE,
                        "input_kinds": [],
                        "output_kind": crate::commands::node::output::NODE_OUTPUT_KIND,
                        "description": installed_about(m.name(), id),
                    })
                }));
                json_out::emit_list("blut.recipes/v1", "recipes", &arr)?;
                return Ok(None);
            }
            if sorted.is_empty() && installed.is_empty() {
                println!("(no recipes registered in this binary)");
                return Ok(None);
            }
            println!(
                "{:<32} {:<16} {:<12} {:<24} → output",
                "name", "category", "backend", "inputs"
            );
            for (id, r) in sorted {
                let inputs = if r.input_kinds.is_empty() {
                    "(graph-input)".to_string()
                } else {
                    r.input_kinds.join(",")
                };
                println!(
                    "{:<32} {:<16} {:<12} {:<24} → {}",
                    id,
                    r.category.label(),
                    r.backend_id,
                    inputs,
                    r.output_kind,
                );
            }
            for (id, _) in &installed {
                println!(
                    "{:<32} {:<16} {:<12} {:<24} → {}",
                    id,
                    "cookbook",
                    blut_types::cookbook::NODE_STAGE,
                    "(graph-input)",
                    crate::commands::node::output::NODE_OUTPUT_KIND,
                );
            }
        }
        RecipeCommand::Show { name, json } => {
            if json {
                show_json(reg, &name)?;
                return Ok(None);
            }
            if let Some(spec) = super::cookbook::manifest_recipe(reg, &name)? {
                let (cookbook, _) = name.rsplit_once('.').unwrap_or((&name, ""));
                println!("name        : {name}");
                println!("category    : cookbook");
                println!("cookbook    : {cookbook} (installed)");
                println!("args        : none; recipes of installed cookbooks take no arguments");
                println!(
                    "plan spec   :\n{}",
                    serde_json::to_string_pretty(&spec)
                        .unwrap_or_else(|e| format!("(serialize error: {e})"))
                );
                return Ok(None);
            }
            let r = lookup_recipe(reg, &name)?;
            println!("name        : {}", r.name);
            println!("category    : {}", r.category.label());
            println!("backend     : {}", r.backend_id);
            println!(
                "input kinds : {}",
                if r.input_kinds.is_empty() {
                    "(graph-input)".into()
                } else {
                    r.input_kinds.join(", ")
                }
            );
            println!("output kind : {}", r.output_kind);
            println!("description : {}", r.description);
            let schema = (r.args_schema_fn)();
            println!(
                "args schema :\n{}",
                serde_json::to_string_pretty(&schema)
                    .unwrap_or_else(|e| format!("(serialize error: {e})"))
            );
        }
        RecipeCommand::Declare {
            file,
            args,
            run,
            shared_cache,
            no_cache,
            sync_io,
            tenant,
            experiment,
            launcher,
            mesh: mesh_args,
            json,
        } => {
            let declare_target: crate::config::launcher::LaunchTarget = launcher
                .parse()
                .map_err(|e| anyhow!("invalid --launcher {launcher:?}: {e}"))?;
            if json && declare_target == crate::config::launcher::LaunchTarget::K8s {
                return Err(super::json_out::refuse("`--launcher k8s`"));
            }
            // Before the arm below, which sends other launchers to `recipe
            // run`. p2p and cloud are placed here.
            super::mesh_launch::refuse_stray(&mesh_args, declare_target)?;
            if declare_target == crate::config::launcher::LaunchTarget::P2P {
                super::mesh_launch::check(&mesh_args, "`recipe declare --run`")?;
            } else if declare_target == crate::config::launcher::LaunchTarget::Cloud {
                if !run {
                    return Err(anyhow!(
                        "--launcher cloud submits the recipe's stages, so it needs --run; \
                         without --run, `recipe declare` only renders the plan"
                    ));
                }
                crate::config::launcher::check_cloud_launch("`recipe declare --run`")
                    .map_err(|e| anyhow!("{e}"))?;
            } else {
                crate::config::launcher::check_launcher_placeable(
                    declare_target,
                    "`recipe declare --run`",
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
            match declare_target {
                crate::config::launcher::LaunchTarget::Local
                | crate::config::launcher::LaunchTarget::Cloud => {}
                crate::config::launcher::LaunchTarget::P2P => {
                    if file.is_none() || !run {
                        return Err(anyhow!(
                            "--launcher p2p runs the recipe on the mesh, so it needs a <file> \
                             and --run; without --run, `recipe declare` only renders the plan"
                        ));
                    }
                }
                crate::config::launcher::LaunchTarget::K8s => {
                    let Some(path) = file.as_ref() else {
                        return Err(anyhow!("--launcher k8s needs a <file> and --run"));
                    };
                    if !run {
                        return Err(anyhow!(
                            "--launcher k8s submits the recipe, so it needs --run; without \
                             --run, `recipe declare` only renders the plan, locally"
                        ));
                    }
                    let tenant_is_default = crate::tenant::Tenant::parse(&tenant)
                        .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?
                        .is_default();
                    return run_file_on_k8s(
                        reg,
                        path,
                        &args,
                        K8sUnsupported {
                            config_mode: false,
                            shared_cache,
                            no_cache,
                            sync_io,
                            tenant_is_default,
                            experiment: experiment.is_some(),
                        },
                    )
                    .await
                    .map(|()| None);
                }
                other => {
                    return Err(anyhow!(
                        "recipe declare --run takes --launcher local, p2p, cloud or k8s, not {}; \
                         use `recipe run` for the other launchers",
                        other.as_str()
                    ));
                }
            }
            use crate::recipes::declarative::{scan_user_recipes, user_recipes_dir};
            match file {
                None => {
                    if run {
                        return Err(anyhow!("--run requires a <file> (a recipe to launch)"));
                    }
                    // F4 discovery: list ~/.config/blut/recipes/{*.toml,*.star,*.json}.
                    let found = scan_user_recipes();
                    let dir = user_recipes_dir()
                        .map(|d| d.display().to_string())
                        .unwrap_or_else(|| "(no config dir)".into());
                    if found.is_empty() {
                        println!("no declarative recipes under {dir}");
                    } else {
                        println!("declarative recipes under {dir} ({}):", found.len());
                        for (rname, path) in found {
                            println!("  {rname:<24} {}", path.display());
                        }
                    }
                }
                Some(path) => {
                    let tenant = crate::tenant::Tenant::parse(&tenant)
                        .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
                    // Local, p2p or cloud: the arms above sent every other
                    // launcher elsewhere.
                    let launch_target = if run {
                        declare_target
                    } else {
                        crate::config::launcher::LaunchTarget::Local
                    };
                    // A `registry://plan@<name>` deploy URI (ADR 0085) resolves
                    // to a FROZEN PlanSpec from the local registry and dispatches
                    // that exact graph; otherwise `path` is a recipe file
                    // (dispatch by extension: .toml chain / .star script / .json
                    // PlanSpec) into a runnable plan, then render or launch it.
                    let (name, plan, n) = if let Some(ptr) =
                        crate::registry_db::parse_pointer_uri(&path.to_string_lossy())
                    {
                        let conn = crate::registry_db::open().map_err(|e| anyhow!("{e}"))?;
                        let mut spec =
                            crate::registry_db::resolve_spec(&conn, &tenant.to_string(), ptr)
                                .map_err(|e| anyhow!("{e}"))?;
                        resolve_plan_spec_registry_args(&mut spec, &tenant, launch_target)?;
                        let plan = spec.compile(reg).map_err(|e| anyhow!("{e}"))?;
                        let n = plan.n_nodes();
                        (format!("registry://plan@{ptr}"), plan, n)
                    } else {
                        compile_declared_recipe(reg, &path, &args, &tenant, launch_target)?
                    };
                    if run {
                        // LAUNCH: execute through the same admission-gated /
                        // cgroup-contained / cache-honouring core as `recipe
                        // run`. No RecipeMarker (declared recipes don't resume
                        // by registry name); `Local` placement (clusters target
                        // registry recipes only).
                        let compiled = format!(
                            "✓ '{name}' compiles + kind-checks ({n} ingredient(s)); launching…"
                        );
                        if json {
                            eprintln!("{compiled}");
                        } else {
                            println!("{compiled}");
                        }
                        let mesh = if launch_target == crate::config::launcher::LaunchTarget::P2P {
                            Some(
                                super::mesh_launch::join(&mesh_args, "`recipe declare --run`")
                                    .await?,
                            )
                        } else {
                            None
                        };
                        let launched = launch_compiled_plan(
                            reg,
                            &name,
                            plan,
                            None,
                            None,
                            shared_cache,
                            launch_target,
                            None,
                            no_cache,
                            sync_io,
                            tenant,
                            // Runs of one deploy pointer group as one
                            // experiment, `plan.<pointer>`, unless named.
                            experiment.or_else(|| {
                                crate::registry_db::parse_pointer_uri(&name)
                                    .map(|ptr| format!("plan.{ptr}"))
                            }),
                            super::launch_options::LaunchOptions::default().resolve()?,
                        )
                        .await;
                        if let Some(mesh) = mesh {
                            mesh.close().await;
                        }
                        return launched.map(Some);
                    } else {
                        // Render-only (default): print the runnable DAG, no exec.
                        print!("{}", plan.render_ascii().map_err(|e| anyhow!("{e}"))?);
                        println!("✓ '{name}' compiles + kind-checks ({n} ingredient(s)).");
                    }
                }
            }
        }
        RecipeCommand::Run {
            name,
            args,
            shared_cache,
            no_cache,
            sync_io,
            config_dir,
            config_name,
            config_key,
            set,
            sweep,
            dry_run,
            launcher,
            tenant,
            experiment,
            intent,
            mesh: mesh_args,
            json,
        } => {
            if json {
                let config_mode = config_dir.is_some()
                    || config_name.is_some()
                    || config_key.is_some()
                    || !set.is_empty()
                    || !sweep.is_empty();
                if dry_run {
                    return Err(super::json_out::refuse("`--dry-run`"));
                }
                if config_mode {
                    return Err(super::json_out::refuse("config mode (a sweep)"));
                }
                if launcher == "k8s" {
                    return Err(super::json_out::refuse("`--launcher k8s`"));
                }
            }
            // A recipe of an installed cookbook is a PlanSpec: it launches
            // through the function `blut plan run` uses. It takes no
            // arguments, so a flag that would not reach it is refused.
            if let Some(spec) = super::cookbook::manifest_recipe(reg, &name)? {
                let mut ignored: Vec<&str> = Vec::new();
                if args.trim() != "{}" {
                    ignored.push("--args");
                }
                if config_dir.is_some() || config_name.is_some() || config_key.is_some() {
                    ignored.push("--config-dir/--config-name/--config-key");
                }
                if !set.is_empty() || !sweep.is_empty() {
                    ignored.push("--set/--sweep");
                }
                if launcher != "local" {
                    ignored.push("--launcher");
                }
                if experiment.is_some() {
                    ignored.push("--experiment");
                }
                if !ignored.is_empty() {
                    return Err(anyhow!(
                        "recipe {name} belongs to an installed cookbook and takes none of {} in \
                         0.4; drop them, or copy the recipe's plan (`blut recipe show {name}`) \
                         and edit it",
                        ignored.join(", ")
                    ));
                }
                super::mesh_launch::refuse_stray(
                    &mesh_args,
                    crate::config::launcher::LaunchTarget::Local,
                )?;
                return super::cookbook::launch_plan_text(
                    reg,
                    serde_json::to_string(&spec)?,
                    super::cookbook::SpecLaunch {
                        shared_cache,
                        no_cache,
                        sync_io,
                        tenant,
                        dry_run,
                        launch: super::launch_options::LaunchFlags::default(),
                        intent,
                        json,
                    },
                )
                .await;
            }
            // #3 distributed: parse placement up front so a typo fails the run
            // BEFORE any job dir / state is written (vs deep in the executor).
            let launch_target: crate::config::launcher::LaunchTarget = launcher
                .parse()
                .map_err(|e| anyhow!("invalid --launcher {launcher:?}: {e}"))?;
            crate::config::launcher::check_launcher_env(launch_target)
                .map_err(|e| anyhow!("--launcher {launcher}: {e}"))?;
            crate::config::launcher::check_launcher_tools(launch_target)
                .map_err(|e| anyhow!("{e}"))?;
            // Before `--dry-run` and config mode too: a dry run that reports
            // OK for a placement the real run refuses would be a lie. p2p and
            // cloud are placed by this command; what they need is checked here.
            super::mesh_launch::refuse_stray(&mesh_args, launch_target)?;
            if launch_target == crate::config::launcher::LaunchTarget::P2P {
                super::mesh_launch::check(&mesh_args, "`recipe run`")?;
            } else if launch_target == crate::config::launcher::LaunchTarget::Cloud {
                crate::config::launcher::check_cloud_launch("`recipe run`")
                    .map_err(|e| anyhow!("{e}"))?;
            } else {
                crate::config::launcher::check_launcher_placeable(launch_target, "`recipe run`")
                    .map_err(|e| anyhow!("{e}"))?;
            }
            // ADR 0096: parse the tenant up front (same fail-fast discipline).
            let tenant = crate::tenant::Tenant::parse(&tenant)
                .ok_or_else(|| anyhow!("invalid --tenant '{tenant}'"))?;
            // k8s is not a stage placement: the whole recipe is submitted to the
            // cluster as a BlutPlan and followed there. Nothing below runs.
            if launch_target == crate::config::launcher::LaunchTarget::K8s {
                return run_recipe_on_k8s(
                    reg,
                    &name,
                    &args,
                    dry_run,
                    K8sUnsupported {
                        config_mode: config_dir.is_some()
                            || config_name.is_some()
                            || config_key.is_some()
                            || !set.is_empty()
                            || !sweep.is_empty(),
                        shared_cache,
                        no_cache,
                        sync_io,
                        tenant_is_default: tenant.is_default(),
                        experiment: experiment.is_some(),
                    },
                    intent,
                )
                .await
                .map(|()| None);
            }
            // M2.1: fail before compilation or job-dir creation when the tenant
            // is unknown to the active quota policy. With no config, only the
            // flat `default` tenant exists and owns 100% of usable RAM.
            crate::config::tenants::TenantQuotaPolicy::load()?
                .fraction_for(&tenant)
                .map_err(|e| anyhow!("{e}"))?;
            // Any of these put us in config mode — so a stray --set / --config-key
            // can't be silently dropped (run_recipe_sweep then errors cleanly if
            // --config-dir/--config-name are missing).
            let config_mode = config_dir.is_some()
                || config_name.is_some()
                || config_key.is_some()
                || !set.is_empty()
                || !sweep.is_empty();
            // A real p2p run joins the mesh once; a sweep's combos share it.
            let mesh = if launch_target == crate::config::launcher::LaunchTarget::P2P && !dry_run {
                Some(super::mesh_launch::join(&mesh_args, "`recipe run`").await?)
            } else {
                None
            };
            let outcome: Result<Option<String>> = async {
                if config_mode {
                    if args != "{}" {
                        eprintln!(
                            "warning: --args is ignored in config mode (args come from the config)"
                        );
                    }
                    run_recipe_sweep(
                        reg,
                        &name,
                        config_dir,
                        config_name,
                        config_key,
                        &set,
                        &sweep,
                        dry_run,
                        shared_cache,
                        launch_target,
                        no_cache,
                        sync_io,
                        tenant,
                        experiment,
                        intent,
                    )
                    .await?;
                    Ok(None)
                } else {
                    let raw: serde_json::Value = serde_json::from_str(&args)
                        .with_context(|| format!("parse --args as JSON: {args}"))?;
                    if dry_run {
                        let raw =
                            crate::registry_args::resolve_recipe_args(raw, &tenant, launch_target)
                                .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
                        // `--dry-run` is documented as "without running anything". The
                        // config-mode sweep path honors that (run_recipe_sweep), but the
                        // single-invocation `--args` path previously fell straight into
                        // run_one_recipe — which compiled the plan AND executed every
                        // stage (spawning the warm systemd-run unit + acquiring the
                        // exclusive GPU lock) before any value was produced. Short-circuit
                        // here: VALIDATE the args + confirm the plan COMPILES (so a
                        // dry-run can't report "OK" on invalid args — B/P5), then report
                        // the resolved RAM footprint and return WITHOUT executing or
                        // touching any resource (compile builds the plan; it never runs).
                        let def = lookup_recipe(reg, &name)?;
                        let plan = (def.compile_fn)(raw.clone()).map_err(|e| anyhow!("{e}"))?;
                        println!("{}", dry_run_footprint(&name, &plan)?.1);
                        return Ok(None);
                    }
                    run_one_recipe(
                        reg,
                        &name,
                        raw,
                        None,
                        shared_cache,
                        launch_target,
                        None,
                        no_cache,
                        sync_io,
                        tenant,
                        experiment,
                        intent,
                    )
                    .await
                    .map(Some)
                }
            }
            .await;
            if let Some(mesh) = mesh {
                mesh.close().await;
            }
            return outcome;
        }
    }
    Ok(None)
}

/// `recipe show --json`: schema `blut.recipe/v1`. A recipe of an installed
/// cookbook has its `cookbook` and `plan_spec`; a compiled-in one its
/// `backend`, kinds, `description` and `args_schema`.
fn show_json(reg: &crate::framework::Catalog, name: &str) -> Result<()> {
    if let Some(spec) = super::cookbook::manifest_recipe(reg, name)? {
        let (cookbook, _) = name.rsplit_once('.').unwrap_or((name, ""));
        return super::json_out::emit(
            RECIPE_SCHEMA,
            serde_json::json!({
                "name": name,
                "category": "cookbook",
                "cookbook": cookbook,
                "plan_spec": spec,
            }),
        );
    }
    let r = lookup_recipe(reg, name)?;
    super::json_out::emit(
        RECIPE_SCHEMA,
        serde_json::json!({
            "name": r.name,
            "category": r.category.label(),
            "backend": r.backend_id,
            "input_kinds": r.input_kinds,
            "output_kind": r.output_kind,
            "description": r.description,
            "args_schema": (r.args_schema_fn)(),
        }),
    )
}

/// The schema tag of `recipe show --json`.
const RECIPE_SCHEMA: &str = "blut.recipe/v1";

/// The RAM footprint `recipe run --dry-run` reports, and its report line. It is
/// the footprint launch admission bills before auto-tuning
/// ([`prepare_compiled_plan_launch`]): the plan's largest declared envelope at
/// byte granularity (resolved against the measured-peak store when it declares
/// calibration dimensions), or the 2 GiB compatibility floor when no stage
/// declares one ([`footprint_or_floor`] warns, and refuses under
/// `BLUT_STRICT_DECLARATIONS=1`, as a launch does). The line says which.
///
/// It used to report `CompiledPlan::declared_footprint`, whole GiB of the
/// legacy `memory_gib_for` with the 2 GiB floor applied to every plan, so a
/// stage declaring 256 MiB read "≈ 2.0G" while the launch billed 256 MiB.
fn dry_run_footprint(
    name: &str,
    plan: &crate::framework::plan::CompiledPlan,
) -> Result<(crate::broker::Footprint, String)> {
    let declared = plan.max_declared_envelope();
    let warm = warm_context(plan.exec_view().recipe_args);
    let footprint = footprint_or_floor(
        plan_footprint_declared(declared.as_ref(), name, None, warm),
        name,
    )?;
    let basis = match &declared {
        Some((stage, _)) => format!("the largest declared envelope, stage '{stage}'"),
        None => "the compatibility floor: no stage declares an envelope".to_string(),
    };
    let line = format!(
        "[dry-run] recipe={name} resolved RAM footprint ≈ {} ({basis}; before \
         auto-tune). Admission would gate it against free RAM + the {}G floor. \
         No ingredients executed; no GPU/cgroup acquired.",
        human_bytes(footprint.ram_bytes),
        crate::broker::admission::DEFAULT_FLOOR_GIB
    );
    Ok((footprint, line))
}

/// Run ONE recipe invocation end-to-end: compile → job dir → admission gate →
/// scheduler lock → execute → Done/Failed. Extracted from the `recipe run`
/// handler so the sweep runner can call it per combo. `sweep_fp` ties a combo
/// to the sweep-completion index: on success it records the final output so a
/// re-run can skip this combo (best-effort — recording never fails the run).
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_one_recipe(
    reg: &crate::framework::Catalog,
    name: &str,
    args: serde_json::Value,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    // Phase-G scheduler: pin this run to a GPU device. `Some(i)` takes the
    // PER-DEVICE scheduler lock (so cells on distinct GPUs run concurrently)
    // and exports CUDA_VISIBLE_DEVICES; `None` = box default + box-wide lock.
    device_index: Option<usize>,
    // INC D (S4): force-recompute. `true` bypasses the stage cache READ so every
    // stage runs even with a warm entry (the fresh result is still cached).
    no_cache: bool,
    // ADR 0103: force the explicit Inline I/O fallback.
    sync_io: bool,
    // ADR 0096: the tenant whose namespace this run's shared cache lives under.
    tenant: crate::tenant::Tenant,
    // ADR 0090: explicit experiment/campaign key; recipe name when absent.
    experiment: Option<String>,
    // EX-runrec: why the run was launched, for the run ledger (`--intent`).
    intent: crate::run_ledger::Intent,
) -> Result<String> {
    let source_args = args.clone();
    let (args, resolved_handles) =
        crate::registry_args::resolve_recipe_args_reported(args, &tenant, launch_target)
            .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    run_one_recipe_resolved(
        reg,
        name,
        source_args,
        args,
        resolved_handles,
        sweep_fp,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        None,
        intent,
    )
    .await
    .map(|(job_id, _, _)| job_id)
}

/// Partition entry point: resolve registry handles exactly once, bind the
/// typed partition key to every compiled node, and return the exact resolved
/// args that the executor persisted for lineage indexing.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // retained as the single-cell convenience entry point
pub(super) async fn run_one_partitioned_recipe(
    reg: &crate::framework::Catalog,
    name: &str,
    source_args: serde_json::Value,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    partition: blut_types::partition::PartitionKey,
) -> Result<(String, serde_json::Value, String)> {
    let tenant_admission = std::sync::Arc::new(
        crate::broker::tenant_quota::TenantAdmission::prepare(tenant.clone())
            .map_err(|error| anyhow!("tenant admission: {error}"))?,
    );
    prepare_one_partitioned_recipe(
        reg,
        name,
        source_args,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        partition,
        tenant_admission,
    )?
    .execute()
    .await
}

pub(super) struct PreparedPartitionedRecipeLaunch {
    launch: PreparedRecipeLaunch,
    persisted_args: serde_json::Value,
    input_fingerprint: String,
}

impl PreparedPartitionedRecipeLaunch {
    pub(super) fn footprint_gib(&self) -> u32 {
        self.launch.footprint_gib()
    }

    #[cfg(test)]
    pub(super) fn selected_training_io_profile(
        &self,
    ) -> Option<&crate::framework::TrainingIoProfile> {
        self.launch.selected_training_io_profile()
    }

    pub(super) async fn execute(self) -> Result<(String, serde_json::Value, String)> {
        let Self {
            launch,
            persisted_args,
            input_fingerprint,
        } = self;
        launch
            .execute()
            .await
            .map(|job_id| (job_id, persisted_args, input_fingerprint))
    }
}

/// Resolve, compile, bind partition identity, and select async-I/O exactly
/// once. The returned object owns both the exact billed footprint used by the
/// outer backfill semaphore and the executor's private preparation witness.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_one_partitioned_recipe(
    reg: &crate::framework::Catalog,
    name: &str,
    source_args: serde_json::Value,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    partition: blut_types::partition::PartitionKey,
    tenant_admission: std::sync::Arc<crate::broker::tenant_quota::TenantAdmission>,
) -> Result<PreparedPartitionedRecipeLaunch> {
    let (resolved_args, resolved_handles) = crate::registry_args::resolve_recipe_args_reported(
        source_args.clone(),
        &tenant,
        launch_target,
    )
    .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    let recipe = reg
        .find(name)
        .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
    let plan = (recipe.compile_fn)(resolved_args.clone())
        .map_err(|error| anyhow!("recipe compile failed: {error}"))?
        .with_partition(partition);
    let persisted_args = plan.recipe_args().clone();
    let input_fingerprint = crate::config::partition::partition_input_fingerprint_with_execution(
        &source_args,
        &persisted_args,
        &plan.execution_fingerprint(),
    );
    let launch = prepare_compiled_plan_launch(
        reg,
        name,
        plan,
        Some(RecipeMarker {
            name: name.to_string(),
            args: resolved_args,
            source_args: Some(source_args),
            resolved_handles,
            launcher: Some(launch_target.as_str().to_string()),
        }),
        None,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        None,
        tenant_admission,
        super::launch_options::LaunchOptions::default().resolve()?,
    )?;
    Ok(PreparedPartitionedRecipeLaunch {
        launch,
        persisted_args,
        input_fingerprint,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_one_recipe_resolved(
    reg: &crate::framework::Catalog,
    name: &str,
    source_args: serde_json::Value,
    args: serde_json::Value,
    resolved_handles: crate::registry_args::ResolvedHandles,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    partition: Option<blut_types::partition::PartitionKey>,
    intent: crate::run_ledger::Intent,
) -> Result<(String, serde_json::Value, String)> {
    let r = lookup_recipe(reg, name)?;
    let mut plan =
        (r.compile_fn)(args.clone()).map_err(|e| anyhow!("recipe compile failed: {e}"))?;
    if let Some(partition) = partition {
        plan = plan.with_partition(partition);
    }
    let persisted_args = plan.recipe_args().clone();
    let input_fingerprint = crate::config::partition::partition_input_fingerprint_with_execution(
        &source_args,
        &persisted_args,
        &plan.execution_fingerprint(),
    );
    // A registry recipe CAN resume by name+args (the RecipeMarker is the resume
    // oracle for `blut plan resume`). Declarative `.toml` launches pass `None`
    // (no registry recipe to re-compile from) — see `launch_compiled_plan`.
    launch_compiled_plan(
        reg,
        name,
        plan,
        Some(RecipeMarker {
            name: name.to_string(),
            args,
            source_args: Some(source_args),
            resolved_handles,
            launcher: Some(launch_target.as_str().to_string()),
        }),
        sweep_fp,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        // A `recipe run` records its run (D10).
        super::launch_options::LaunchOptions::default()
            .with_run_facts(crate::run_record::surface_facts(reg, name, intent))
            .resolve()?,
    )
    .await
    .map(|job_id| (job_id, persisted_args, input_fingerprint))
}

/// Compile a declared recipe FILE into a runnable plan, dispatching on its
/// extension (ADR 0078): `.toml` → the linear declarative chain; `.star` → a
/// Starlark script (needs the `dsl` feature) evaluated with `args_json` then
/// compiled through the same `PlanSpec` path; `.json` → a `PlanSpec` read
/// verbatim. All three resolve stage NAMES against the registry (no dynamic
/// code loading) and are fully kind-checked before returning. Returns
/// `(plan_name, plan, n_nodes)`.
pub(super) fn compile_declared_recipe(
    reg: &crate::framework::Catalog,
    path: &std::path::Path,
    args_json: &str,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<(String, crate::framework::plan::CompiledPlan, usize)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    // "given" = the user passed real args, semantically (not a string compare
    // against "{}", so `--args "{ }"` / `{}\n` aren't false positives). An
    // unparseable value counts as given so the error surfaces on the arm that
    // actually uses it.
    let args_given = match serde_json::from_str::<serde_json::Value>(args_json) {
        Ok(serde_json::Value::Null) => false,
        Ok(serde_json::Value::Object(o)) => !o.is_empty(),
        Ok(_) => true,
        Err(_) => true,
    };
    match ext.as_str() {
        "toml" => {
            if args_given {
                return Err(anyhow!(
                    "--args is only for .star recipes; a .toml recipe carries its own per-stage args"
                ));
            }
            let mut recipe = crate::recipes::declarative::DeclarativeRecipe::load(path)
                .map_err(|e| anyhow!("{e}"))?;
            resolve_declarative_registry_args(&mut recipe, tenant, launch_target)?;
            let n = recipe.stages.len();
            let plan = recipe.compile(reg).map_err(|e| anyhow!("{e}"))?;
            Ok((recipe.name, plan, n))
        }
        "json" => {
            if args_given {
                return Err(anyhow!(
                    "--args is only for .star recipes; a .json PlanSpec is already fully specified"
                ));
            }
            let body = std::fs::read_to_string(path)
                .with_context(|| format!("read PlanSpec {}", path.display()))?;
            let mut spec: crate::framework::plan_spec::PlanSpec = serde_json::from_str(&body)
                .with_context(|| format!("parse PlanSpec {}", path.display()))?;
            resolve_plan_spec_registry_args(&mut spec, tenant, launch_target)?;
            let n = spec.nodes.len();
            let plan = spec.compile(reg).map_err(|e| anyhow!("{e}"))?;
            Ok((spec.name, plan, n))
        }
        "star" => compile_star_recipe(reg, path, args_json, tenant, launch_target),
        other => Err(anyhow!(
            "unsupported recipe extension '.{other}' — expected .toml, .star, or .json"
        )),
    }
}

/// The `.star` arm of [`compile_declared_recipe`] (ADR 0078). Starlark runs
/// OUT OF PROCESS: the engine shells out to the `blut-dsl` binary (which
/// links `starlark`, and hence its `serde_json/arbitrary_precision` feature,
/// away from the engine), captures the emitted `PlanSpec` JSON, then compiles
/// it against the registry through the same path a `.json` recipe uses. The
/// engine binary itself never links Starlark.
fn compile_star_recipe(
    reg: &crate::framework::Catalog,
    path: &std::path::Path,
    args_json: &str,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<(String, crate::framework::plan::CompiledPlan, usize)> {
    let source_args: serde_json::Value =
        serde_json::from_str(args_json).with_context(|| "parse --args as JSON")?;
    let args =
        crate::registry_args::resolve_recipe_args(source_args.clone(), tenant, launch_target)
            .map_err(|e| anyhow!("registry arg resolution for Starlark build args: {e}"))?;
    let resolved_args_json =
        serde_json::to_string(&args).context("serialize registry-resolved Starlark build args")?;
    let src =
        std::fs::read_to_string(path).with_context(|| format!("read script {}", path.display()))?;
    let label = path.display().to_string();

    // Run `blut-dsl <script> --args <json>` and capture its PlanSpec JSON.
    let bin = blut_dsl_binary();
    let out = std::process::Command::new(&bin)
        .arg(path)
        .arg("--args")
        .arg(&resolved_args_json)
        .output()
        .with_context(|| {
            format!(
                "run the Starlark evaluator `{}` for {label} — is `blut-dsl` installed? \
                 (set $BLUT_DSL_BIN to its path, or author the recipe as `.json`)",
                bin.display()
            )
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(anyhow!("blut-dsl failed on {label}: {}", stderr.trim()));
    }
    let mut spec: crate::framework::plan_spec::PlanSpec = serde_json::from_slice(&out.stdout)
        .with_context(|| format!("parse the PlanSpec blut-dsl emitted for {label}"))?;
    resolve_plan_spec_registry_args(&mut spec, tenant, launch_target)?;

    let n = spec.nodes.len();
    let fingerprint = spec.provenance_fingerprint(&src, &args);
    let plan = spec.compile(reg).map_err(|e| anyhow!("{e}"))?;
    // Stamp richer provenance than PlanSpec::compile's default blob: the
    // script path + content-hash fingerprint + the args it was built with, so
    // lineage records exactly what produced this plan.
    let plan = plan.override_recipe_args(serde_json::json!({
        "starlark": true,
        "script_path": label,
        "plan_fingerprint": fingerprint.to_hex(),
        "version": crate::framework::plan_spec::PLAN_SPEC_VERSION,
        "args": args,
        "source_args": source_args,
    }));
    Ok((spec.name, plan, n))
}

/// Resolve every stage argument in a PlanSpec, including nested `map_output`
/// templates, before any registered stage receives typed args.
fn resolve_plan_spec_registry_args(
    spec: &mut crate::framework::plan_spec::PlanSpec,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let mut resolve = |args| {
        crate::registry_args::resolve_recipe_args(args, tenant, launch_target)
            .map_err(|e| anyhow!("{e}"))
    };
    resolve_plan_spec_args_with(spec, &mut resolve)
}

fn resolve_plan_spec_args_with(
    spec: &mut crate::framework::plan_spec::PlanSpec,
    resolve: &mut impl FnMut(serde_json::Value) -> Result<serde_json::Value>,
) -> Result<()> {
    for node in &mut spec.nodes {
        node.args = resolve(std::mem::take(&mut node.args))
            .map_err(|e| anyhow!("registry arg resolution for stage '{}': {e}", node.stage))?;
    }
    for expansion in &mut spec.expansions {
        resolve_plan_spec_args_with(&mut expansion.template, resolve)?;
    }
    Ok(())
}

fn resolve_declarative_registry_args(
    recipe: &mut crate::recipes::declarative::DeclarativeRecipe,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let mut resolve = |args| {
        crate::registry_args::resolve_recipe_args(args, tenant, launch_target)
            .map_err(|e| anyhow!("{e}"))
    };
    resolve_declarative_args_with(recipe, &mut resolve)
}

fn resolve_declarative_args_with(
    recipe: &mut crate::recipes::declarative::DeclarativeRecipe,
    resolve: &mut impl FnMut(serde_json::Value) -> Result<serde_json::Value>,
) -> Result<()> {
    for stage in &mut recipe.stages {
        stage.args = resolve(std::mem::take(&mut stage.args))
            .map_err(|e| anyhow!("registry arg resolution for stage '{}': {e}", stage.stage))?;
    }
    Ok(())
}

/// Locate the `blut-dsl` evaluator binary: `$BLUT_DSL_BIN` if set, else a
/// sibling of the current executable (the usual install layout), else bare
/// `blut-dsl` resolved on `$PATH`.
fn blut_dsl_binary() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("BLUT_DSL_BIN") {
        return std::path::PathBuf::from(p);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("blut-dsl");
        if sibling.exists() {
            return sibling;
        }
    }
    std::path::PathBuf::from("blut-dsl")
}

/// Launch an ALREADY-COMPILED plan end-to-end: footprint → job dir → ExecCtx →
/// admission gate → scheduler lock → execute → Done/Failed → lineage index.
/// The shared launch core behind both `run_one_recipe` (a registry recipe,
/// compiled via its `compile_fn`) and the declarative `.toml` launch path
/// (`recipe declare --run`, compiled via `DeclarativeRecipe::compile`). Both
/// paths get IDENTICAL admission/containment/cache treatment — the only
/// difference is `marker`: `Some` for a registry recipe (resumable by
/// name+args), `None` for a declarative launch (no registry recipe to resume
/// from, so no marker is written).
pub(super) struct PreparedRecipeLaunch {
    name: String,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    footprint: crate::broker::Footprint,
    tenant_admission: std::sync::Arc<crate::broker::tenant_quota::TenantAdmission>,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    job_id: String,
    job_dir: std::path::PathBuf,
    ctx: crate::framework::ExecCtx,
    device_index: Option<usize>,
    #[cfg(feature = "cloud")]
    cloud: Option<super::cloud::CloudRun>,
    /// General-runner launch options, recorded in `launch.json`.
    launch: super::launch_options::LaunchOptions,
}

impl PreparedRecipeLaunch {
    /// Whole-GiB charge for outer schedulers. The exact prepared footprint
    /// includes the selected async-I/O profile; saturation only affects values
    /// too large for Tokio's `u32` semaphore API, which already run alone.
    pub(super) fn footprint_gib(&self) -> u32 {
        let gib = self
            .footprint
            .ram_bytes
            .div_ceil(crate::broker::footprint::GIB);
        u32::try_from(gib).unwrap_or(u32::MAX)
    }

    #[cfg(test)]
    pub(super) fn selected_training_io_profile(
        &self,
    ) -> Option<&crate::framework::TrainingIoProfile> {
        self.ctx.training_io_profiles.values().next()
    }

    pub(super) async fn execute(self) -> Result<String> {
        let Self {
            name,
            plan,
            marker,
            sweep_fp,
            footprint,
            tenant_admission,
            tenant,
            experiment,
            job_id,
            job_dir,
            ctx,
            device_index,
            #[cfg(feature = "cloud")]
            cloud,
            launch,
        } = self;

        // The cloud queue is reached before anything is written for the job,
        // so a wrong endpoint or rejected credentials leave nothing behind.
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud {
            cloud.probe().await?;
        }

        // Admission and the scheduler lock come BEFORE anything is written for
        // this job. A launch refused here never started: it used to leave a
        // job directory marked `failed` behind, one per refused attempt, in
        // `blut jobs` (the same reason `plan resume` takes them first).
        //
        // This reservation consumes the same exact footprint and immutable
        // TenantAdmission snapshot used during profile selection. In
        // particular, a prepared partition cell cannot silently re-probe or
        // resolve a second async-I/O candidate before execution.
        //
        // A cloud run takes neither: its stages run on the workers, so this
        // machine's free RAM and its one training slot say nothing about it.
        #[cfg(feature = "cloud")]
        let runs_here = cloud.is_none();
        #[cfg(not(feature = "cloud"))]
        let runs_here = true;
        let super::launch_admission::LaunchGuards {
            reservation: _tenant_reservation,
            lock,
            ticker: _presence_ticker,
            supersede: _supersede,
        } = super::launch_admission::reserve_and_lock(super::launch_admission::LaunchLockRequest {
            runs_here,
            tenant_admission: &tenant_admission,
            footprint: &footprint,
            device_index,
            holder: format!("blut-recipe:{job_id}"),
            job_id: &job_id,
            launch: &launch,
        })
        .map_err(|error| match error {
            super::launch_admission::LaunchLockError::Admission(reason) => {
                anyhow!("recipe '{name}' admission refused: {reason}")
            }
            super::launch_admission::LaunchLockError::Lock(error) => {
                anyhow::Error::new(LaunchBusy { why: error })
            }
        })?;

        // Preparation may wait behind an outer scheduler, so it must not leave
        // an orphan job directory merely by computing an admission witness.
        // Materialize persistent job state only once execution actually owns
        // that scheduler permit.
        //
        // The experiment label is settled before anything is written. A launch
        // named by a deploy URI (`registry://plan@prod`) defaulted it to that
        // URI, which is not a valid experiment name, and failed after the job
        // directory existed but before its state did: `blut jobs` then listed a
        // job that read as `running` forever.
        let run_experiment = experiment.clone();
        let experiment = experiment.unwrap_or_else(|| experiment_label(&name));
        if !crate::experiment_registry::is_safe_experiment_name(&experiment) {
            return Err(anyhow!(
                "invalid --experiment '{experiment}' (expected [A-Za-z0-9_.-]+)"
            ));
        }
        let materialized_job_dir = crate::paths::job_dir(&job_id)?;
        debug_assert_eq!(materialized_job_dir, job_dir);
        let markerless = marker.is_none();
        let run = crate::run_record::LaunchFacts {
            recipe: &name,
            args: plan.recipe_args(),
            experiment: run_experiment.as_deref(),
            run_facts: launch.run_facts.as_ref(),
            handles: None,
        };
        let persisted =
            persist_launch_records(&job_id, &job_dir, &tenant, &experiment, marker, run);
        // Not held across the awaits below: this future is moved through
        // several frames of every launch.
        drop(run_experiment);
        if let Err(error) = persisted {
            // Nothing ran: remove the partial job rather than leave one behind.
            let _ = std::fs::remove_dir_all(&job_dir);
            return Err(error);
        }
        let _driver = crate::jobs::record_driver(&job_id);
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud
            && let Err(error) = cloud.record(&job_dir)
        {
            let _ = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::State,
            );
            return Err(error);
        }

        // KILL-2/KILL-3: bind this job so backend spawns mirror the python
        // child's PROCESS GROUP id into the job pid file (not blut's own pid).
        crate::python_kill::bind_current_job(job_id.clone());

        // KILL-3: trap SIGTERM/ctrl-c. On signal, cancel the executor token AND
        // killpg the live child group, then return so the scheduler lock drops.
        install_cancel_handler(ctx.cancel.clone());

        // Sensord marks an event dispatched only after this exact recipe owns
        // both its tenant reservation and scheduler lock. The durable marker
        // closes the daemon-crash window: restart recovery treats an admitted
        // child as seen even if the parent died before appending `.seen`.
        if let Err(error) = crate::trigger::acknowledge_admission_from_env(&job_id) {
            crate::python_kill::unbind_current_job();
            if let Err(state_error) = crate::run_record::finish_run(
                &job_id,
                JobState::Failed,
                &crate::run_record::OutcomeSrc::State,
            ) {
                tracing::warn!("write Failed state for {job_id}: {state_error}");
            }
            return Err(anyhow!(
                "recipe '{name}' could not acknowledge trigger admission: {error}"
            ));
        }

        eprintln!("recipe {name}");
        eprintln!("job    {job_id}");
        eprintln!("dir    {}", job_dir.display());
        if let Some(lock) = &lock {
            tracing::debug!("lock   {}", lock.path().display());
        }

        // A launch with no recipe marker (a plan file, a declared recipe, a
        // deploy pointer) is re-indexed from its plan graph, so the graph
        // carries the name the run is recorded under. A pointer launch is
        // recorded as `registry://plan@<name>` while its graph kept the
        // published spec's name: `lineage reindex` then refused the run
        // ("recipe is immutable"), or on a fresh index recorded the spec name,
        // so an SLA rule scoped to the pointer stopped matching its runs.
        if markerless {
            persist_plan_graph_as(&plan, &job_dir, &name);
        } else {
            persist_plan_graph(&plan, &job_dir);
        }
        // The general runner's resume records: the PlanSpec a `plan run` job
        // ran, and how the job was launched. Best-effort, like the graph.
        if let Some(spec) = &launch.resume_spec {
            match serde_json::to_vec_pretty(spec) {
                Ok(body) => {
                    if let Err(e) = std::fs::write(job_dir.join("planspec.json"), body) {
                        tracing::warn!("write planspec.json for {job_id}: {e}");
                    }
                }
                Err(e) => tracing::warn!("encode planspec.json for {job_id}: {e}"),
            }
        }
        if let Err(e) = launch.persist(&job_dir) {
            tracing::warn!("write launch.json for {job_id}: {e:#}");
        }
        // `ctx` owns the private preparation witness, so `execute_plan`
        // dispatches this exact post-DCE plan/profile without resolving again.
        let result = crate::framework::execute_plan(plan, ctx).await;
        #[cfg(feature = "cloud")]
        if let Some(cloud) = &cloud {
            cloud.sweep(&job_dir).await;
        }
        drop(lock);
        crate::python_kill::unbind_current_job();
        match result {
            Ok(result) => {
                crate::run_record::finish_run(
                    &job_id,
                    JobState::Done,
                    &crate::run_record::OutcomeSrc::State,
                )
                .with_context(|| format!("write Done state for {job_id}"))?;
                eprintln!(
                    "done — {} ingredients, {} cache hits, {} misses, elapsed {:?}",
                    result.n_stages, result.n_cache_hits, result.n_cache_misses, result.elapsed
                );
                if !result.warnings.is_empty() {
                    eprintln!(
                        "⚠ training OK — completed with {} advisory warning(s) (the run did NOT fail):",
                        result.warnings.len()
                    );
                    for warning in &result.warnings {
                        eprintln!(
                            "    · {} (advisory, skipped): {}",
                            warning.stage, warning.reason
                        );
                    }
                    eprintln!(
                        "  the trained output + metrics are preserved — `blut results {job_id}` / `blut lineage show {job_id}`."
                    );
                }
                if let Some(fingerprint) = sweep_fp {
                    record_sweep_completion(fingerprint, &job_id);
                }
                if let Err(error) = crate::lineage_db::ingest_job(&job_id, &name, "done") {
                    tracing::warn!("lineage index {job_id}: {error}");
                }
                write_run_summary(
                    &job_id,
                    &job_dir,
                    RunOutcome::Succeeded {
                        stages_total: result.n_stages,
                        cache_hits: result.n_cache_hits,
                        cache_misses: result.n_cache_misses,
                        warnings: result.warnings.len(),
                    },
                );
                Ok(job_id)
            }
            Err(error) => {
                let (state, outcome) = terminal_for_error(&error);
                if let Err(state_error) = crate::run_record::finish_run(
                    &job_id,
                    state,
                    &crate::run_record::OutcomeSrc::Plan(&error),
                ) {
                    tracing::warn!("write {outcome} state for {job_id}: {state_error}");
                }
                if let Err(index_error) = crate::lineage_db::ingest_job(&job_id, &name, outcome) {
                    tracing::debug!("lineage index ({outcome}) {job_id}: {index_error}");
                }
                // Carries the job and its state, for a `--json` run result.
                let error = anyhow::Error::new(super::json_out::LaunchEnded {
                    job_id: job_id.clone(),
                    state,
                    source: error,
                });
                write_run_summary(&job_id, &job_dir, RunOutcome::Failed { error: &error });
                Err(error)
            }
        }
    }
}

/// The job state and lineage outcome for a plan that ended in `error`. A run
/// stopped by `blut cancel` or Ctrl-C used to be recorded as `failed` in the
/// lineage index, beside a `cancelled` job state.
pub(super) fn terminal_for_error(error: &crate::framework::PlanError) -> (JobState, &'static str) {
    let cancelled = match error {
        crate::framework::PlanError::Cancelled => true,
        crate::framework::PlanError::StageFailed { source, .. } => {
            matches!(source, crate::framework::StageError::Cancelled)
        }
        _ => false,
    };
    if cancelled {
        (JobState::Cancelled, "cancelled")
    } else {
        (JobState::Failed, "failed")
    }
}

/// The default experiment label for a launch named `name`: the name itself
/// when it is a valid experiment name, else the name with every other
/// character replaced by `_` (a deploy URI, say).
fn experiment_label(name: &str) -> String {
    if crate::experiment_registry::is_safe_experiment_name(name) {
        return name.to_string();
    }
    let label: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let label = label.trim_start_matches(['.', '-']).replace("..", "_");
    if crate::experiment_registry::is_safe_experiment_name(&label) {
        label
    } else {
        "plan".to_string()
    }
}

/// Write a starting job's records: tenant, experiment, launch provenance, the
/// resume marker (registry recipes only — a declared plan has no recipe to
/// re-compile on resume), `trial.json` when the run facts name a trial (any
/// role, never a preflight), `state = running`, and last the run ledger's
/// `RunStarted` when the launch is a run ([`crate::run_record::start_run`]).
///
/// `run` says what the launch knows about its run. The arguments its config
/// fingerprint is taken over, and its datasets, come from `marker` when there
/// is one.
fn persist_launch_records(
    job_id: &str,
    job_dir: &std::path::Path,
    tenant: &crate::tenant::Tenant,
    experiment: &str,
    marker: Option<RecipeMarker>,
    run: crate::run_record::LaunchFacts<'_>,
) -> Result<()> {
    crate::jobs::write_tenant(job_id, tenant)
        .with_context(|| format!("persist tenant for {job_id}"))?;
    crate::jobs::write_experiment(job_id, experiment)
        .with_context(|| format!("persist experiment for {job_id}"))?;
    crate::jobs::write_provenance(job_id, crate::lineage_db::git_head_sha())
        .with_context(|| format!("persist provenance for {job_id}"))?;
    if let Some(marker) = &marker {
        marker.write_to(job_dir)?;
    }
    if let Some(trial) = run.run_facts.and_then(|facts| facts.marker(tenant)) {
        crate::exp::marker::write_trial_marker(job_dir, &trial)
            .with_context(|| format!("write the trial marker of {job_id}"))?;
    }
    crate::jobs::write_state(job_id, JobState::Running)
        .with_context(|| format!("write Running state for {job_id}"))?;
    let run = crate::run_record::LaunchFacts {
        args: marker.as_ref().map_or(run.args, |m| &m.args),
        handles: marker.as_ref().map(|m| &m.resolved_handles),
        ..run
    };
    crate::run_record::start_run(job_id, tenant, &run)
        .with_context(|| format!("record the start of {job_id} in the run ledger"))?;
    Ok(())
}

/// Backstop: every local launch passes through `prepare_compiled_plan_launch`.
/// A k8s placement that reaches it was not submitted to a cluster, and a p2p
/// or cloud placement has no execution adapter on any command path; running
/// either on this machine would claim a placement that did not happen. It
/// refuses before the job directory exists.
fn refuse_unplaced_local_launch(
    name: &str,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let surface = format!("'{name}' on this path");
    if launch_target == crate::config::launcher::LaunchTarget::K8s {
        return Err(anyhow!(crate::config::k8s_cluster::refuse_surface(
            &surface
        )));
    }
    // A p2p launch is placed when the command that started it joined a mesh.
    #[cfg(feature = "p2p")]
    if launch_target == crate::config::launcher::LaunchTarget::P2P
        && super::mesh_launch::active().is_some()
    {
        return Ok(());
    }
    // A cloud launch installs its adapter below; what it needs is checked
    // there, so a build without the feature still refuses here.
    if launch_target == crate::config::launcher::LaunchTarget::Cloud {
        return crate::config::launcher::check_cloud_launch(&surface).map_err(|e| anyhow!("{e}"));
    }
    crate::config::launcher::check_launcher_placeable(launch_target, &surface)
        .map_err(|e| anyhow!("{e}"))
}

/// Refuse a preset job id that [`crate::jobs::new_job_id`] could not have
/// made: `YYYYMMDD-HHMMSS-NNNNNNNNN`, digits only.
fn check_preset_job_id(job_id: &str) -> Result<()> {
    let parts: Vec<&str> = job_id.split('-').collect();
    let shaped = matches!(parts.as_slice(), [date, time, nanos]
        if date.len() == 8 && time.len() == 6 && nanos.len() == 9)
        && parts
            .iter()
            .all(|part| part.bytes().all(|b| b.is_ascii_digit()));
    if shaped {
        Ok(())
    } else {
        Err(anyhow!(
            "preset job id '{job_id}' is not a job id (YYYYMMDD-HHMMSS-NNNNNNNNN)"
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_compiled_plan_launch(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    tenant_admission: std::sync::Arc<crate::broker::tenant_quota::TenantAdmission>,
    launch: super::launch_options::LaunchOptions,
) -> Result<PreparedRecipeLaunch> {
    use crate::framework::ExecCtx;
    let mut plan = plan;
    if let Some(needs) = &launch.default_needs {
        plan.apply_default_needs(needs);
    }

    refuse_unplaced_local_launch(name, launch_target)?;

    let admission_snapshot = tenant_admission.snapshot();
    // One scan: the plan's largest declared envelope feeds auto-tune, the
    // launch footprint, and the sync base below (ADR 0133).
    let declared = plan.max_declared_envelope();
    let admitted_workers = admitted_workers_for(
        name,
        plan.exec_view().recipe_args,
        declared.as_ref(),
        admission_snapshot,
    );
    let admitted_batch_size = admitted_workers.and_then(|workers| {
        admitted_batch_size_for(
            name,
            plan.exec_view().recipe_args,
            declared.as_ref(),
            workers,
            admission_snapshot,
        )
    });
    let warm = warm_context(plan.exec_view().recipe_args);
    let tuned = admitted_workers.map(|w| (w, admitted_batch_size));
    let footprint = footprint_or_floor(
        plan_footprint_declared(declared.as_ref(), name, tuned, warm),
        name,
    )?;

    let job_id = match &launch.preset_job_id {
        Some(job_id) => {
            check_preset_job_id(job_id)?;
            job_id.clone()
        }
        None => crate::jobs::new_job_id(),
    };
    let job_dir = crate::paths::jobs_dir()?.join(&job_id);
    if launch.preset_job_id.is_some() && job_dir.symlink_metadata().is_ok() {
        return Err(anyhow!(
            "job {job_id} already exists ({}); a preset job id names a new job",
            job_dir.display()
        ));
    }
    let mut ctx = launch
        .apply(ExecCtx::new(job_dir.clone()))
        .with_tenant(tenant.clone())
        .with_sync_io(sync_io);
    // EX-FND's launch seams: a control policy (under the NaN safety net), the
    // plan deadline, and the variables that say which run this is. The last
    // are set for every launch; a trial's own come only with its run facts.
    if let Some(slot) = &launch.control {
        ctx = ctx.with_control(with_nan_safety(slot.0.clone()));
    }
    if let Some(deadline) = launch.deadline {
        ctx = ctx.with_deadline(deadline);
    }
    let run_facts = launch.run_facts.clone().unwrap_or_default();
    ctx = ctx.with_run_env(run_facts.env(&job_id, &job_dir, run_facts.resume_attempt.unwrap_or(1)));
    if let Some(budget) = tenant_admission
        .executor_budget_gib(crate::broker::admission::DEFAULT_FLOOR_GIB)
        .map_err(|error| anyhow!("tenant admission: {error}"))?
    {
        ctx = ctx.with_memory_budget(budget);
    }
    ctx = ctx
        .with_launch_target(launch_target)
        .with_device_index(device_index);
    #[cfg(feature = "p2p")]
    if launch_target == crate::config::launcher::LaunchTarget::P2P {
        ctx = super::mesh_launch::attach(ctx)?;
    }
    let gpu_pool = crate::config::launcher::launcher_for(launch_target).capacity();
    let gpu_inventory = crate::broker::gpu::GpuInventory::probe();
    let gpu_inventory = if gpu_inventory.len() >= gpu_pool.max(1) {
        gpu_inventory
    } else {
        crate::broker::gpu::GpuInventory::homogeneous(gpu_pool.max(1), 0)
    };
    ctx = ctx.with_gpu_scheduler(crate::broker::gpu::GpuScheduler::new(gpu_inventory));
    if let Some(workers) = admitted_workers {
        ctx = ctx.with_admitted_workers(workers);
    }
    if let Some(batch_size) = admitted_batch_size {
        ctx = ctx.with_admitted_batch_size(batch_size);
    }
    let plan_args = plan.exec_view().recipe_args.clone();
    let (plan, footprint) = configure_training_io_admission(
        &format!("recipe '{name}'"),
        plan,
        &mut ctx,
        &plan_args,
        admitted_workers,
        admitted_batch_size,
        footprint,
        admission_snapshot,
        launch_target,
    )?;
    ctx = ctx.with_bypass_cache(no_cache);
    if shared_cache && let Some(global) = crate::framework::CacheHandle::default_global_path() {
        let cache_handle = (*ctx.cache)
            .clone()
            .with_global(global)
            .with_tenant(&tenant);
        if let Some(global) = &cache_handle.global {
            std::fs::create_dir_all(global)
                .with_context(|| format!("create global cache dir {}", global.display()))?;
        }
        ctx.cache = std::sync::Arc::new(cache_handle);
    }
    if let Some(remote) = remote_cache_from_env(reg, &tenant)? {
        let cache_handle = (*ctx.cache).clone().with_remote_tier(remote);
        ctx.cache = std::sync::Arc::new(cache_handle);
    }
    #[cfg(feature = "cloud")]
    let cloud = if launch_target == crate::config::launcher::LaunchTarget::Cloud {
        let (with_cloud, cloud) =
            super::cloud::install_cloud_launch(reg, ctx, &job_dir, &tenant, &format!("'{name}'"))?;
        ctx = with_cloud;
        Some(cloud)
    } else {
        None
    };
    #[cfg(not(feature = "cloud"))]
    let _ = reg;

    Ok(PreparedRecipeLaunch {
        name: name.to_string(),
        plan,
        marker,
        sweep_fp,
        footprint,
        tenant_admission,
        tenant,
        experiment,
        job_id,
        job_dir,
        ctx,
        device_index,
        #[cfg(feature = "cloud")]
        cloud,
        launch,
    })
}

/// Environment variable naming the content-addressed remote cache tier for a
/// recipe launch: a directory or `file://` URL, a URL of a registered store
/// backend's scheme, or (with the `s3` feature) an `s3://bucket/prefix` URL.
/// Stage outputs are written through to it and a cold machine or pod reads
/// earlier results back from it.
pub(super) const REMOTE_CACHE_ENV: &str = "BLUT_REMOTE_CACHE";

/// Open the remote cache tier named by [`REMOTE_CACHE_ENV`], if set.
///
/// Credentials for an `s3://` URL come from the `AWS_*` environment only, never
/// from the value itself. The store is probed once here so a wrong endpoint or
/// rejected credentials fail the launch before any stage runs: writes to the
/// remote tier are best-effort later on, and a run that silently kept its
/// outputs local would look like a success to whoever reads the store.
fn remote_cache_from_env(
    reg: &crate::framework::Catalog,
    tenant: &crate::tenant::Tenant,
) -> Result<Option<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>>> {
    let Some(raw) = std::env::var_os(REMOTE_CACHE_ENV) else {
        return Ok(None);
    };
    let raw = raw
        .into_string()
        .map_err(|_| anyhow!("{REMOTE_CACHE_ENV} is not valid UTF-8"))?;
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let prefix = if tenant.is_default() {
        "cache".to_string()
    } else {
        format!("cache/{}", tenant.as_path().display())
    };
    let tier = open_remote_tier(reg, raw, &prefix)?;
    let probe =
        crate::framework::object_store::ObjectKey::Chunk(crate::framework::ContentHash([0; 32]))
            .relative_path();
    tier.exists(&probe)
        .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: remote cache is not reachable: {error}"))?;
    eprintln!("remote cache {}", redact_store_location(raw));
    Ok(Some(tier))
}

/// Dispatch by scheme (#143): a store backend registered for the location's
/// scheme wins, then the built-in local directory backend (a path or a
/// `file://` URL), then the built-in `s3` support.
fn open_remote_tier(
    reg: &crate::framework::Catalog,
    raw: &str,
    prefix: &str,
) -> Result<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>> {
    use crate::framework::store_backend::{Dispatch, LocalDirBackend, dispatch};
    match dispatch(reg, raw) {
        Dispatch::Registered(backend) => backend
            .open(raw, prefix)
            .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: {error:#}")),
        Dispatch::LocalDir => Ok(std::sync::Arc::new(LocalDirBackend::open_store(
            raw, prefix,
        )?)),
        Dispatch::Builtin => Ok(std::sync::Arc::new(open_remote_cache(raw, prefix)?)),
    }
}

fn open_remote_cache(
    raw: &str,
    prefix: &str,
) -> Result<crate::framework::object_store::BlockingObjectStore> {
    if raw.contains("://") {
        #[cfg(feature = "s3")]
        {
            let store = crate::framework::object_store::ObjectStore::from_url(raw, prefix)
                .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: {error}"))?;
            return Ok(store.blocking());
        }
        #[cfg(not(feature = "s3"))]
        {
            let _ = prefix;
            return Err(anyhow!(
                "{REMOTE_CACHE_ENV} is a URL, but this binary was built without the \
                 `s3` feature; rebuild with it, or name a local directory"
            ));
        }
    }
    crate::framework::store_backend::LocalDirBackend::open_store(raw, prefix)
}

/// Scheme and bucket only: a remote-cache location is printed in job logs, so
/// anything after the bucket (and any userinfo, which `from_url` refuses
/// anyway) stays out of them.
fn redact_store_location(raw: &str) -> String {
    match raw.split_once("://") {
        Some((scheme, rest)) => {
            let host = rest.split('/').next().unwrap_or("");
            let host = host.rsplit('@').next().unwrap_or(host);
            format!("{scheme}://{host}/…")
        }
        None => raw.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn launch_compiled_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    marker: Option<RecipeMarker>,
    sweep_fp: Option<crate::framework::ContentHash>,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    device_index: Option<usize>,
    no_cache: bool,
    sync_io: bool,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    launch: super::launch_options::LaunchOptions,
) -> Result<String> {
    wait_for_launch_ram(name, &plan, launch_target, &launch).await?;
    let tenant_admission = std::sync::Arc::new(
        crate::broker::tenant_quota::TenantAdmission::prepare(tenant.clone())
            .map_err(|error| anyhow!("tenant admission: {error}"))?,
    );
    prepare_compiled_plan_launch(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        launch_target,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        tenant_admission,
        launch,
    )?
    .execute()
    .await
}

/// On the host queue, hold a local launch while the box's free RAM is too low
/// for the launch-wide gates, within the launch's `--wait`, and fail it as not
/// admitted (exit 75) when the wait ends. Those gates refuse at once and stay
/// as they are: this only keeps a momentary shortage from reaching them. They
/// probe again afterwards, so a shortage that returns in between still
/// refuses, as before.
///
/// Without the host queue the launch keeps the old contract (no `--wait`; a
/// refusal is final), and a launch that does not run here is not this box's
/// to hold.
async fn wait_for_launch_ram(
    name: &str,
    plan: &crate::framework::plan::CompiledPlan,
    launch_target: crate::config::launcher::LaunchTarget,
    launch: &super::launch_options::LaunchOptions,
) -> Result<()> {
    if !launch.gpu_via_ledger || launch_target != crate::config::launcher::LaunchTarget::Local {
        return Ok(());
    }
    let declared = plan.max_declared_envelope();
    let warm = warm_context(plan.exec_view().recipe_args);
    let need_gib = footprint_or_floor(
        plan_footprint_declared(declared.as_ref(), name, None, warm),
        name,
    )?
    .ram_bytes as f64
        / crate::broker::GIB as f64;
    crate::broker::tenant_quota::wait_for_live_headroom(
        need_gib,
        crate::broker::admission::DEFAULT_FLOOR_GIB,
        launch.admission_wait(),
        std::time::Duration::from_secs(5),
        crate::broker::tenant_quota::launch_snapshot,
    )
    .await
    .map_err(|held| {
        let (waited, hold) = *held;
        anyhow::Error::new(crate::framework::PlanError::NotAdmitted {
            node_idx: 0,
            stage: "launch.ram".to_string(),
            waited,
            holds: vec![hold],
        })
    })
}

/// Launch one job of a trial and wait for it. Returns its job id.
///
/// `launch` is settled against the host here, after the class is set, so pass it
/// unresolved: resolving it first would take the class from the terminal.
///
/// # The trial ticket contract
///
/// Both the experiment and the scheduling track rely on this (docs/EXPERIMENTS.md
/// §9, EX-FND). What a trial asks the host queue for:
///
/// - **The class is always explicit**: the trial's own, else batch. It is never
///   taken from the terminal. [`LaunchOptions::resolve`] picks interactive when
///   stdin is one, and interactive work is not held back while a person uses the
///   machine, so `blut exp submit --foreground` would pass every limit that
///   batch work obeys.
/// - **Ticket metadata**: the project and priority of the experiment's spec.
///   Never freezable, never superseded by a newer ticket, never `--after`
///   another.
/// - **Always top-level.** A trial never inherits the lease of a job it is
///   started from. A nested launch takes only pool slots, so a GPU trial would
///   run with no GPU lease.
/// - **The wait is unlimited**, bounded by the trial's deadline.
///
/// This function enforces all four. The project and priority are taken from
/// `launch` (the caller sets them from the spec); anything else its ticket
/// metadata held is dropped. A wait given in `launch` is kept.
///
/// When the host has no room, because the scheduler lock is held on a host
/// without `broker.toml` or a node was not admitted within its wait, the
/// error holds a [`PlanError::NotAdmitted`](crate::framework::PlanError) in
/// its chain: the trial was not admitted, it did not fail.
///
/// The outputs go to the global cache, so scoring the same checkpoint again, or
/// a retry after a crash, is a cache hit.
///
/// [`LaunchOptions::resolve`]: super::launch_options::LaunchOptions::resolve
#[allow(dead_code)] // read by EX-driver
pub(crate) async fn launch_trial_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    tenant: crate::tenant::Tenant,
    experiment: Option<String>,
    launch: super::launch_options::LaunchOptions,
) -> Result<String> {
    let meta = top_level_ticket_meta(&launch.ticket_meta)?;
    let launch = with_trial_class(launch)
        .with_ticket_meta(meta)
        .top_level()
        .with_unlimited_wait_by_default()
        .resolve()?;
    let (marker, sweep_fp, device_index) = (None, None, None);
    let (shared_cache, no_cache, sync_io) = (true, false, false);
    launch_compiled_plan(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        launch,
    )
    .await
    .map_err(busy_as_not_admitted)
}

/// The ticket metadata of a trial or a preflight: the project and priority of
/// `asked`, never freezable, no supersede tag, nothing to start after.
fn top_level_ticket_meta(
    asked: &blut_types::sched::TicketMeta,
) -> Result<blut_types::sched::TicketMeta> {
    let mut meta = blut_types::sched::TicketMeta::new()
        .with_priority(asked.priority)
        .map_err(|e| anyhow!("priority: {e}"))?;
    if let Some(project) = &asked.project {
        meta = meta.with_project(project.clone());
    }
    Ok(meta)
}

/// A launch the scheduler lock refused: another process holds it. The text is
/// what `recipe run` and `plan run` always printed; the type lets a trial or a
/// preflight tell "not admitted" from "failed".
#[derive(Debug)]
struct LaunchBusy {
    why: String,
}

impl std::fmt::Display for LaunchBusy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "acquire_exclusive: {}", self.why)
    }
}

impl std::error::Error for LaunchBusy {}

/// What holds the host, when `err` says a launch was not admitted: the
/// scheduler lock ([`LaunchBusy`]) or a node not admitted within its wait.
fn busy_reason(err: &anyhow::Error) -> Option<String> {
    err.chain().find_map(|cause| {
        if let Some(busy) = cause.downcast_ref::<LaunchBusy>() {
            return Some(busy.why.clone());
        }
        match cause.downcast_ref::<crate::framework::PlanError>() {
            Some(not_admitted @ crate::framework::PlanError::NotAdmitted { .. }) => {
                Some(not_admitted.to_string())
            }
            _ => None,
        }
    })
}

/// A held scheduler lock as a [`PlanError::NotAdmitted`] of the first node
/// with no wait, under the original text, so the trial driver classifies it
/// as not admitted. Every other error is unchanged.
///
/// [`PlanError::NotAdmitted`]: crate::framework::PlanError::NotAdmitted
fn busy_as_not_admitted(err: anyhow::Error) -> anyhow::Error {
    let Some(busy) = err.chain().find_map(|c| c.downcast_ref::<LaunchBusy>()) else {
        return err;
    };
    let text = busy.to_string();
    let hold = blut_types::admission::HoldReason::new(
        "scheduler.lock",
        blut_types::admission::HoldKind::Capacity,
    )
    .with_reason(busy.why.clone());
    anyhow::Error::new(crate::framework::PlanError::NotAdmitted {
        node_idx: 0,
        stage: "scheduler.lock".to_string(),
        waited: std::time::Duration::ZERO,
        holds: vec![hold],
    })
    .context(text)
}

/// The class rule of the trial ticket contract: batch unless the trial says
/// otherwise.
fn with_trial_class(
    launch: super::launch_options::LaunchOptions,
) -> super::launch_options::LaunchOptions {
    match launch.class() {
        Some(_) => launch,
        None => launch.with_class(blut_types::admission::QueueClass::Batch),
    }
}

/// Why [`launch_preflight_plan`] did not run the plan to its end.
#[non_exhaustive]
#[allow(dead_code)] // read by SA-preflight
#[derive(Debug)]
pub(crate) enum PreflightLaunchError {
    /// The host has no room yet: a lease is held or, on a host without
    /// `broker.toml`, the scheduler lock is. Nothing ran.
    Busy {
        /// What holds it.
        why: String,
    },
    /// Anything else, the plan's own failure included.
    Failed(anyhow::Error),
}

/// Launch one job of a preflight's smoke run and wait for it. Returns its job
/// id. Pass `launch` unresolved, as to [`launch_trial_plan`].
///
/// # The preflight ticket contract
///
/// - It goes through host admission like any launch, and takes its GPU lease
///   there.
/// - The class is the caller's, else the usual default: interactive on a
///   terminal, else batch. A run capped at a minute or two may take an
///   interactive place; a trial may not.
/// - Always top-level. Never freezable, no supersede, no `--after`.
/// - It is marked as a preflight, so it writes no run record and no
///   `trial.json`, and the experiment ledger holds no `TrialStarted` for it.
/// - Nothing it produces enters the shared cache, and nothing it needs is read
///   from a cache.
///
/// This function enforces all of it. The project and priority come from
/// `launch`, which the caller sets from the spec; the class and the wait are
/// left as `launch` has them. A preflight started inside a nested lease is
/// still a top-level ticket with its own GPU lease.
///
/// [`PreflightLaunchError::Busy`] says the host had no room: the scheduler
/// lock is held on a host without `broker.toml`, or a node was not admitted
/// within its wait. Every other error is [`PreflightLaunchError::Failed`].
///
/// With [`launch_trial_plan`] it is the only way the experiment code reaches
/// this module.
#[allow(dead_code)] // read by SA-preflight
pub(crate) async fn launch_preflight_plan(
    reg: &crate::framework::Catalog,
    name: &str,
    plan: crate::framework::plan::CompiledPlan,
    tenant: crate::tenant::Tenant,
    launch: super::launch_options::LaunchOptions,
) -> std::result::Result<String, PreflightLaunchError> {
    let meta = top_level_ticket_meta(&launch.ticket_meta).map_err(PreflightLaunchError::Failed)?;
    let mut launch = launch
        .with_ticket_meta(meta)
        .top_level()
        .resolve()
        .map_err(PreflightLaunchError::Failed)?;
    launch.run_facts.get_or_insert_default().preflight = true;
    let (marker, sweep_fp, device_index, experiment) = (None, None, None, None);
    let (shared_cache, no_cache, sync_io) = (false, true, false);
    launch_compiled_plan(
        reg,
        name,
        plan,
        marker,
        sweep_fp,
        shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        device_index,
        no_cache,
        sync_io,
        tenant,
        experiment,
        launch,
    )
    .await
    .map_err(|err| match busy_reason(&err) {
        Some(why) => PreflightLaunchError::Busy { why },
        None => PreflightLaunchError::Failed(err),
    })
}

/// Best-effort: record a finished sweep combo into the global sweep-completion
/// index (fingerprint → final-stage output hash + sidecar), so a later sweep
/// re-run skips it. The final stage is the last `output.metadata.json` sidecar
/// (lineage scans stage dirs in order). A failure here must NOT fail the run —
/// the index is a skip optimization, never a correctness gate.
pub(super) fn record_sweep_completion(fp: crate::framework::ContentHash, job_id: &str) {
    let recs = match crate::framework::lineage::scan_artifacts(job_id) {
        Ok(recs) => recs,
        Err(e) => {
            tracing::warn!("sweep completion {job_id}: scan artifacts: {e}");
            return;
        }
    };
    // Pick the TERMINAL stage by numeric node-idx. scan_artifacts sorts
    // sidecar paths LEXICALLY, so `.last()` would pick stage "9" over "10" for
    // a ≥10-stage plan — anchor liveness on the real final stage instead.
    let Some(rec) = recs.iter().max_by_key(|r| stage_idx_of(&r.sidecar_path)) else {
        tracing::warn!("sweep completion {job_id}: no artifacts to anchor liveness");
        return;
    };
    let Some(content_id) = rec.meta.content_id() else {
        tracing::warn!(
            "sweep completion {job_id}: terminal artifact has no portable ArtifactContentId"
        );
        return;
    };
    if let Err(e) = crate::config::sweep_index::record_completion(
        fp,
        job_id,
        content_id.digest(),
        rec.sidecar_path.clone(),
    ) {
        tracing::warn!("sweep completion {job_id}: record: {e}");
    }
}

/// Numeric stage index from a sidecar path whose parent dir is
/// `<idx>-<stage_name>`. Returns 0 if unparseable (so a malformed dir never
/// wins the terminal-stage `max_by_key`).
pub(super) fn stage_idx_of(sidecar: &std::path::Path) -> u32 {
    sidecar
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .and_then(|n| n.split('-').next())
        .and_then(|d| d.parse::<u32>().ok())
        .unwrap_or(0)
}

/// Config-driven recipe run: compose a base config from `--config-dir` /
/// `--config-name` + `--set` overrides, cartesian-expand `--sweep` axes into
/// combos, then run each through [`run_one_recipe`] (admission-gated, scheduler-
/// lock serialized). Combos already complete in the sweep-index are skipped;
/// a failed combo is tallied and reported, never aborting the rest.
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_recipe_sweep(
    reg: &crate::framework::Catalog,
    name: &str,
    config_dir: Option<String>,
    config_name: Option<String>,
    config_key: Option<String>,
    set: &[String],
    sweep: &[String],
    dry_run: bool,
    shared_cache: bool,
    launch_target: crate::config::launcher::LaunchTarget,
    // INC D (S4): force-recompute — threaded into every combo's run_one_recipe.
    no_cache: bool,
    // ADR 0103: force every combo onto Inline I/O.
    sync_io: bool,
    // ADR 0096: the tenant namespace for every combo's shared cache.
    tenant: crate::tenant::Tenant,
    // ADR 0090: one campaign key shared by every sweep combo.
    experiment: Option<String>,
    // EX-runrec: why each combo's run was launched (`--intent`).
    intent: crate::run_ledger::Intent,
) -> Result<()> {
    // Fail on a bad recipe name before composing anything.
    lookup_recipe(reg, name)?;
    let dir = config_dir.ok_or_else(|| anyhow!("--config-dir is required in config/sweep mode"))?;
    let cfg_name =
        config_name.ok_or_else(|| anyhow!("--config-name is required in config/sweep mode"))?;
    // Args subtree key (default = recipe name). When the config nests the
    // Args under it, overrides must be dotted paths into that subtree.
    let key = config_key.unwrap_or_else(|| name.to_string());

    let entries = crate::config::expand_and_fingerprint(&dir, &cfg_name, set, sweep)
        .map_err(|e| anyhow!("config compose/expand: {e}"))?;
    if entries.is_empty() {
        return Err(anyhow!("sweep expanded to 0 combos"));
    }
    if let Some(first) = entries.first() {
        warn_overrides_outside_args(&first.config.json, &key, set, sweep);
    }
    // Two combos that hand the recipe the same args are one run, launched
    // twice under different labels: an override did not reach the args.
    let projected: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| project_args(e.config.json.clone(), &key))
        .collect();
    if let Some((i, j)) = first_duplicate(&projected) {
        return Err(anyhow!(
            "sweep combos {:?} and {:?} give the recipe identical args, so an override \
             does not reach them; when the config nests the args under '{key}:', \
             address them as '{key}.<field>=…'",
            entries[i].overrides,
            entries[j].overrides
        ));
    }
    let total = entries.len();
    eprintln!("sweep: {total} combo(s) for recipe '{name}'");

    if dry_run {
        eprintln!("args subtree key: '{key}'");
        let def = reg
            .find(name)
            .ok_or_else(|| anyhow!("recipe '{name}' not in catalog (see `blut recipe list`)"))?;
        let mut invalid = 0usize;
        for (i, e) in entries.iter().enumerate() {
            let verdict = match check_sweep_combo(
                def,
                project_args(e.config.json.clone(), &key),
                &tenant,
                launch_target,
            ) {
                Ok(()) => "ok".to_string(),
                Err(error) => {
                    invalid += 1;
                    format!("INVALID: {error}")
                }
            };
            eprintln!(
                "[{i}] fp={} skip={} overrides={:?} {verdict}",
                e.fingerprint.to_hex(),
                e.cache_skip,
                e.overrides,
            );
        }
        // A dry run that lists combos without compiling them reported a sweep
        // as fine when every combo would fail at launch (e.g. a misspelled
        // `--sweep` key). It now compiles each, as the single-run dry run does.
        if invalid > 0 {
            return Err(anyhow!(
                "{invalid} of {total} sweep combo(s) would fail to compile; nothing was run"
            ));
        }
        return Ok(());
    }

    let (mut ran, mut skipped, mut failed) = (0usize, 0usize, 0usize);
    for (i, entry) in entries.into_iter().enumerate() {
        let fp = entry.fingerprint;
        if entry.cache_skip {
            eprintln!(
                "[{}/{total}] skip — already complete (fp={})",
                i + 1,
                fp.to_hex()
            );
            skipped += 1;
            continue;
        }
        eprintln!("[{}/{total}] run (fp={})", i + 1, fp.to_hex());
        let args = project_args(entry.config.json, &key);
        match run_one_recipe(
            reg,
            name,
            args,
            Some(fp),
            shared_cache,
            launch_target,
            None,
            no_cache,
            sync_io,
            tenant.clone(),
            experiment.clone(),
            intent,
        )
        .await
        {
            Ok(_job_id) => ran += 1,
            Err(e) => {
                eprintln!("[{}/{total}] FAILED: {e}", i + 1);
                failed += 1;
            }
        }
    }
    eprintln!("sweep done — ran {ran}, skipped {skipped}, failed {failed}");
    if failed > 0 {
        return Err(anyhow!("{failed}/{total} sweep combo(s) failed"));
    }
    Ok(())
}

/// Project the recipe's flat Args out of a composed config: when the config
/// nests them under `key` (the recipe name by default) as an object, return
/// that subtree — so `--set`/`--sweep` dotted paths `<key>.field=v` reach the
/// Args. Otherwise (a flat config with no such subtree) return the whole config
/// as-is; it feeds the Args directly and dot-less overrides reach it.
/// Resolve and compile one sweep combo's args without running anything (the
/// check `recipe run --dry-run` applies to a single invocation).
fn check_sweep_combo(
    def: &crate::recipes::recipe::RecipeDef,
    args: serde_json::Value,
    tenant: &crate::tenant::Tenant,
    launch_target: crate::config::launcher::LaunchTarget,
) -> Result<()> {
    let args = crate::registry_args::resolve_recipe_args(args, tenant, launch_target)
        .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    (def.compile_fn)(args)
        .map(|_| ())
        .map_err(|e| anyhow!("{e}"))
}

pub(super) fn project_args(mut config: serde_json::Value, key: &str) -> serde_json::Value {
    if let serde_json::Value::Object(map) = &mut config
        && let Some(sub) = map.get_mut(key)
        && sub.is_object()
    {
        return sub.take();
    }
    config
}

/// The first pair of equal values, by index.
fn first_duplicate(values: &[serde_json::Value]) -> Option<(usize, usize)> {
    for (i, a) in values.iter().enumerate() {
        if let Some(offset) = values[i + 1..].iter().position(|b| b == a) {
            return Some((i, i + 1 + offset));
        }
    }
    None
}

/// Warn about a dot-less `key=val` override when the composed config nests the
/// recipe's Args under `subtree_key`: the override sets a top-level value the
/// recipe never reads. (On a flat config, dot-less keys are value overrides
/// and reach the Args directly.)
pub(super) fn warn_overrides_outside_args(
    composed: &serde_json::Value,
    subtree_key: &str,
    set: &[String],
    sweep: &[String],
) {
    if !composed.get(subtree_key).is_some_and(|v| v.is_object()) {
        return;
    }
    for (flag, items) in [("--set", set), ("--sweep", sweep)] {
        for it in items {
            let key = it.split_once('=').map_or(it.as_str(), |(k, _)| k);
            let key = key.trim_start_matches(['+', '~']);
            if !key.contains('.') && key != subtree_key && composed.get(key).is_some() {
                eprintln!(
                    "warning: {flag} '{it}' sets top-level '{key}', but the recipe args are \
                     read from the '{subtree_key}:' subtree; use '{subtree_key}.{key}=…'."
                );
            }
        }
    }
}

#[cfg(test)]
mod experiment_label_tests {
    use super::experiment_label;

    /// `recipe declare registry://plan@prod --run` defaulted the experiment to
    /// the URI and failed with "invalid experiment name" after creating the job.
    #[test]
    fn a_launch_name_always_yields_a_valid_experiment_label() {
        assert_eq!(experiment_label("e2e_train"), "e2e_train");
        assert_eq!(
            experiment_label("registry://plan@prod"),
            "registry___plan_prod"
        );
        assert_eq!(experiment_label("../x"), "_x");
        assert_eq!(experiment_label(""), "plan");
        for name in ["registry://plan@prod", "a b", "-x", ".hidden", "é"] {
            assert!(
                crate::experiment_registry::is_safe_experiment_name(&experiment_label(name)),
                "{name:?}"
            );
        }
    }
}

#[cfg(test)]
mod launch_refusal_tests {
    use super::{JobState, terminal_for_error};
    use crate::framework::{PlanError, StageError};

    #[test]
    fn a_cancelled_plan_is_recorded_as_cancelled() {
        assert_eq!(terminal_for_error(&PlanError::Cancelled).1, "cancelled");
        let stage = PlanError::StageFailed {
            idx: 1,
            stage: "s".into(),
            source: StageError::Cancelled,
        };
        assert_eq!(terminal_for_error(&stage).0, JobState::Cancelled);
        let failed = PlanError::StageFailed {
            idx: 1,
            stage: "s".into(),
            source: StageError::BadInput("x".into()),
        };
        assert_eq!(terminal_for_error(&failed), (JobState::Failed, "failed"));
    }

    /// A launch refused by the scheduler lock used to leave a `failed` job
    /// directory behind in `blut jobs`.
    // The env lock must span the awaited launch: the launch reads these vars.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_launch_refused_by_the_scheduler_lock_leaves_no_job() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let keys = [
            "LAMU_TRAIN_JOBS_DIR",
            "LAMU_TRAIN_DATA_DIR",
            "XDG_DATA_HOME",
            "BLUT_BROKER_CONFIG",
            "BLUT_ADMISSION_DIR",
        ];
        let prev: Vec<_> = keys.iter().map(|k| (*k, std::env::var_os(k))).collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs"));
            std::env::set_var("LAMU_TRAIN_DATA_DIR", td.path().join("data"));
            std::env::set_var("XDG_DATA_HOME", td.path().join("xdg"));
            std::env::set_var("BLUT_BROKER_CONFIG", td.path().join("absent-broker.toml"));
            std::env::set_var("BLUT_ADMISSION_DIR", td.path().join("admission"));
        }
        let held = crate::scheduler_lock::acquire_exclusive(
            "test-holder",
            crate::scheduler_lock::LockKind::Training,
        );
        let plan = crate::framework::plan::CompiledPlan::from_components(
            "refused".into(),
            serde_json::json!({}),
            vec![],
        )
        .0;
        let result = super::launch_compiled_plan(
            &crate::framework::Catalog::new(),
            "refused",
            plan,
            None,
            None,
            false,
            crate::config::launcher::LaunchTarget::Local,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            None,
            crate::cli::launch_options::LaunchOptions::default(),
        )
        .await;
        let jobs = crate::jobs::list_jobs();
        drop(held);
        unsafe {
            for (k, v) in prev {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        let err = result
            .expect_err("the held lock must refuse the launch")
            .to_string();
        assert!(err.contains("acquire_exclusive"), "{err}");
        assert!(
            jobs.unwrap().is_empty(),
            "a refused launch must not create a job"
        );
    }
}

#[cfg(test)]
mod pointer_launch_identity_tests {
    struct EnvRestore(Vec<(&'static str, Option<std::ffi::OsString>)>);
    impl Drop for EnvRestore {
        fn drop(&mut self) {
            for (key, value) in self.0.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is held for this guard's whole life.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    /// A pointer launch (`recipe declare registry://plan@prod --run`) runs
    /// under the recipe `registry://plan@prod`. An SLA rule could not name
    /// that recipe (its URI failed rule validation), and `lineage reindex`
    /// rebuilt the run under the published spec's name, so a rule scoped to
    /// the pointer could never select the run, before or after a reindex.
    // The env lock must span the awaited launch: the launch reads these vars.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn an_sla_rule_selects_a_pointer_launch_before_and_after_reindex() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let vars: [(&'static str, std::path::PathBuf); 8] = [
            ("LAMU_TRAIN_JOBS_DIR", td.path().join("jobs")),
            ("LAMU_TRAIN_DATA_DIR", td.path().join("data")),
            ("XDG_DATA_HOME", td.path().join("xdg-data")),
            ("XDG_CACHE_HOME", td.path().join("xdg-cache")),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", std::path::PathBuf::new()),
            ("BLUT_BROKER_CONFIG", td.path().join("absent-broker.toml")),
            ("BLUT_ADMISSION_DIR", td.path().join("admission")),
        ];
        let _env = EnvRestore(
            vars.iter()
                .map(|(key, value)| {
                    let previous = std::env::var_os(key);
                    // SAFETY: TEST_ENV_LOCK serializes env mutation.
                    unsafe { std::env::set_var(key, value) };
                    (*key, previous)
                })
                .collect(),
        );

        let reg = super::super::toy_plan::registry();
        let spec = super::super::toy_plan::spec("nightly-spec");
        let plan = spec.compile(&reg).unwrap();
        let uri = "registry://plan@prod";
        let job_id = super::launch_compiled_plan(
            &reg,
            uri,
            plan,
            None,
            None,
            false,
            crate::config::launcher::LaunchTarget::Local,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            Some("plan.prod".into()),
            crate::cli::launch_options::LaunchOptions::default(),
        )
        .await
        .expect("the pointer launch runs");

        let recorded = || {
            crate::lineage_db::LineageDb::open()
                .unwrap()
                .all_runs()
                .unwrap()
                .into_iter()
                .find(|run| run.job_id == job_id)
                .expect("the run is indexed")
        };
        let rules_path = td.path().join("sla.toml");
        std::fs::write(
            &rules_path,
            "[[rule]]\nname = \"prod-runtime\"\nrecipe = \"registry://plan@prod\"\n\
             max_runtime_secs = 60\n\n\
             [[rule]]\nname = \"spec-runtime\"\nrecipe = \"nightly-spec\"\n\
             max_runtime_secs = 60\n",
        )
        .unwrap();
        let rules = crate::sla::load_rules(&rules_path).expect("a pointer URI is a valid scope");
        // Judge the run as if it were still running long past the cap, so the
        // only question is whether a rule selects it.
        let breaches_for = |run: &crate::lineage_db::RunRow| {
            let mut observation = crate::sla::observation_from_run(run).unwrap();
            observation.ended_unix = None;
            let now = observation.started_unix + 3_600;
            crate::sla::evaluate(&rules, &[observation], now)
                .into_iter()
                .map(|breach| breach.rule)
                .collect::<Vec<_>>()
        };

        let live = recorded();
        assert_eq!(live.recipe, uri);
        assert_eq!(breaches_for(&live), vec!["prod-runtime".to_string()]);
        let job_dir = crate::paths::job_dir(&job_id).unwrap();
        assert_eq!(
            crate::framework::PlanGraph::read_from(&job_dir)
                .expect("plan.json")
                .name,
            uri,
            "the graph a reindex reads must name what the run is recorded under"
        );

        // A deleted index is rebuilt from the job dirs: the run keeps its
        // recipe, so the rule still selects it.
        std::fs::remove_file(td.path().join("data").join("lineage.db")).unwrap();
        super::super::lineage::run_lineage_reindex().unwrap();
        let rebuilt = recorded();
        assert_eq!(rebuilt.recipe, uri);
        assert_eq!(breaches_for(&rebuilt), vec!["prod-runtime".to_string()]);
    }
}

#[cfg(test)]
mod sweep_projection_tests {
    use super::project_args;
    use serde_json::json;

    #[test]
    fn projects_named_subtree() {
        // Args nested under the recipe name → that subtree is the Args.
        let cfg = json!({"lamquant_snn": {"epochs": 2, "preset": "fast"}, "other": 9});
        let args = project_args(cfg, "lamquant_snn");
        assert_eq!(args, json!({"epochs": 2, "preset": "fast"}));
    }

    #[test]
    fn flat_config_passes_through() {
        // No subtree under the key → whole config feeds Args verbatim.
        let cfg = json!({"epochs": 1, "labels_dir": "/x"});
        let args = project_args(cfg.clone(), "lamquant_snn");
        assert_eq!(args, cfg);
    }

    #[test]
    fn non_object_subtree_is_not_projected() {
        // A scalar under the key is not a subtree → fall back to whole config.
        let cfg = json!({"lamquant_snn": 5, "epochs": 1});
        let args = project_args(cfg.clone(), "lamquant_snn");
        assert_eq!(args, cfg);
    }
}

#[cfg(test)]
mod recipe_run_flag_tests {
    //! INC D (S4): the `--no-cache` / `--force` flag on `recipe run` parses,
    //! defaults to false (so the no-flag path is byte-identical to before), and
    //! `--force` is an accepted alias.
    use super::{Cli, Command, RecipeCommand};
    use clap::Parser;

    fn no_cache_of(argv: &[&str]) -> bool {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Run { no_cache, .. },
            }) => no_cache,
            other => panic!("expected recipe run, got {other:?}"),
        }
    }

    fn sync_io_of(argv: &[&str]) -> bool {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Run { sync_io, .. },
            }) => sync_io,
            other => panic!("expected recipe run, got {other:?}"),
        }
    }

    #[test]
    fn no_cache_defaults_false() {
        assert!(!no_cache_of(&["blut", "recipe", "run", "demo"]));
    }

    #[test]
    fn no_cache_flag_sets_true() {
        assert!(no_cache_of(&[
            "blut",
            "recipe",
            "run",
            "demo",
            "--no-cache"
        ]));
    }

    #[test]
    fn force_alias_sets_true() {
        assert!(no_cache_of(&["blut", "recipe", "run", "demo", "--force"]));
    }

    #[test]
    fn sync_io_is_explicit_and_defaults_false() {
        assert!(!sync_io_of(&["blut", "recipe", "run", "demo"]));
        assert!(sync_io_of(&["blut", "recipe", "run", "demo", "--sync-io"]));
    }
}

#[cfg(test)]
mod recipe_declare_flag_tests {
    //! INC G (C3): `recipe declare --run` parses (the launch flag), defaults to
    //! render-only (`run=false`), and carries `--shared-cache` / `--no-cache`.
    use super::{Cli, Command, RecipeCommand};
    use clap::Parser;

    fn declare_of(argv: &[&str]) -> (Option<std::path::PathBuf>, bool, bool, bool, bool) {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd:
                    RecipeCommand::Declare {
                        file,
                        args: _,
                        run,
                        shared_cache,
                        no_cache,
                        sync_io,
                        tenant: _,
                        experiment: _,
                        launcher: _,
                        mesh: _,
                        json: _,
                    },
            }) => (file, run, shared_cache, no_cache, sync_io),
            other => panic!("expected recipe declare, got {other:?}"),
        }
    }

    #[test]
    fn declare_defaults_to_render_only() {
        let (file, run, sc, nc, sync_io) = declare_of(&["blut", "recipe", "declare", "r.toml"]);
        assert!(file.is_some());
        assert!(!run, "no --run ⇒ render only (no execution)");
        assert!(!sc);
        assert!(!nc);
        assert!(!sync_io);
    }

    #[test]
    fn declare_run_flag_launches() {
        let (_f, run, _sc, _nc, _sync_io) =
            declare_of(&["blut", "recipe", "declare", "r.toml", "--run"]);
        assert!(run);
    }

    #[test]
    fn declare_run_carries_cache_flags() {
        let (_f, run, sc, nc, sync_io) = declare_of(&[
            "blut",
            "recipe",
            "declare",
            "r.toml",
            "--run",
            "--shared-cache",
            "--force",
            "--sync-io",
        ]);
        assert!(run && sc && nc, "--force aliases --no-cache");
        assert!(sync_io);
    }

    #[test]
    fn declare_args_flag_parses() {
        match Cli::try_parse_from([
            "blut",
            "recipe",
            "declare",
            "r.star",
            "--args",
            r#"{"n":1}"#,
        ])
        .expect("parse")
        .command
        {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { args, .. },
            }) => assert_eq!(args, r#"{"n":1}"#),
            other => panic!("expected declare, got {other:?}"),
        }
    }

    #[test]
    fn declare_launcher_defaults_to_local_and_takes_k8s() {
        let launcher_of = |argv: &[&str]| match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Recipe {
                cmd: RecipeCommand::Declare { launcher, .. },
            }) => launcher,
            other => panic!("expected declare, got {other:?}"),
        };
        assert_eq!(
            launcher_of(&["blut", "recipe", "declare", "r.toml", "--run"]),
            "local"
        );
        assert_eq!(
            launcher_of(&[
                "blut",
                "recipe",
                "declare",
                "r.toml",
                "--run",
                "--launcher",
                "k8s"
            ]),
            "k8s"
        );
    }
}

#[cfg(test)]
mod k8s_refusal_tests {
    //! `--launcher k8s` must never fall back to running here. Every surface
    //! that cannot submit to a cluster refuses, naming the operator route.
    use super::*;

    #[test]
    fn the_local_launch_path_refuses_a_k8s_placement() {
        use crate::config::launcher::LaunchTarget;
        refuse_unplaced_local_launch("demo", LaunchTarget::Local).unwrap();
        let msg = refuse_unplaced_local_launch("demo", LaunchTarget::K8s)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("`recipe run`"), "{msg}");
        assert!(msg.contains("kubectl apply"), "{msg}");
        assert!(msg.contains("Nothing ran locally"), "{msg}");
    }

    /// `--launcher p2p` and `cloud` fell through to the local launcher the
    /// same way. The backstop refuses p2p whatever path reached it, and cloud
    /// unless the build has the feature and a queue is configured.
    #[test]
    fn the_local_launch_path_refuses_p2p_and_cloud_placements() {
        use crate::config::launcher::LaunchTarget;
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // SAFETY: serialized by TEST_ENV_LOCK.
        unsafe { std::env::remove_var(crate::config::launcher::CLOUD_QUEUE_ENV) };
        let cloud = if cfg!(feature = "cloud") {
            "BLUT_CLOUD_QUEUE"
        } else {
            "`cloud` feature"
        };
        for (target, names) in [
            (LaunchTarget::P2P, "--launcher p2p --p2p-seed"),
            (LaunchTarget::Cloud, cloud),
        ] {
            let msg = refuse_unplaced_local_launch("demo", target)
                .unwrap_err()
                .to_string();
            assert!(
                msg.contains(&format!(
                    "--launcher {} cannot place 'demo' on this path",
                    target.as_str()
                )),
                "{msg}"
            );
            assert!(msg.contains(names), "{msg}");
        }
    }
}

#[cfg(test)]
mod declare_dispatch_tests {
    //! `compile_declared_recipe` routes by extension and validates inputs
    //! (ADR 0078). These need no real stages — they exercise routing + the
    //! `--args` guards against an EMPTY registry (so a resolvable graph fails
    //! at stage lookup, which is the expected error).
    use super::{
        compile_declared_recipe, resolve_declarative_args_with, resolve_plan_spec_args_with,
    };
    use crate::framework::Catalog;

    fn compile(
        reg: &Catalog,
        path: &std::path::Path,
        args: &str,
    ) -> super::Result<(String, crate::framework::plan::CompiledPlan, usize)> {
        compile_declared_recipe(
            reg,
            path,
            args,
            &crate::tenant::Tenant::default(),
            crate::config::launcher::LaunchTarget::Local,
        )
    }

    fn write(dir: &std::path::Path, name: &str, body: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    // The Ok type holds a CompiledPlan (no Debug), so `unwrap_err` can't be
    // used — pull the error out by hand.
    fn expect_err(
        r: super::Result<(String, crate::framework::plan::CompiledPlan, usize)>,
    ) -> anyhow::Error {
        match r {
            Ok(_) => panic!("expected an Err, got Ok"),
            Err(e) => e,
        }
    }

    #[test]
    fn json_planspec_routes_and_resolves_against_registry() {
        let td = tempfile::tempdir().unwrap();
        let p = write(
            td.path(),
            "s.json",
            r#"{"name":"js","nodes":[{"stage":"nope"}],"edges":[]}"#,
        );
        // Routes to the .json arm, parses, then fails at unknown stage.
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        assert!(
            err.to_string().contains("nope"),
            "names the unknown stage: {err}"
        );
    }

    #[test]
    fn args_rejected_for_toml_and_json() {
        let td = tempfile::tempdir().unwrap();
        let toml = write(td.path(), "r.toml", "name=\"x\"\n[[stages]]\nstage=\"a\"\n");
        let json = write(td.path(), "r.json", r#"{"name":"x","nodes":[],"edges":[]}"#);
        for p in [toml, json] {
            let err = expect_err(compile(&Catalog::new(), &p, r#"{"n":1}"#));
            assert!(
                err.to_string().contains("--args is only for .star"),
                "{err}"
            );
        }
    }

    #[test]
    fn unsupported_extension_is_rejected() {
        let td = tempfile::tempdir().unwrap();
        let p = write(td.path(), "r.yaml", "nope");
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        assert!(
            err.to_string().contains("unsupported recipe extension"),
            "{err}"
        );
    }

    #[test]
    fn declarative_and_nested_planspec_args_are_resolved_before_compile() {
        let mut recipe = crate::recipes::declarative::DeclarativeRecipe::parse(
            "name='x'\n[[stages]]\nstage='a'\nargs={data='dataset://train@v1'}\n",
            "x.toml",
        )
        .unwrap();
        let mut resolve = |value: serde_json::Value| {
            Ok(replace_test_handle(
                value,
                "dataset://train@v1",
                "/verified/train.jsonl",
            ))
        };
        resolve_declarative_args_with(&mut recipe, &mut resolve).unwrap();
        assert_eq!(recipe.stages[0].args["data"], "/verified/train.jsonl");

        let mut spec: crate::framework::plan_spec::PlanSpec =
            serde_json::from_value(serde_json::json!({
                "name": "root",
                "nodes": [{"stage":"a", "args":{"model":"model://enc@staging"}}],
                "edges": [],
                "expansions": [{
                    "parent": 0,
                    "template": {
                        "name":"nested",
                        "nodes":[{"stage":"b", "args":{"data":"dataset://train@v1"}}],
                        "edges": []
                    }
                }]
            }))
            .unwrap();
        let mut resolve = |value: serde_json::Value| {
            let value = replace_test_handle(value, "model://enc@staging", "model-hash");
            Ok(replace_test_handle(
                value,
                "dataset://train@v1",
                "/verified/train.jsonl",
            ))
        };
        resolve_plan_spec_args_with(&mut spec, &mut resolve).unwrap();
        assert_eq!(spec.nodes[0].args["model"], "model-hash");
        assert_eq!(
            spec.expansions[0].template.nodes[0].args["data"],
            "/verified/train.jsonl"
        );
    }

    fn replace_test_handle(value: serde_json::Value, from: &str, to: &str) -> serde_json::Value {
        match value {
            serde_json::Value::String(value) if value == from => to.into(),
            serde_json::Value::Array(values) => values
                .into_iter()
                .map(|value| replace_test_handle(value, from, to))
                .collect::<Vec<_>>()
                .into(),
            serde_json::Value::Object(values) => values
                .into_iter()
                .map(|(key, value)| (key, replace_test_handle(value, from, to)))
                .collect::<serde_json::Map<_, _>>()
                .into(),
            value => value,
        }
    }

    #[test]
    fn empty_args_variants_do_not_trip_the_toml_guard() {
        // `{ }`, `{}\n`, and `null` are all "no args" — they must NOT be
        // mistaken for real args on a .toml recipe (semantic, not string, cmp).
        let td = tempfile::tempdir().unwrap();
        let toml = write(td.path(), "r.toml", "name=\"x\"\n[[stages]]\nstage=\"a\"\n");
        for a in ["{ }", "{}\n", "null"] {
            let err = expect_err(compile(&Catalog::new(), &toml, a));
            // Reaches stage resolution (unknown stage 'a'), NOT the --args guard.
            assert!(
                !err.to_string().contains("--args is only for"),
                "empty args `{a}` wrongly tripped the guard: {err}"
            );
        }
    }

    #[test]
    fn star_route_reports_missing_evaluator_clearly() {
        // `.star` is evaluated OUT OF PROCESS by `blut-dsl` (ADR 0078). When
        // that binary can't be found, the error must be actionable (name the
        // binary + the .json escape hatch), not a raw ENOENT. Point
        // BLUT_DSL_BIN at a path that certainly doesn't exist. (This engine
        // test binary no longer links starlark, so there is no pre-main thread
        // and this scoped env set is sound; TEST_ENV_LOCK serializes it.)
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let p = write(td.path(), "r.star", "def build(args):\n    add(\"x\")\n");
        let prev = std::env::var("BLUT_DSL_BIN").ok();
        unsafe {
            std::env::set_var("BLUT_DSL_BIN", td.path().join("no-such-blut-dsl"));
        }
        let err = expect_err(compile(&Catalog::new(), &p, "{}"));
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BLUT_DSL_BIN", v),
                None => std::env::remove_var("BLUT_DSL_BIN"),
            }
        }
        let msg = err.to_string();
        assert!(
            msg.contains("blut-dsl") && msg.contains(".json"),
            "actionable evaluator-missing error: {msg}"
        );
    }
}

#[cfg(test)]
mod dry_run_footprint_tests {
    use crate::framework::plan::CompiledPlan;
    use crate::framework::{Resource, Stage, StageContext, StageDyn, StageError};
    use std::sync::Arc;

    const MIB: u64 = 1024 * 1024;

    struct Declares256Mib;

    #[async_trait::async_trait]
    impl Stage for Declares256Mib {
        const NAME: &'static str = "declares_256_mib";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = ();
        type Output = ();
        type Args = serde_json::Value;

        fn resource_envelope(
            &self,
            _args: &serde_json::Value,
        ) -> blut_types::envelope::ResourceEnvelope {
            blut_types::envelope::ResourceEnvelope {
                ram_bytes: 256 * MIB,
                ..Default::default()
            }
        }

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &serde_json::Value,
        ) -> Result<(), StageError> {
            Ok(())
        }
    }

    /// E2E follow-up: the dry run showed "≈ 2.0G" for a stage declaring a
    /// 256 MiB envelope; the launch bills 256 MiB.
    #[test]
    fn a_dry_run_reports_the_declared_envelope_not_the_floor() {
        let stage: Arc<dyn StageDyn> = Arc::new(Declares256Mib);
        let plan = CompiledPlan::from_erased_chain(
            "small",
            serde_json::json!({}),
            vec![(stage, serde_json::json!({}))],
        )
        .unwrap();
        let (footprint, line) = super::dry_run_footprint("small", &plan).unwrap();
        assert_eq!(footprint.ram_bytes, 256 * MIB);
        assert!(line.contains("≈ 256.00 MiB"), "{line}");
        assert!(line.contains("stage 'declares_256_mib'"), "{line}");

        // An undeclared plan is billed the floor, and the line says so.
        let empty = CompiledPlan::from_components("empty".into(), serde_json::json!({}), vec![]).0;
        let (footprint, line) = super::dry_run_footprint("empty", &empty).unwrap();
        assert_eq!(footprint.ram_bytes, 2 * 1024 * MIB);
        assert!(
            line.contains("≈ 2.00 GiB (the compatibility floor"),
            "{line}"
        );
    }
}

#[cfg(test)]
mod sweep_dry_run_tests {
    use super::check_sweep_combo;
    use crate::recipes::recipe::{RecipeCategory, RecipeDef};

    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct SweepArgs {
        #[serde(default)]
        steps: u32,
    }

    static DEF: RecipeDef = RecipeDef {
        name: "sweep_dry",
        description: "d",
        backend_id: "b",
        category: RecipeCategory::User,
        input_kinds: &[],
        output_kind: "k",
        schedule: None,
        args_schema_fn: crate::recipes::recipe::schema_of::<SweepArgs>,
        compile_fn: |raw| {
            crate::recipes::recipe::validate_args_against_schema(
                "sweep_dry",
                &crate::recipes::recipe::schema_of::<SweepArgs>(),
                &raw,
            )?;
            Ok(crate::framework::plan::CompiledPlan::from_components(
                "sweep_dry".into(),
                raw,
                vec![],
            )
            .0)
        },
    };

    /// `--sweep seed=1,2` over a flat config ran two identical combos (the
    /// dot-less key never reached a value), and over a nested config it still
    /// sets a key the recipe never reads. The first now varies the args; the
    /// second is caught before anything runs.
    #[test]
    fn a_sweep_axis_must_reach_the_recipe_args() {
        let flat = tempfile::tempdir().unwrap();
        std::fs::write(flat.path().join("config.yaml"), "steps: 0\n").unwrap();
        let sweep = ["steps=1,2".to_string()];
        let entries = crate::config::expand_and_fingerprint(
            flat.path().to_str().unwrap(),
            "config",
            &[],
            &sweep,
        )
        .unwrap();
        let args: Vec<_> = entries
            .iter()
            .map(|e| super::project_args(e.config.json.clone(), "sweep_dry"))
            .collect();
        assert_eq!(args[0]["steps"], 1);
        assert_eq!(args[1]["steps"], 2);
        assert_eq!(super::first_duplicate(&args), None);

        let nested = tempfile::tempdir().unwrap();
        std::fs::write(
            nested.path().join("config.yaml"),
            "steps: 0\nsweep_dry:\n  steps: 0\n",
        )
        .unwrap();
        let entries = crate::config::expand_and_fingerprint(
            nested.path().to_str().unwrap(),
            "config",
            &[],
            &sweep,
        )
        .unwrap();
        let args: Vec<_> = entries
            .iter()
            .map(|e| super::project_args(e.config.json.clone(), "sweep_dry"))
            .collect();
        assert_eq!(super::first_duplicate(&args), Some((0, 1)));
    }

    /// `--sweep count.stpes=1,2 --dry-run` listed both combos as fine; the
    /// real run then failed every one.
    #[test]
    fn a_dry_run_combo_is_compiled_not_just_listed() {
        let tenant = crate::tenant::Tenant::default();
        let local = crate::config::launcher::LaunchTarget::Local;
        assert!(check_sweep_combo(&DEF, serde_json::json!({"steps": 2}), &tenant, local).is_ok());
        let err = check_sweep_combo(&DEF, serde_json::json!({"stpes": 2}), &tenant, local)
            .expect_err("a misspelled key must fail the dry run");
        assert!(err.to_string().contains("stpes"), "{err}");
    }
}

#[cfg(test)]
mod remote_cache_tests {
    use super::{open_remote_cache, redact_store_location};
    use crate::framework::ContentHash;
    use crate::framework::object_store::ObjectKey;

    #[test]
    fn a_directory_opens_a_filesystem_tier_under_the_prefix() {
        let td = tempfile::tempdir().unwrap();
        let store = open_remote_cache(td.path().to_str().unwrap(), "cache").unwrap();
        let key = ObjectKey::Chunk(ContentHash::of_bytes(b"remote tier"));
        store.put(key, b"remote tier").unwrap();
        assert!(store.contains(key).unwrap());
        assert!(
            td.path().join("cache").is_dir(),
            "objects live under the prefix, not the root"
        );
    }

    #[cfg(not(feature = "s3"))]
    #[test]
    fn a_url_without_the_s3_feature_is_refused_by_name() {
        let err =
            open_remote_cache("s3://bucket/runs", "cache").expect_err("a URL needs the s3 feature");
        assert!(err.to_string().contains("s3"), "{err}");
    }

    #[cfg(feature = "s3")]
    #[test]
    fn an_s3_url_with_credentials_in_it_is_refused() {
        let err = open_remote_cache("s3://key:secret@bucket/runs", "cache")
            .expect_err("credentials in the URL must be refused");
        assert!(!err.to_string().contains("secret"), "{err}");
    }

    #[test]
    fn the_logged_location_keeps_only_scheme_and_bucket() {
        assert_eq!(redact_store_location("s3://bucket/runs/a"), "s3://bucket/…");
        assert_eq!(
            redact_store_location("s3://user:pw@bucket/x"),
            "s3://bucket/…"
        );
        assert_eq!(redact_store_location("/var/cache"), "/var/cache");
    }
}

#[cfg(test)]
mod trial_launch_tests {
    use super::super::launch_options::LaunchOptions;
    use super::with_trial_class;
    use blut_types::admission::QueueClass;

    /// The class of a trial never comes from the terminal it was started on.
    #[test]
    fn a_trial_without_a_class_is_batch() {
        let class = |launch| with_trial_class(launch).class();
        assert_eq!(class(LaunchOptions::default()), Some(QueueClass::Batch));
        let asked = LaunchOptions::default().with_class(QueueClass::Ci);
        assert_eq!(class(asked), Some(QueueClass::Ci));
    }
}
