// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut recipe` — catalog list/show, declare, run, sweep + plan launch.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

mod compile;
mod launch;
mod remote_cache;
mod sweep;
#[cfg(test)]
mod tests;
mod ticket;

pub(in crate::cli) use compile::*;
pub(in crate::cli) use launch::*;
pub(in crate::cli) use remote_cache::*;
pub(in crate::cli) use sweep::*;
use ticket::*;
pub(crate) use ticket::{PreflightLaunchError, launch_preflight_plan, launch_trial_plan};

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
        /// Refuse the launch, before any job exists, unless its custody is
        /// Open (exit 77).
        #[arg(long)]
        require_open: bool,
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
            require_open,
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
                        launch: super::launch_options::LaunchFlags {
                            require_open,
                            ..Default::default()
                        },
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
                        require_open,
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
                        require_open,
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

/// Write a starting job's records: first its custody record
/// (`custody.json`, its inputs, the tenant marker, the index rows:
/// docs/EXPORT_BOUNDARY.md §4.1), then experiment, launch provenance, the
/// resume marker (registry recipes only — a declared plan has no recipe to
/// re-compile on resume), `trial.json` when the run facts name a trial (any
/// role, never a preflight), `state = running`, and last the run ledger's
/// `RunStarted` when the launch is a run ([`crate::run_record::start_run`],
/// which takes the custody record's receipt).
///
/// `run` says what the launch knows about its run. The arguments its config
/// fingerprint is taken over, and its datasets, come from `marker` when there
/// is one.
fn persist_launch_records(
    job_id: &str,
    job_dir: &std::path::Path,
    tenant: &crate::tenant::Tenant,
    custody: &crate::custody::gate::JudgedLaunch,
    experiment: &str,
    marker: Option<RecipeMarker>,
    run: crate::run_record::LaunchFacts<'_>,
) -> Result<()> {
    let receipt = custody
        .record()
        .with_context(|| format!("record the custody of {job_id}"))?;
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
    crate::run_record::start_run(&receipt, tenant, &run)
        .with_context(|| format!("record the start of {job_id} in the run ledger"))?;
    Ok(())
}
