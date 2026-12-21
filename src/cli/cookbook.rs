// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cookbook …`: install, list, show, check and run cookbooks. Written by
//! package CF-catalog.
//!
//! `add`, `update`, `remove`, `list`, `show` and `check` without `--run` start
//! nothing from a cookbook's folder. `run`, `blut plan run` and `blut recipe
//! run <cookbook>.<recipe>` share [`launch_plan_text`]: lower the plan for a
//! launch, check the result, launch it with it as the resume spec. So the
//! `planspec.json` of the job holds only engine stages, and `blut plan resume`
//! needs neither `cookbooks.json` nor the folder.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use blut_types::cookbook::{ArgType, NodeDecl, node_ref};
use serde_json::{Map, Value};

use super::launch_options::{LaunchFlags, LaunchOptions};
use crate::cookbooks::argv::{Bindings, shell_line};
use crate::cookbooks::install::{self, ManifestCookbook, short_id};
use crate::framework::Catalog;
use crate::framework::cookbook::ResolvedStage;
use crate::framework::plan_spec::PlanSpec;

/// Arguments of `blut cookbook`.
#[derive(clap::Args, Debug)]
pub(crate) struct CookbookArgs {
    #[command(subcommand)]
    cmd: CookbookCommand,
}

#[derive(clap::Subcommand, Debug)]
enum CookbookCommand {
    /// Install the cookbook in a folder by pinning a copy. Nothing in it runs.
    Add {
        /// The folder with the `blut-cookbook.toml`.
        dir: PathBuf,
        /// The interpreter its Python nodes run with, in place of `[env]
        /// python`: a path in the folder, an absolute path, or a program on PATH.
        #[arg(long)]
        python: Option<String>,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Pin the folder a cookbook was added from again, showing what changed.
    Update {
        /// The cookbook.
        name: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Remove an installed cookbook. Its pinned copy stays, for the jobs that
    /// ran it.
    Remove {
        /// The cookbook.
        name: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
    },
    /// List the installed cookbooks and those compiled in.
    List {
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show a cookbook or a node (`<cookbook>.<node>`).
    Show {
        /// A cookbook or a node.
        id: String,
        /// Print the node's plain shell command, to run it without BLUT.
        #[arg(long)]
        shell: bool,
        /// Print the cookbook or node as JSON.
        #[arg(long, conflicts_with = "shell")]
        json: bool,
    },
    /// Check that a cookbook works without BLUT. Exits 1 on any error.
    Check {
        /// The folder with the `blut-cookbook.toml`.
        dir: PathBuf,
        /// Also run each node that has samples, as a plain shell command with
        /// no BLUT variable, and require its outputs.
        #[arg(long)]
        run: bool,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Launch one node of an installed cookbook.
    Run {
        /// The node, `<cookbook>.<node>`.
        id: String,
        /// Bind an input to a file: `--in data=train.csv` (repeatable).
        #[arg(long = "in", value_name = "INPUT=PATH")]
        inputs: Vec<String>,
        /// Set an argument: `--set shrink=0.2` (repeatable).
        #[arg(long = "set", value_name = "ARG=VALUE")]
        set: Vec<String>,
        /// Check and lower the plan, then stop: nothing runs.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Run the node even when its result is cached.
        #[arg(long = "no-cache", default_value_t = false)]
        no_cache: bool,
        /// The tenant that owns the job.
        #[arg(long, default_value = "default")]
        tenant: String,
        /// Print the job id and its final state as JSON, on the last line of
        /// stdout. Not with `--dry-run`.
        #[arg(long)]
        json: bool,
    },
}

pub(crate) async fn run(reg: &Catalog, args: CookbookArgs) -> Result<()> {
    match args.cmd {
        CookbookCommand::Add { dir, python, json } => {
            let compiled: Vec<&str> = reg.compiled_cookbook_names().collect();
            let added = install::add(&dir, python, &compiled)?;
            let nodes: Vec<&str> = added.manifest.nodes.iter().map(|n| n.id.as_str()).collect();
            let mut what = nodes.join(", ");
            for recipe in &added.recipes {
                what.push_str(&format!(", recipe {recipe}"));
            }
            if json {
                return super::json_out::emit(
                    "blut.cookbook-add-result/v1",
                    serde_json::json!({
                        "name": added.entry.name,
                        "code": added.entry.code,
                        "nodes": nodes,
                        "recipes": added.recipes,
                    }),
                );
            }
            println!(
                "pinned {} {}: {what}   (nothing was run)",
                added.entry.name,
                short_id(&added.entry.code)
            );
            Ok(())
        }
        CookbookCommand::Update { name, json } => {
            let updated = install::update(&name)?;
            if json {
                return super::json_out::emit(
                    "blut.cookbook-update-result/v1",
                    serde_json::json!({
                        "name": name,
                        "code": updated.new.code,
                        "previous_code": updated.old.code,
                        "changed": updated.old.code != updated.new.code,
                        "changes": updated.changes.iter().map(ToString::to_string).collect::<Vec<_>>(),
                    }),
                );
            }
            if updated.old.code == updated.new.code {
                println!(
                    "{name} {} is unchanged   (nothing was run)",
                    short_id(&updated.new.code)
                );
                return Ok(());
            }
            for change in &updated.changes {
                println!("  {change}");
            }
            if updated.changes.is_empty() {
                println!("  files changed; no node, argument or kind did");
            }
            println!(
                "pinned {name} {} (was {})   (nothing was run)",
                short_id(&updated.new.code),
                short_id(&updated.old.code)
            );
            Ok(())
        }
        CookbookCommand::Remove { name, json } => {
            let removed = install::remove(&name)?;
            if json {
                return super::json_out::emit(
                    "blut.cookbook-remove-result/v1",
                    serde_json::json!({ "name": name, "code": removed.code }),
                );
            }
            println!(
                "removed {name}; its pinned copy {} stays for the jobs that ran it",
                short_id(&removed.code)
            );
            Ok(())
        }
        CookbookCommand::List { json } => list(reg, json),
        CookbookCommand::Show { id, shell, json } if json => {
            debug_assert!(!shell, "clap refuses --json with --shell");
            show_json(reg, &id)
        }
        CookbookCommand::Show { id, shell, .. } => show(reg, &id, shell),
        CookbookCommand::Check { dir, run, json } => {
            let report = crate::cookbooks::check::check(&dir, run).await;
            if json {
                super::json_out::emit("blut.cookbook-check/v1", &report)?;
            } else {
                for f in &report.findings {
                    println!("{:<5} {:<12} {}", f.level, f.subject, f.message);
                }
            }
            if report.failed() {
                let errors = report
                    .findings
                    .iter()
                    .filter(|f| f.level == "error")
                    .count();
                return Err(super::exit::CliExit::new(
                    1,
                    format!("cookbook check: {errors} error(s) in {}", dir.display()),
                ));
            }
            Ok(())
        }
        CookbookCommand::Run {
            id,
            inputs,
            set,
            dry_run,
            no_cache,
            tenant,
            json,
        } => {
            let launched = run_node(reg, &id, &inputs, &set, dry_run, no_cache, tenant, json).await;
            super::json_out::finish(json, launched)
        }
    }
}

/// `blut cookbook run`: `Some(job)` when it ran one.
#[allow(clippy::too_many_arguments)]
async fn run_node(
    reg: &Catalog,
    id: &str,
    inputs: &[String],
    set: &[String],
    dry_run: bool,
    no_cache: bool,
    tenant: String,
    json: bool,
) -> Result<Option<String>> {
    let (cookbook, node) = manifest_node(reg, id)?;
    let qualified = node_ref(cookbook.name(), &node.id);
    let mut bound = BTreeMap::new();
    for pair in inputs {
        let (port, path) = pair
            .split_once('=')
            .ok_or_else(|| anyhow!("--in {pair}: write INPUT=PATH"))?;
        bound.insert(port.to_string(), path.to_string());
    }
    let mut values = Map::new();
    for pair in set {
        let (name, text) = pair
            .split_once('=')
            .ok_or_else(|| anyhow!("--set {pair}: write ARG=VALUE"))?;
        values.insert(name.to_string(), set_value(node, name, text));
    }
    let spec = crate::cookbooks::lower::one_node_plan(&qualified, values, &bound);
    launch_plan_text(
        reg,
        serde_json::to_string(&spec)?,
        SpecLaunch {
            shared_cache: false,
            no_cache,
            sync_io: false,
            tenant,
            dry_run,
            launch: LaunchFlags::default(),
            intent: crate::run_ledger::Intent::Probe,
            json,
        },
    )
    .await
}

/// A `--set` value: text for a `str` argument, else JSON when it parses.
fn set_value(node: &NodeDecl, name: &str, text: &str) -> Value {
    match node.args.get(name).map(|a| a.ty) {
        Some(ArgType::Str) => Value::String(text.to_string()),
        _ => serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string())),
    }
}

/// The node `id` names, which must be a node of an installed cookbook.
fn manifest_node<'a>(reg: &'a Catalog, id: &str) -> Result<(&'a ManifestCookbook, &'a NodeDecl)> {
    match reg.resolve_stage(id) {
        Ok(ResolvedStage::Manifest { cookbook, node }) => Ok((cookbook, node)),
        Ok(other) => bail!(
            "{} is a stage compiled into this binary, not a cookbook node; run it in a plan \
             with `blut plan run`",
            other.qualified_id()
        ),
        Err(error) => Err(anyhow!(
            "{}",
            error.describe("node", || format!(
                "no installed cookbook has a node '{id}' (see `blut cookbook list`)"
            ))
        )),
    }
}

// ── the launch path ─────────────────────────────────────────────────

/// How a plan is launched: `blut plan run`'s options.
pub(crate) struct SpecLaunch {
    pub(crate) shared_cache: bool,
    pub(crate) no_cache: bool,
    pub(crate) sync_io: bool,
    pub(crate) tenant: String,
    pub(crate) dry_run: bool,
    pub(crate) launch: LaunchFlags,
    pub(crate) intent: crate::run_ledger::Intent,
    /// `--json`: the command prints a run result, so the human line about
    /// the launch goes to stderr, and a dry run is refused.
    pub(crate) json: bool,
}

/// Launch the PlanSpec `text`: lower its cookbook nodes for a launch (for a
/// check, under `--dry-run`, so nothing runs), check the result with the gate
/// `plan check` uses, and launch what was checked with it as the resume spec.
/// `blut plan run`, `blut recipe run <cookbook>.<recipe>` and `blut cookbook
/// run` all come here.
///
/// The launch future is large; it is boxed so the callers' futures (and the
/// stack of a `block_on` that polls them) stay as small as before.
///
/// Returns the job it ran, or `None` for a dry run.
pub(crate) async fn launch_plan_text(
    reg: &Catalog,
    text: String,
    o: SpecLaunch,
) -> Result<Option<String>> {
    Box::pin(launch_plan_text_inner(reg, text, o)).await
}

async fn launch_plan_text_inner(
    reg: &Catalog,
    text: String,
    o: SpecLaunch,
) -> Result<Option<String>> {
    if o.json && o.dry_run {
        return Err(super::json_out::refuse("`--dry-run`"));
    }
    let launch = LaunchOptions::from_flags(&o.launch)?;
    let text = match serde_json::from_str::<PlanSpec>(&text) {
        Ok(spec) if crate::cookbooks::lower::has_cookbook_nodes(&spec, reg) => {
            let lowered = if o.dry_run {
                crate::cookbooks::lower::lower_for_check(&spec, reg)
            } else {
                crate::cookbooks::lower::lower_for_launch(&spec, reg)
            }
            .with_context(|| format!("plan spec '{}'", spec.name))?;
            serde_json::to_string(&lowered)?
        }
        // A plan without cookbook nodes, or one that does not parse (the
        // check below says why), is checked as it was written.
        _ => text,
    };
    // The SAME gate `check` and `publish` use. A plan that typechecks
    // for review and then fails a different check at launch would make
    // the pre-flight verb worthless.
    let accepted = super::plan_check::check(reg, &text).map_err(|e| anyhow!("{e}"))?;
    // Parse the tenant before any job directory exists — the same
    // fail-fast ADR 0096 discipline `recipe run` applies.
    let tenant = crate::tenant::Tenant::parse(&o.tenant)
        .ok_or_else(|| anyhow!("invalid --tenant '{}'", o.tenant))?;
    // M2.1, as `recipe run` does it: fail on a tenant the active quota
    // policy does not know BEFORE compiling. Admission fails inside the
    // launcher anyway, but by then the caller has waited for a
    // compilation whose result is about to be discarded.
    crate::config::tenants::TenantQuotaPolicy::load()?
        .fraction_for(&tenant)
        .map_err(|e| anyhow!("{e}"))?;
    if o.dry_run {
        // `--dry-run` means nothing runs. `recipe run` records that its
        // own dry-run once fell through and executed every stage before
        // producing a value; this returns before the launcher exists.
        println!(
            "would launch {}  ({} node(s), fingerprint {})  — nothing was run",
            accepted.spec.name,
            accepted.spec.nodes.len(),
            accepted.fingerprint
        );
        return Ok(None);
    }
    // A `plan run` records its run (D10).
    let run_facts = crate::run_record::surface_facts(reg, &accepted.spec.name, o.intent);
    let launch = launch
        .with_resume_spec(accepted.spec.clone())
        .with_run_facts(run_facts)
        .resolve()?;
    let job_id = super::recipe::launch_compiled_plan(
        reg,
        &accepted.spec.name,
        // The plan the typecheck produced — not a second compilation of
        // the same spec. What was checked is what runs.
        accepted.plan,
        // No RecipeMarker: nothing here came from a registry recipe, so
        // `plan resume` has no oracle to re-compile from. Claiming one
        // would make resume re-run a DIFFERENT graph.
        None,
        None,
        o.shared_cache,
        crate::config::launcher::LaunchTarget::Local,
        None,
        o.no_cache,
        o.sync_io,
        tenant,
        None,
        launch,
    )
    .await
    .map_err(super::exit::plan_exit)?;
    let launched = format!(
        "launched {job_id}  (plan {}, fingerprint {})",
        accepted.spec.name, accepted.fingerprint
    );
    if o.json {
        eprintln!("{launched}");
    } else {
        println!("{launched}");
    }
    Ok(Some(job_id))
}

/// The recipe `name` names when it is `<cookbook>.<recipe>` of an installed
/// cookbook. `None` for any other name.
pub(super) fn manifest_recipe(reg: &Catalog, name: &str) -> Result<Option<PlanSpec>> {
    let Some((cookbook, stem)) = name.rsplit_once('.') else {
        return Ok(None);
    };
    if let Some(m) = reg.manifest(cookbook) {
        return m.recipe(stem).map(Some);
    }
    if let Some((_, reason)) = reg.broken_manifests().iter().find(|(b, _)| b == cookbook) {
        bail!(
            "recipe {name} belongs to installed cookbook {cookbook}, which could not be loaded: \
             {reason}. Run `blut cookbook update {cookbook}` or `blut cookbook remove {cookbook}`"
        );
    }
    Ok(None)
}

/// The recipes of installed cookbooks, as `(id, cookbook)`.
pub(super) fn manifest_recipes(reg: &Catalog) -> Vec<(String, &ManifestCookbook)> {
    let mut out: Vec<(String, &ManifestCookbook)> = reg
        .manifests()
        .iter()
        .flat_map(|m| m.recipes.iter().map(move |r| (node_ref(m.name(), r), m)))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

// ── list and show ───────────────────────────────────────────────────

fn list(reg: &Catalog, json: bool) -> Result<()> {
    let mut compiled: Vec<&'static str> = reg.compiled_cookbook_names().collect();
    compiled.sort();
    compiled.dedup();
    if json {
        let mut rows: Vec<Value> = reg
            .manifests()
            .iter()
            .map(|m| {
                serde_json::json!({
                    "name": m.name(),
                    "compiled_in": false,
                    "code": m.entry.code,
                    "source": m.entry.source,
                    "installed_at": m.entry.installed_at,
                    "nodes": m.manifest.nodes.iter().map(|n| n.id.clone()).collect::<Vec<_>>(),
                    "recipes": m.recipes,
                })
            })
            .collect();
        for (name, reason) in reg.broken_manifests() {
            rows.push(serde_json::json!({"name": name, "compiled_in": false, "error": reason}));
        }
        for name in &compiled {
            rows.push(serde_json::json!({
                "name": name,
                "compiled_in": true,
                "stages": reg.compiled_stage_names(name),
            }));
        }
        return super::json_out::emit_list("blut.cookbooks/v1", "cookbooks", &rows);
    }
    for m in reg.manifests() {
        let nodes: Vec<&str> = m.manifest.nodes.iter().map(|n| n.id.as_str()).collect();
        let mut what = nodes.join(", ");
        if !m.recipes.is_empty() {
            what.push_str(&format!("; recipes {}", m.recipes.join(", ")));
        }
        println!(
            "{:<20} {:<12}  {what}   ({})",
            m.name(),
            short_id(&m.entry.code),
            m.entry.source
        );
    }
    for (name, reason) in reg.broken_manifests() {
        println!("{name:<20} {:<12}  cannot be loaded: {reason}", "broken");
    }
    for name in &compiled {
        let stages = reg.compiled_stage_names(name);
        println!(
            "{name:<20} {:<12}  {} stage(s)",
            "compiled in",
            stages.len()
        );
    }
    Ok(())
}

fn show(reg: &Catalog, id: &str, shell: bool) -> Result<()> {
    if let Some(m) = reg.manifest(id) {
        if shell {
            bail!("--shell takes a node: `blut cookbook show {id}.<node> --shell`");
        }
        println!("cookbook    : {}", m.name());
        if let Some(about) = &m.manifest.about {
            println!("about       : {about}");
        }
        if let Some(version) = &m.manifest.version {
            println!("version     : {version}");
        }
        println!("pinned      : {}", m.entry.code);
        println!("added from  : {}", m.entry.source);
        if let Some(python) = &m.entry.python {
            println!("python      : {python}");
        }
        for node in &m.manifest.nodes {
            println!(
                "node        : {}  {}",
                node_ref(m.name(), &node.id),
                node.about.as_deref().unwrap_or("")
            );
        }
        for recipe in &m.recipes {
            println!("recipe      : {}", node_ref(m.name(), recipe));
        }
        return Ok(());
    }
    if reg.compiled_cookbook_names().any(|c| c == id) {
        if shell {
            bail!("{id} is compiled in; its stages have no shell command");
        }
        println!("cookbook    : {id}  (compiled in)");
        for stage in reg.compiled_stage_names(id) {
            println!("stage       : {stage}");
        }
        return Ok(());
    }
    let (cookbook, node) = manifest_node(reg, id)?;
    if shell {
        println!("{}", shell_command(cookbook, node)?);
        return Ok(());
    }
    println!("node        : {}", node_ref(cookbook.name(), &node.id));
    if let Some(about) = &node.about {
        println!("about       : {about}");
    }
    if let Some(call) = &node.call {
        println!("call        : {call}");
    } else {
        println!("run         : {}", shell_line(&node.run));
    }
    for (name, arg) in &node.args {
        let default = arg
            .default
            .as_ref()
            .map(|d| format!(" = {d}"))
            .unwrap_or_else(|| " (required)".to_string());
        println!(
            "arg         : {name}: {}{default}",
            crate::cookbooks::argv::type_name(arg.ty)
        );
    }
    for (name, input) in &node.inputs {
        println!("in          : {name}: {}", input.kind);
    }
    for (name, output) in &node.outputs {
        println!("out         : {name}: {}", output.kind);
    }
    if let Some(needs) = &node.needs {
        println!("needs       : {needs}");
    }
    println!(
        "args schema :\n{}",
        serde_json::to_string_pretty(&crate::cookbooks::schema::args_schema(&node.args))?
    );
    Ok(())
}

/// `cookbook show --json`: schema `blut.cookbook/v1`, with `kind`
/// `cookbook` (installed or compiled in) or `node`.
fn show_json(reg: &Catalog, id: &str) -> Result<()> {
    let body = if let Some(m) = reg.manifest(id) {
        serde_json::json!({
            "kind": "cookbook",
            "name": m.name(),
            "compiled_in": false,
            "about": m.manifest.about,
            "version": m.manifest.version,
            "code": m.entry.code,
            "source": m.entry.source,
            "python": m.entry.python,
            "nodes": m.manifest.nodes.iter().map(|n| node_ref(m.name(), &n.id)).collect::<Vec<_>>(),
            "recipes": m.recipes.iter().map(|r| node_ref(m.name(), r)).collect::<Vec<_>>(),
        })
    } else if reg.compiled_cookbook_names().any(|c| c == id) {
        serde_json::json!({
            "kind": "cookbook",
            "name": id,
            "compiled_in": true,
            "stages": reg.compiled_stage_names(id),
        })
    } else {
        let (cookbook, node) = manifest_node(reg, id)?;
        serde_json::json!({
            "kind": "node",
            "name": node_ref(cookbook.name(), &node.id),
            "node": node,
            "args_schema": crate::cookbooks::schema::args_schema(&node.args),
        })
    };
    super::json_out::emit("blut.cookbook/v1", super::json_out::without_nulls(body))
}

/// The plain shell command that runs `node` from the folder its cookbook was
/// added from: `cd <folder> &&`, `PYTHONPATH=src` for a Python project with a
/// `src` folder (it may not be installed), then the command line. Required
/// arguments without a default take their `smoke` value.
fn shell_command(m: &ManifestCookbook, node: &NodeDecl) -> Result<String> {
    let folder = PathBuf::from(&m.entry.source);
    let mut args = Map::new();
    for (name, arg) in &node.args {
        if arg.default.is_none() {
            let value = node.smoke.get(name).cloned().with_context(|| {
                format!("argument '{name}' has no default and no smoke value to show")
            })?;
            args.insert(name.clone(), value);
        }
    }
    let inputs: BTreeMap<String, PathBuf> = node
        .inputs
        .iter()
        .map(|(name, input)| {
            let path = input.sample.clone().unwrap_or_else(|| format!("<{name}>"));
            (name.clone(), PathBuf::from(path))
        })
        .collect();
    let out = Path::new("out");
    let outputs: BTreeMap<String, PathBuf> = node
        .outputs
        .iter()
        .map(|(name, decl)| (name.clone(), out.join(decl.path.as_deref().unwrap_or(name))))
        .collect();
    let python = m.python_for(node).map(PathBuf::from);
    let bindings = Bindings::new(&args, &node.args, &folder, out)
        .with_inputs(&inputs)
        .with_outputs(&outputs)
        .with_python(python.as_deref());
    let argv = crate::cookbooks::argv::render(&node.run, node.call.as_deref(), &bindings)?;
    let mut line = format!(
        "cd {} && ",
        shell_line(&[folder.to_string_lossy().into_owned()])
    );
    if python.is_some() && folder.join("src").is_dir() {
        line.push_str("PYTHONPATH=src ");
    }
    line.push_str(&shell_line(&argv));
    Ok(line)
}
