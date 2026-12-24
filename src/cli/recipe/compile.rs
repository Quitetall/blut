// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resolve one recipe's arguments and compile it to a plan: registry
//! recipes, `.json` plan specs, declarative files and `.star` plans.

use super::*;

/// Run ONE recipe invocation end-to-end: compile → job dir → admission gate →
/// scheduler lock → execute → Done/Failed. Extracted from the `recipe run`
/// handler so the sweep runner can call it per combo. `sweep_fp` ties a combo
/// to the sweep-completion index: on success it records the final output so a
/// re-run can skip this combo (best-effort — recording never fails the run).
#[allow(clippy::too_many_arguments)]
pub(in crate::cli) async fn run_one_recipe(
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
    // `--require-open`: refuse the launch unless its custody is Open.
    require_open: bool,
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
        require_open,
    )
    .await
    .map(|(job_id, _, _)| job_id)
}

/// Partition entry point: resolve registry handles exactly once, bind the
/// typed partition key to every compiled node, and return the exact resolved
/// args that the executor persisted for lineage indexing.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // retained as the single-cell convenience entry point
pub(in crate::cli) async fn run_one_partitioned_recipe(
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

pub(in crate::cli) struct PreparedPartitionedRecipeLaunch {
    launch: PreparedRecipeLaunch,
    persisted_args: serde_json::Value,
    input_fingerprint: String,
}

impl PreparedPartitionedRecipeLaunch {
    pub(in crate::cli) fn footprint_gib(&self) -> u32 {
        self.launch.footprint_gib()
    }

    #[cfg(test)]
    pub(in crate::cli) fn selected_training_io_profile(
        &self,
    ) -> Option<&crate::framework::TrainingIoProfile> {
        self.launch.selected_training_io_profile()
    }

    pub(in crate::cli) async fn execute(self) -> Result<(String, serde_json::Value, String)> {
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
pub(in crate::cli) fn prepare_one_partitioned_recipe(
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
pub(super) async fn run_one_recipe_resolved(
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
    require_open: bool,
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
            .with_require_open(require_open)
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
pub(in crate::cli) fn compile_declared_recipe(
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
pub(super) fn compile_star_recipe(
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
pub(super) fn resolve_plan_spec_registry_args(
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

pub(super) fn resolve_plan_spec_args_with(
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

pub(super) fn resolve_declarative_registry_args(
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

pub(super) fn resolve_declarative_args_with(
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
pub(super) fn blut_dsl_binary() -> std::path::PathBuf {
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
