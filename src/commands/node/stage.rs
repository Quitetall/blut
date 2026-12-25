// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The stages `node` and `node_gpu`: run one node of a cookbook or a script
//! from its pinned [`NodeArgs`] (docs/EXPERIMENTS.md, D16).
//!
//! Each attempt works in `<stage dir>`:
//!
//! 1. A placeholder id (`unfrozen:`, written only by `plan check`'s lowering)
//!    is refused: such a plan is launched with `blut plan run`.
//! 2. `work/` is a fresh copy of the code snapshot. Declared data is linked
//!    into it at its own relative path, after its digest is checked; data
//!    outside the project is only checked, because the program opens it where
//!    it is. A scoring node also gets the scoring helper
//!    (`work/.blut/blut_score.py`, `{helper}`) and the model's code
//!    (`model_code/`, `{model_code}`).
//! 3. A real run compares the environment with its snapshot first: a changed
//!    package stops a training node before its program starts, and is a
//!    warning for a scoring node; a new package is a warning.
//! 4. `out/` starts empty; it is `{out}` and `$BLUT_OUT_DIR`. Inputs are
//!    files checked against their digest, or an output of a node this one
//!    runs after.
//! 5. The command line comes from [`cookbooks::argv`](crate::cookbooks::argv),
//!    and the process is started by the function that starts a command node's
//!    process: one way to start a process, one environment, one log layout.
//! 6. A process the kernel killed for memory (`usage.json`) is
//!    [`StageError::OutOfMemory`].
//! 7. Outputs declared with `from` are moved into `out/`. Every declared
//!    output must then exist and not be empty, and no link may point out of
//!    `out/`.
//! 8. `out/blut-node.json` describes the directory; `work/`, `model_code/`
//!    and the smoke run's `watch/` are removed. The output is a
//!    [`NodeOutput`].
//!
//! The program's environment is that of a command node (clean, with `PATH`,
//! `HOME`, `USER`, `LANG`, `TMPDIR` and the `env_pass` variables), plus: the
//! interpreter's `bin` first on `PATH` and `VIRTUAL_ENV`; `PYTHONPATH` = the
//! node's import folders inside the copy; `PYTHONDONTWRITEBYTECODE=1` and
//! `PYTHONUNBUFFERED=1` when it has an environment; `BLUT_OUT_DIR`,
//! `BLUT_SEED` and, in a smoke run, `BLUT_SMOKE=1`. These win over an
//! `env_pass` variable of the same name. The engine's run variables and the
//! GPU grant are set last. The CPU stage sets `CUDA_VISIBLE_DEVICES` to the
//! empty string, so a node with no GPU lease sees no GPU.
//!
//! A smoke run of a Python node also gets [`WATCH_OPENS`] as the
//! `sitecustomize` of a folder first on `PYTHONPATH`, and `BLUT_OPENS` =
//! `<stage dir>/opens`: the preflight reads which files the program opened.
//! A real run never gets it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use async_trait::async_trait;
use blut_types::cookbook::{
    ArgDecl, ArgType, COOKBOOK_FILE, DataPin, ENV_OUT_DIR, ENV_SMOKE, NODE_GPU_STAGE,
    NODE_OUTPUT_FILE, NODE_STAGE, NodeArgs, NodeInput, NodeOutputEntry, NodeOutputFile,
    SCRIPT_COOKBOOK_PREFIX, node_ref, parse_node_ref,
};
use blut_types::semantics::StageSemantics;
use serde_json::Value;

use super::output::{NODE_OUTPUT_KIND, NodeOutput, join_inside, primary_name};
use crate::commands::spec::CommandSpec;
use crate::commands::stage::{CommandExited, run_command};
use crate::framework::artifact::ContentHash;
use crate::framework::error::StageError;
use crate::framework::execution::DataClassification;
use crate::framework::invocation_identity::NodeCacheExtras;
use crate::framework::resource::Resource;
use crate::framework::stage::{Stage, StageContext, StageExecutionBoundary, StagePlacement};
use crate::framework::upstream::Upstream;

/// The `sitecustomize.py` of a smoke run (stdlib only, Apache-2.0).
pub const WATCH_OPENS: &str = include_str!("watch_opens.py");
/// The variable that names the smoke run's list of opened files.
pub const ENV_OPENS: &str = "BLUT_OPENS";
/// The list of files a smoke run opened, NUL-separated, in the stage
/// directory.
pub const OPENS_FILE: &str = "opens";
/// The trial's seed, for a program that reads it from its environment.
pub const ENV_SEED: &str = "BLUT_SEED";

/// The variables this stage sets on the program after its `env_pass`
/// (`commands::stage::ENGINE_ENV` and the run facts come after these):
/// the launch judge reads a reference to one in a node's `run` as
/// unjudgeable (`custody::env`, docs/EXPORT_BOUNDARY.md §3.2).
pub(crate) const NODE_ENV: &[&str] = &[
    "PATH",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONUNBUFFERED",
    ENV_OPENS,
    ENV_OUT_DIR,
    ENV_SEED,
    ENV_SMOKE,
    "CUDA_VISIBLE_DEVICES",
];
/// Where the scoring helper is written, inside the copy.
pub const HELPER_PATH: &str = ".blut/blut_score.py";
/// What `plan check`'s lowering puts where an id would be.
pub const PLACEHOLDER_PREFIX: &str = "unfrozen:";

/// Runs a node (stage `node`).
pub struct NodeStage;

/// Runs a node holding GPU devices (stage `node_gpu`).
pub struct NodeGpuStage;

/// The text of the scoring helper whose SHA-256 is the argument, if this
/// build holds it. A parameter, so a test can bring its own helper.
pub(crate) type HelperSource = fn(&str) -> Option<&'static str>;

#[async_trait]
impl Stage for NodeStage {
    const NAME: &'static str = NODE_STAGE;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    const RESOLVES_CACHE_EXTRAS: bool = true;
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::Subprocess;

    type Input = Upstream;
    type Output = NodeOutput;
    type Args = NodeArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Upstream,
        args: &NodeArgs,
    ) -> Result<NodeOutput, StageError> {
        run_node(
            ctx,
            &input,
            args,
            Self::NAME,
            false,
            crate::exp::script_suite::helper_source,
        )
        .await
    }

    fn node_label(&self, args: &NodeArgs) -> Option<String> {
        Some(label(args))
    }

    /// A training run: neither a smoke run nor a scoring node.
    fn checkpoint_slot(&self, args: &NodeArgs) -> bool {
        wants_checkpoint(args)
    }

    /// The digests of the `env_pass` values.
    fn cache_extras(&self, args: &NodeArgs) -> NodeCacheExtras {
        extras(args)
    }

    /// Never a smoke run.
    fn cacheable(&self, args: &NodeArgs) -> bool {
        args.smoke.is_none()
    }

    fn placement(&self, args: &NodeArgs) -> StagePlacement {
        placement(args)
    }
}

#[async_trait]
impl Stage for NodeGpuStage {
    const NAME: &'static str = NODE_GPU_STAGE;
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu, Resource::Cpu];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    const RESOLVES_CACHE_EXTRAS: bool = true;
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::Subprocess;

    type Input = Upstream;
    type Output = NodeOutput;
    type Args = NodeArgs;

    async fn run(
        &self,
        ctx: &StageContext,
        input: Upstream,
        args: &NodeArgs,
    ) -> Result<NodeOutput, StageError> {
        run_node(
            ctx,
            &input,
            args,
            Self::NAME,
            true,
            crate::exp::script_suite::helper_source,
        )
        .await
    }

    /// `gpus` whole devices (at least one). VRAM is a need and not part of
    /// the node's config, so none is asked for here.
    fn gpu_request(&self, args: &NodeArgs) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: args.gpus.max(1),
            min_vram_mib: 0,
            exclusive: true,
        }
    }

    fn node_label(&self, args: &NodeArgs) -> Option<String> {
        Some(label(args))
    }

    /// As [`NodeStage`].
    fn checkpoint_slot(&self, args: &NodeArgs) -> bool {
        wants_checkpoint(args)
    }

    /// As [`NodeStage`].
    fn cache_extras(&self, args: &NodeArgs) -> NodeCacheExtras {
        extras(args)
    }

    /// As [`NodeStage`].
    fn cacheable(&self, args: &NodeArgs) -> bool {
        args.smoke.is_none()
    }

    fn placement(&self, args: &NodeArgs) -> StagePlacement {
        placement(args)
    }
}

/// The node's id, and ` (preflight)` for a smoke run, so a short run never
/// enters the duration history of real ones (the history keys on the label).
fn label(args: &NodeArgs) -> String {
    if args.smoke.is_some() {
        format!("{} (preflight)", args.id)
    } else {
        args.id.clone()
    }
}

/// A training run gets a checkpoint slot (CONTRACT.md §8). A smoke run and a
/// scoring node do not: neither is worth resuming. The executor gives a slot
/// only to a stage that asks here; `CommandSpec::checkpoint` alone would do
/// nothing.
fn wants_checkpoint(args: &NodeArgs) -> bool {
    args.smoke.is_none() && args.model.is_none()
}

/// The digests of the `env_pass` values, as a command node keys them. Values
/// never leave the function.
fn extras(args: &NodeArgs) -> NodeCacheExtras {
    let probe = CommandSpec::from_argv(args.id.clone(), vec![args.id.clone()], "/")
        .with_env_pass(args.env_pass.clone());
    let mut extras = crate::commands::cache::cache_extras(&probe);
    // The probe is not the node: key on the node's own args.
    extras.key_args = None;
    extras
}

/// Restricted data: under `--launcher p2p` and `launch = auto` the node stays
/// on the submitting machine, and an explicit `launch = ssh` is refused
/// (`LocalOnly` would not do: placement checks only for `Restricted`). Its code
/// and data snapshots exist on this machine only. The cloud launcher sends
/// every stage whatever it declares; there the copy fails with "code snapshot
/// … is not on this machine", never with a wrong result.
fn placement(_args: &NodeArgs) -> StagePlacement {
    StagePlacement::remote(DataClassification::Restricted)
}

/// Run one attempt of `args` (see the module docs).
pub(crate) async fn run_node(
    ctx: &StageContext,
    input: &Upstream,
    args: &NodeArgs,
    stage_name: &'static str,
    gpu: bool,
    helper: HelperSource,
) -> Result<NodeOutput, StageError> {
    refuse_placeholders(args).map_err(StageError::BadInput)?;
    let members = resolve_members(input, args).map_err(StageError::BadInput)?;
    let prepared = {
        let stage_dir = ctx.stage_dir.clone();
        let tenant = ctx.tenant.to_string();
        let owned = args.clone();
        tokio::task::spawn_blocking(move || {
            prepare(&stage_dir, &tenant, &owned, &members, gpu, helper)
        })
        .await
        .map_err(|e| StageError::Backend(anyhow!("prepare node {}: {e}", args.id)))??
    };
    for warning in &prepared.warnings {
        tracing::warn!("node {}: {warning}", args.id);
    }
    // The values blut itself fills in are judged before the command starts
    // (docs/EXPORT_BOUNDARY.md §4.2, G12): the node's args never held them,
    // so no launch or node gate did.
    if !prepared.defaults.is_empty() {
        judge_defaults(ctx, args, stage_name, &prepared.defaults).await?;
    }

    let ran = run_command(ctx, &prepared.spec, stage_name, gpu).await;
    if !matches!(ran, Err(StageError::Cancelled | StageError::BadInput(_))) {
        let log_dir = ctx.job_dir.join(format!(
            "logs/{}-{stage_name}/attempt-{}",
            ctx.node_idx, ctx.attempt
        ));
        if let Some(detail) = killed_for_memory(&log_dir, &args.id) {
            return Err(StageError::OutOfMemory { detail });
        }
    }
    ran?;

    let args = args.clone();
    tokio::task::spawn_blocking(move || finish(&prepared, &args))
        .await
        .map_err(|e| StageError::Backend(anyhow!("finish a node: {e}")))?
}

/// Every id that `plan check`'s lowering may leave as a placeholder.
fn refuse_placeholders(args: &NodeArgs) -> Result<(), String> {
    let mut ids: Vec<&str> = vec![args.code.as_str()];
    ids.extend(args.env.as_deref());
    ids.extend(args.model.as_ref().map(|m| m.code.as_str()));
    ids.extend(args.data.iter().map(|pin| pin.sha256.as_str()));
    for input in args.inputs.values() {
        if let NodeInput::Path { sha256, .. } = input {
            ids.push(sha256);
        }
    }
    match ids.iter().find(|id| id.starts_with(PLACEHOLDER_PREFIX)) {
        Some(id) => Err(format!(
            "node {} was prepared for `plan check` only ({id}) and cannot run; launch this with \
             `blut plan run`",
            args.id
        )),
        None => Ok(()),
    }
}

/// The outputs of the nodes this one runs after that its inputs use, decoded
/// once, by edge index. Only a [`NodeOutput`] can be wired to a node's input.
fn resolve_members(input: &Upstream, args: &NodeArgs) -> Result<BTreeMap<u32, NodeOutput>, String> {
    let mut out = BTreeMap::new();
    for (name, wired) in &args.inputs {
        let NodeInput::Member { index, .. } = wired else {
            continue;
        };
        if out.contains_key(index) {
            continue;
        }
        let member = input.members.get(*index as usize).ok_or_else(|| {
            format!(
                "input '{name}' of {} comes from upstream node {index}, but the node has {} \
                 upstream node(s)",
                args.id,
                input.members.len()
            )
        })?;
        if member.kind != NODE_OUTPUT_KIND {
            return Err(format!(
                "input '{name}' of {} comes from an output of kind '{}', which is not a node's \
                 output ({NODE_OUTPUT_KIND})",
                args.id, member.kind
            ));
        }
        let decoded: NodeOutput = member
            .clone()
            .into_typed()
            .map_err(|e| format!("input '{name}' of {}: {e}", args.id))?;
        out.insert(*index, decoded);
    }
    Ok(out)
}

/// Everything a run needs, made before the process starts.
struct Prepared {
    spec: CommandSpec,
    stage_dir: PathBuf,
    work: PathBuf,
    out: PathBuf,
    /// Where each output goes.
    outputs: BTreeMap<String, PathBuf>,
    /// The files of the code snapshot, by relative path.
    snapshot_files: BTreeSet<String>,
    /// Relative paths of the data linked into the copy.
    linked: Vec<String>,
    warnings: Vec<String>,
    /// The declared defaults `{args}` gives the arguments the node's args
    /// leave out (G12): from the code snapshot's manifest or an arm's
    /// recorded declaration, neither of which the launch judged.
    defaults: serde_json::Map<String, Value>,
}

fn bad(e: anyhow::Error) -> StageError {
    StageError::BadInput(format!("{e:#}"))
}

/// Steps 2 to 5 of the module docs.
fn prepare(
    stage_dir: &Path,
    tenant: &str,
    args: &NodeArgs,
    members: &BTreeMap<u32, NodeOutput>,
    gpu: bool,
    helper: HelperSource,
) -> Result<Prepared, StageError> {
    let mut warnings = Vec::new();
    let work = stage_dir.join("work");
    let out = stage_dir.join("out");
    let watch = stage_dir.join("watch");
    let model_code = stage_dir.join("model_code");
    for dir in [&work, &out, &watch, &model_code] {
        remove_dir(dir).map_err(bad)?;
    }

    // 2. The copy, its data, the helper and the model's code.
    let (snapshot, _) = crate::snapshot::code::open(&args.code)
        .with_context(|| {
            format!(
                "node {}: code snapshot {} is not on this machine",
                args.id, args.code
            )
        })
        .map_err(bad)?;
    crate::snapshot::code::materialize(&args.code, &work)
        .with_context(|| format!("node {}: copy code snapshot {}", args.id, args.code))
        .map_err(bad)?;
    let linked = link_data(&args.data, &work, &args.id, tenant).map_err(bad)?;
    let mut extra: BTreeMap<String, PathBuf> = BTreeMap::new();
    if let Some(sha) = &args.helper {
        let Some(source) = helper(sha) else {
            return Err(StageError::BadInput(format!(
                "node {} needs the scoring helper {sha}, which this BLUT build does not hold: \
                 another build made this plan. Make the plan again with this build",
                args.id
            )));
        };
        let path = work.join(HELPER_PATH);
        write_new(&path, source.as_bytes()).map_err(bad)?;
        extra.insert("helper".to_string(), path);
    }
    if let Some(model) = &args.model {
        crate::snapshot::code::materialize(&model.code, &model_code)
            .with_context(|| {
                format!(
                    "node {}: copy the model's code snapshot {}",
                    args.id, model.code
                )
            })
            .map_err(bad)?;
        extra.insert("model_code".to_string(), model_code.clone());
    }

    // 3. The environment.
    let python = match &args.env {
        Some(env) => Some(
            crate::snapshot::env::interpreter(env)
                .with_context(|| format!("node {}", args.id))
                .map_err(bad)?,
        ),
        None => None,
    };
    if let (Some(env), None) = (&args.env, &args.smoke) {
        let check = crate::snapshot::env::verify(env)
            .with_context(|| format!("node {}: compare environment {env}", args.id))
            .map_err(bad)?;
        if !check.changed.is_empty() {
            let list = check.changed.join(", ");
            if args.model.is_none() {
                return Err(StageError::BadInput(format!(
                    "node {}: the environment changed since this run was submitted ({list}). \
                     Put those packages back, or make a new arm so that the change is recorded",
                    args.id
                )));
            }
            warnings.push(format!(
                "the environment changed since the model was trained ({list}); it is scored \
                 with what is installed now"
            ));
        }
        if !check.added.is_empty() {
            warnings.push(format!(
                "packages were added to the environment since this run was submitted: {}",
                check.added.join(", ")
            ));
        }
    }

    // 4. The output directory and the inputs.
    std::fs::create_dir_all(&out)
        .with_context(|| format!("create {}", out.display()))
        .map_err(bad)?;
    let inputs = resolve_inputs(args, members).map_err(StageError::BadInput)?;
    let mut outputs = BTreeMap::new();
    for (name, decl) in &args.outputs {
        let rel = decl.path.as_deref().unwrap_or(name);
        let path = join_inside(&out, rel)
            .with_context(|| format!("node {}: output '{name}'", args.id))
            .map_err(bad)?;
        outputs.insert(name.clone(), path);
    }

    // 5. The command line and the environment.
    let decls = arg_decls(args, &work, tenant).map_err(StageError::BadInput)?;
    let defaults = filled_defaults(args, &decls);
    let bindings = crate::cookbooks::argv::Bindings::new(&args.args, &decls, &work, &out)
        .with_seed(args.seed)
        .with_inputs(&inputs)
        .with_outputs(&outputs)
        .with_python(python.as_deref())
        .with_extra(&extra);
    let argv = crate::cookbooks::argv::render(&args.run, args.call.as_deref(), &bindings)
        .map_err(|e| StageError::BadInput(format!("node {}: {e:#}", args.id)))?;

    let mut env: BTreeMap<String, String> = BTreeMap::new();
    if let Some(python) = &python
        && let Some(bin) = python.parent()
    {
        let mut path = vec![bin.to_path_buf()];
        if let Some(host) = std::env::var_os("PATH") {
            path.extend(std::env::split_paths(&host));
        }
        env.insert("PATH".into(), join_path_list(&path).map_err(bad)?);
        if let Some(venv) = bin.parent()
            && venv.join("pyvenv.cfg").is_file()
        {
            env.insert("VIRTUAL_ENV".into(), text(venv).map_err(bad)?);
        }
    }
    let mut pythonpath = Vec::new();
    if args.smoke.is_some() && args.env.is_some() {
        write_new(&watch.join("sitecustomize.py"), WATCH_OPENS.as_bytes()).map_err(bad)?;
        pythonpath.push(watch.clone());
        env.insert(
            ENV_OPENS.into(),
            text(&stage_dir.join(OPENS_FILE)).map_err(bad)?,
        );
    }
    for folder in &args.pythonpath {
        pythonpath.push(
            join_inside(&work, folder)
                .with_context(|| format!("node {}: import folder", args.id))
                .map_err(bad)?,
        );
    }
    if !pythonpath.is_empty() {
        env.insert(
            "PYTHONPATH".into(),
            join_path_list(&pythonpath).map_err(bad)?,
        );
    }
    if args.env.is_some() {
        env.insert("PYTHONDONTWRITEBYTECODE".into(), "1".into());
        env.insert("PYTHONUNBUFFERED".into(), "1".into());
    }
    env.insert(ENV_OUT_DIR.into(), text(&out).map_err(bad)?);
    if let Some(seed) = args.seed {
        env.insert(ENV_SEED.into(), seed.to_string());
    }
    if args.smoke.is_some() {
        env.insert(ENV_SMOKE.into(), "1".into());
    }
    if !gpu {
        // The command environment sets the variable for GPU nodes only;
        // without this a program with no GPU lease would still find the card.
        env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
    }
    debug_assert!(
        env.keys().all(|name| NODE_ENV.contains(&name.as_str())),
        "a node stage variable is not in NODE_ENV: {:?}",
        env.keys().collect::<Vec<_>>()
    );
    let spec = CommandSpec::from_argv(args.id.clone(), argv, work.clone())
        .with_env(env)
        .with_env_pass(args.env_pass.clone())
        .with_label(Some(label(args)))
        .with_checkpoint(wants_checkpoint(args));
    Ok(Prepared {
        spec,
        stage_dir: stage_dir.to_path_buf(),
        work,
        out,
        outputs,
        snapshot_files: snapshot.files.into_iter().map(|f| f.path).collect(),
        linked,
        warnings,
        defaults,
    })
}

/// Judge the declared defaults `defaults` node `args` is handed (G12). In
/// a recorded run one not Open tightens the job (§4.2). A stage another
/// host sent here under the class it was given (a cloud worker's, a
/// peer's) has no record here to tighten: one not Open by this host's
/// stores refuses it (§4.3), as its args would have been. A stage that runs
/// Restricted already sends nothing off this machine.
async fn judge_defaults(
    ctx: &StageContext,
    args: &NodeArgs,
    stage_name: &str,
    defaults: &serde_json::Map<String, Value>,
) -> Result<(), StageError> {
    let filled = serde_json::json!({ "args": defaults });
    if let Some(run) = ctx.custody.run() {
        run.gate_node(&args.id, &filled).map_err(|e| {
            StageError::Backend(anyhow!(
                "node {}: judge the defaults its declaration fills in: {e}",
                args.id
            ))
        })?;
        return Ok(());
    }
    if ctx.custody.class() == blut_types::trust::DataClass::Restricted {
        return Ok(());
    }
    let scope = crate::custody::JobScope {
        job_id: ctx
            .job_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        job_dir: ctx.job_dir.clone(),
    };
    let judge = crate::custody::gate::launch_judge();
    let tenant = ctx.tenant.clone();
    let stage = stage_name.to_string();
    let verdict = tokio::task::spawn_blocking(move || {
        crate::custody::gate::judge_remote_node(&*judge, &stage, &filled, &tenant, &scope)
    })
    .await
    .map_err(|e| StageError::Backend(anyhow!("judge node {}: {e}", args.id)))?;
    if verdict != crate::custody::Verdict::Open {
        return Err(StageError::BadInput(format!(
            "node {}: a default its declaration fills in is not Open by this host's stores \
             ({}), and restricted data never leaves the host that holds it",
            args.id,
            verdict.stderr_line(&args.id)
        )));
    }
    Ok(())
}

/// The declared defaults `{args}` fills in for `args`: each argument of
/// `decls` with a default that the node's args do not give (a `seed` the
/// node's seed takes is not one).
fn filled_defaults(
    args: &NodeArgs,
    decls: &BTreeMap<String, ArgDecl>,
) -> serde_json::Map<String, Value> {
    decls
        .iter()
        .filter(|(name, _)| !args.args.contains_key(name.as_str()))
        .filter(|(name, _)| !(name.as_str() == "seed" && args.seed.is_some()))
        .filter_map(|(name, decl)| Some((name.clone(), decl.default.clone()?)))
        .collect()
}

/// Link each relative data pin into the copy at its own path, and check
/// every pin's digest. Returns the linked relative paths.
fn link_data(pins: &[DataPin], work: &Path, id: &str, tenant: &str) -> anyhow::Result<Vec<String>> {
    let mut linked = Vec::new();
    let mut root: Option<PathBuf> = None;
    for pin in pins {
        if Path::new(&pin.path).is_absolute() {
            crate::snapshot::data::locate(Path::new("/"), pin)
                .with_context(|| format!("node {id}"))?;
            continue;
        }
        let root = match &root {
            Some(root) => root.clone(),
            None => {
                let found = project_root(id, tenant)?;
                root = Some(found.clone());
                found
            }
        };
        let full =
            crate::snapshot::data::locate(&root, pin).with_context(|| format!("node {id}"))?;
        let at = join_inside(work, &pin.path).with_context(|| format!("node {id}: data"))?;
        if std::fs::symlink_metadata(&at).is_ok() {
            bail!(
                "node {id}: data {} is also a file of the code snapshot; leave it out of the copy",
                pin.path
            );
        }
        if let Some(parent) = at.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        symlink(&full, &at)?;
        linked.push(pin.path.clone());
    }
    Ok(linked)
}

#[cfg(unix)]
fn symlink(target: &Path, at: &Path) -> anyhow::Result<()> {
    std::os::unix::fs::symlink(target, at)
        .with_context(|| format!("link {} to {}", at.display(), target.display()))
}

#[cfg(windows)]
fn symlink(target: &Path, at: &Path) -> anyhow::Result<()> {
    let made = if target.is_dir() {
        std::os::windows::fs::symlink_dir(target, at)
    } else {
        std::os::windows::fs::symlink_file(target, at)
    };
    made.with_context(|| {
        format!(
            "link {} to {} (Windows allows links only in developer mode or as an administrator)",
            at.display(),
            target.display()
        )
    })
}

/// The folder relative data paths of node `id` are relative to: the folder
/// an installed cookbook was added from, or the project folder of the
/// experiment a script belongs to (from its latest declaration). Data is used
/// where it is, so this is the live folder; its digest is checked.
fn project_root(id: &str, tenant: &str) -> anyhow::Result<PathBuf> {
    let (cookbook, _) =
        parse_node_ref(id).with_context(|| format!("'{id}' is not a node id (cookbook.node)"))?;
    if let Some(exp) = cookbook.strip_prefix(SCRIPT_COOKBOOK_PREFIX) {
        use crate::exp::ledger::ExpLedger;
        let ledger = ExpLedger::at(ExpLedger::default_path()?);
        let tenant = crate::exp::spec::tenant_key(tenant);
        let declared =
            crate::exp::spec::latest_declared(&ledger, &tenant, exp)?.with_context(|| {
                format!(
                    "node {id} reads data relative to the project of experiment {exp}, which \
                     was never declared here; run `blut exp check {exp}` in its folder"
                )
            })?;
        let dir = PathBuf::from(&declared.spec_dir);
        let spec = crate::exp::spec::load_experiment(&dir)
            .map_err(|e| anyhow!("{}: {e}", dir.display()))?;
        return crate::exp::spec::project_root(&spec, &dir).map_err(|e| anyhow!(e));
    }
    let installed = crate::cookbooks::install::read_installed()?;
    let entry = installed
        .entries
        .iter()
        .find(|entry| entry.name == cookbook)
        .with_context(|| {
            format!(
                "node {id} reads data relative to cookbook {cookbook}, which is not installed; \
                 run `blut cookbook add <folder>`"
            )
        })?;
    Ok(PathBuf::from(&entry.source))
}

/// Where each input is: a file checked against its digest, or an output of
/// a node this one runs after.
fn resolve_inputs(
    args: &NodeArgs,
    members: &BTreeMap<u32, NodeOutput>,
) -> Result<BTreeMap<String, PathBuf>, String> {
    let mut out = BTreeMap::new();
    for (name, wired) in &args.inputs {
        let path = match wired {
            NodeInput::Path { path, sha256, .. } => {
                let pin = crate::snapshot::data::pin(Path::new("/"), path)
                    .map_err(|e| format!("node {}: input '{name}': {e:#}", args.id))?;
                if pin.sha256 != *sha256 {
                    return Err(format!(
                        "node {}: input '{name}' ({path}) changed since this run was submitted. \
                         Put the old file back, or submit again",
                        args.id
                    ));
                }
                PathBuf::from(path)
            }
            NodeInput::Member { index, port, kind } => {
                let member = &members[index];
                let (path, found) = member
                    .port_path(port.as_deref())
                    .map_err(|e| format!("node {}: input '{name}': {e:#}", args.id))?;
                if found != kind {
                    return Err(format!(
                        "node {}: input '{name}' takes kind '{kind}', but the output wired to \
                         it is '{found}'",
                        args.id
                    ));
                }
                path
            }
            other => {
                return Err(format!(
                    "node {}: input '{name}' is wired in a way this build does not know: \
                     {other:?}",
                    args.id
                ));
            }
        };
        out.insert(name.clone(), path);
    }
    Ok(out)
}

/// The declarations of the node's arguments, which say how `{args}` writes
/// each one: the cookbook's manifest in the copy, else the declaration that
/// an arm of the script's experiment recorded for this code snapshot and
/// command. Without either, each is read from its value, and a `false` flag
/// that `{args}` would write is refused: whether it needs an `off` flag
/// cannot be known, and leaving it out could silently keep a `true` default.
fn arg_decls(
    args: &NodeArgs,
    work: &Path,
    tenant: &str,
) -> Result<BTreeMap<String, ArgDecl>, String> {
    if work.join(COOKBOOK_FILE).is_file() {
        let manifest = crate::cookbooks::manifest::load(work)
            .map_err(|e| format!("node {}: read its {COOKBOOK_FILE}: {e:#}", args.id))?;
        if let Some(node) = manifest
            .nodes
            .iter()
            .find(|node| node_ref(&manifest.name, &node.id) == args.id)
        {
            return Ok(node.args.clone());
        }
    }
    if let Some(decls) = recorded_script_decls(args, tenant) {
        return Ok(decls);
    }
    let expands_all = args.run.iter().any(|element| element == "{args}");
    let mut decls = BTreeMap::new();
    for (name, value) in &args.args {
        let ty = match value {
            Value::Bool(on) => {
                if expands_all && !on {
                    return Err(format!(
                        "node {}: argument '{name}' is false, and no declaration of it was \
                         found (no {COOKBOOK_FILE} in its code, no arm of its experiment), so \
                         BLUT cannot tell whether `{{args}}` should leave it out or write its \
                         `off` flag. Declare the node, or pass the value as `{{args.{name}}}`",
                        args.id
                    ));
                }
                ArgType::Bool
            }
            Value::Number(n) if n.is_f64() => ArgType::Float,
            Value::Number(_) => ArgType::Int,
            Value::String(_) => ArgType::Str,
            Value::Array(_) => ArgType::List,
            Value::Null | Value::Object(_) => ArgType::Json,
        };
        let decl = ArgDecl::new(ty);
        let decl = if ty == ArgType::Bool {
            decl.with_default(Some(Value::Bool(false)))
        } else {
            decl
        };
        decls.insert(name.clone(), decl);
    }
    Ok(decls)
}

/// The declaration an arm of the script's experiment recorded for this very
/// code snapshot and command, newest first.
fn recorded_script_decls(args: &NodeArgs, tenant: &str) -> Option<BTreeMap<String, ArgDecl>> {
    use blut_types::experiment::ExpRecord;
    let (cookbook, _) = parse_node_ref(&args.id)?;
    let exp = cookbook.strip_prefix(SCRIPT_COOKBOOK_PREFIX)?;
    let path = crate::exp::ledger::ExpLedger::default_path().ok()?;
    let read = crate::exp::ledger::ExpLedger::at(path).read().ok()?;
    let tenant = crate::exp::spec::tenant_key(tenant);
    read.records.iter().rev().find_map(|record| {
        let ExpRecord::ArmCreated(arm) = record else {
            return None;
        };
        if arm.experiment != exp || arm.tenant != tenant {
            return None;
        }
        let target = arm.resolved.target.as_ref()?;
        let decl = target.decl.as_ref()?;
        let same = target.code.as_deref() == Some(args.code.as_str())
            && decl.run == args.run
            && decl.call == args.call;
        same.then(|| decl.args.clone())
    })
}

/// What `usage.json` says when the kernel killed the process for memory.
fn killed_for_memory(log_dir: &Path, id: &str) -> Option<String> {
    let body = std::fs::read(log_dir.join("usage.json")).ok()?;
    let usage: Value = serde_json::from_slice(&body).ok()?;
    let kills = usage.get("oom_kills")?.as_u64()?;
    if kills == 0 {
        return None;
    }
    let peak = usage
        .get("peak_ram_bytes")
        .and_then(Value::as_u64)
        .map_or_else(|| "unknown".to_string(), |b| format!("{} MiB", b >> 20));
    Some(format!(
        "node {id} was killed for using too much memory (peak {peak}); declare a larger `ram` \
         need"
    ))
}

/// Steps 7 and 8 of the module docs.
fn finish(prepared: &Prepared, args: &NodeArgs) -> Result<NodeOutput, StageError> {
    let out = &prepared.out;
    for (name, decl) in &args.outputs {
        let Some(from) = &decl.from else { continue };
        let src = join_inside(&prepared.work, from)
            .with_context(|| format!("node {}: output '{name}'", args.id))
            .map_err(bad)?;
        if std::fs::symlink_metadata(&src).is_err() {
            return Err(StageError::BadInput(format!(
                "node {} exited 0 but did not write output '{name}' at {from} (its `from`){}",
                args.id,
                wrote_elsewhere(prepared)
            )));
        }
        move_into(&src, &prepared.outputs[name], out).map_err(bad)?;
    }
    for (name, path) in &prepared.outputs {
        if !non_empty(path) {
            let rel = path
                .strip_prefix(out)
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            let rel = if rel.is_empty() { ".".to_string() } else { rel };
            return Err(StageError::BadInput(format!(
                "node {} exited 0 but did not write output '{name}' ({rel} in its output \
                 directory, $BLUT_OUT_DIR){}. Write it there, or say where the program puts it \
                 with `from = \"…\"`",
                args.id,
                wrote_elsewhere(prepared)
            )));
        }
    }
    refuse_links_out(out, out).map_err(bad)?;

    let mut entries = BTreeMap::new();
    for (name, decl) in &args.outputs {
        let rel = decl.path.clone().unwrap_or_else(|| name.clone());
        entries.insert(
            name.clone(),
            NodeOutputEntry::new(&decl.kind, rel).with_loader(decl.loader.clone()),
        );
    }
    let primary = primary_name(entries.keys().map(String::as_str)).map(str::to_string);
    let file = NodeOutputFile::new(&args.id, &args.code, entries.clone())
        .with_env(args.env.clone())
        .with_pythonpath(args.pythonpath.clone())
        .with_primary(primary);
    let described = out.join(NODE_OUTPUT_FILE);
    if std::fs::symlink_metadata(&described).is_ok() {
        return Err(StageError::BadInput(format!(
            "node {} wrote a {NODE_OUTPUT_FILE} of its own into its output directory; that \
             name is BLUT's. Rename the file",
            args.id
        )));
    }
    let mut body = serde_json::to_vec_pretty(&file)
        .map_err(|e| StageError::Backend(anyhow!("encode {NODE_OUTPUT_FILE}: {e}")))?;
    body.push(b'\n');
    std::fs::write(&described, body).map_err(|e| StageError::Io {
        path: described.clone(),
        source: e,
    })?;
    for dir in [
        prepared.work.clone(),
        prepared.stage_dir.join("model_code"),
        prepared.stage_dir.join("watch"),
    ] {
        remove_dir(&dir).map_err(bad)?;
    }
    let content_hash = ContentHash::hash_dir(out).map_err(|e| StageError::Io {
        path: out.clone(),
        source: e,
    })?;
    Ok(NodeOutput::new(out.clone(), entries, content_hash))
}

/// Move `src` to `dst`. When `dst` is the output directory itself, `src`
/// must be a folder and its entries are moved into it.
fn move_into(src: &Path, dst: &Path, out: &Path) -> anyhow::Result<()> {
    if dst == out {
        if !src.is_dir() {
            bail!(
                "{} is not a folder, so it cannot become the whole output directory",
                src.display()
            );
        }
        for entry in std::fs::read_dir(src).with_context(|| format!("read {}", src.display()))? {
            let entry = entry?;
            let to = out.join(entry.file_name());
            std::fs::rename(entry.path(), &to)
                .with_context(|| format!("move {} to {}", entry.path().display(), to.display()))?;
        }
        return Ok(());
    }
    if std::fs::symlink_metadata(dst).is_ok() {
        bail!(
            "{} exists already: the program wrote it there and at its `from` too",
            dst.display()
        );
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    std::fs::rename(src, dst)
        .with_context(|| format!("move {} to {}", src.display(), dst.display()))
}

/// A file with bytes in it, or a folder with an entry in it.
fn non_empty(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::read_dir(path).is_ok_and(|mut d| d.next().is_some()),
        Ok(meta) => meta.len() > 0,
        Err(_) => false,
    }
}

/// Refuse a link under `dir` that points outside `out`.
fn refuse_links_out(dir: &Path, out: &Path) -> anyhow::Result<()> {
    let root = out
        .canonicalize()
        .with_context(|| format!("resolve {}", out.display()))?;
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            let inside = path
                .canonicalize()
                .is_ok_and(|target| target.starts_with(&root));
            if !inside {
                bail!(
                    "{} is a link to something outside the output directory; write the file \
                     itself there",
                    path.display()
                );
            }
        } else if kind.is_dir() {
            refuse_links_out(&path, out)?;
        }
    }
    Ok(())
}

/// Up to five files the program created in its copy, for an error about a
/// missing output.
fn wrote_elsewhere(prepared: &Prepared) -> String {
    let mut found = Vec::new();
    collect_new(&prepared.work, &prepared.work, prepared, &mut found);
    found.sort();
    if found.is_empty() {
        return String::new();
    }
    let more = found.len().saturating_sub(5);
    found.truncate(5);
    let mut text = format!("; it wrote {} in its copy of the project", found.join(", "));
    if more > 0 {
        text.push_str(&format!(" and {more} more"));
    }
    text
}

fn collect_new(base: &Path, dir: &Path, prepared: &Prepared, found: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(rel) = path.strip_prefix(base) else {
            continue;
        };
        let rel = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if rel == ".blut" || prepared.linked.contains(&rel) {
            continue;
        }
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => collect_new(base, &path, prepared, found),
            Ok(_) if !prepared.snapshot_files.contains(&rel) => found.push(rel),
            _ => {}
        }
    }
}

/// Remove `dir` and everything in it, if it exists. Folders are made
/// writable first, so read-only modes copied from a snapshot do not stop it.
fn remove_dir(dir: &Path) -> anyhow::Result<()> {
    if std::fs::symlink_metadata(dir).is_err() {
        return Ok(());
    }
    make_writable(dir);
    std::fs::remove_dir_all(dir).with_context(|| format!("remove {}", dir.display()))
}

fn make_writable(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let Ok(meta) = std::fs::symlink_metadata(dir) else {
            return;
        };
        if !meta.is_dir() {
            return;
        }
        let mode = meta.permissions().mode();
        let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode | 0o700));
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                make_writable(&entry.path());
            }
        }
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Write `bytes` to a new file at `path`, making its folder.
fn write_new(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    if std::fs::symlink_metadata(path).is_ok() {
        bail!("{} exists already; that name is BLUT's", path.display());
    }
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

fn text(path: &Path) -> anyhow::Result<String> {
    path.to_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow!("the path {} is not UTF-8", path.display()))
}

fn join_path_list(paths: &[PathBuf]) -> anyhow::Result<String> {
    let joined = std::env::join_paths(paths).context("join a path list")?;
    joined
        .into_string()
        .map_err(|_| anyhow!("a path in the list is not UTF-8"))
}

/// The exit code of a node whose program exited outside its success codes.
pub fn exit_code(err: &StageError) -> Option<i32> {
    match err {
        StageError::Backend(e) => e
            .chain()
            .find_map(|cause| cause.downcast_ref::<CommandExited>())
            .map(|exited| exited.code),
        _ => None,
    }
}

#[cfg(test)]
#[path = "stage_tests.rs"]
mod tests;
