// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A script as an experiment's target or as an arm: freezes its code, its
//! environment and its data. Written by package SA-script.
//!
//! [`resolve`] turns a target and an arm into the [`NodeArgs`] of the engine
//! stage that trains it (docs/EXPERIMENTS.md, D15 to D18):
//!
//! 0. The project is `[target] root`, else the folder that holds
//!    `experiments/`.
//! 1. The declaration and the code. A replicate ([`Freeze::Parent`]) is its
//!    parent's arguments with another seed, and nothing is read. An arm with
//!    `[script]` lays it over its parent's declaration (or `[target]`) and
//!    its code is copied now. An arm without `[script]` keeps its parent's
//!    declaration and code: after promoting `train_v2.py`, `--set width=256`
//!    trains `train_v2.py` again, whatever the files say now.
//! 2. The arguments: the parent's, restricted to what is declared; then every
//!    default the arm's script changed against the parent's copy of it, since
//!    editing a default is how people try a value; then `[set]`.
//! 3. The strict overlay checks the names and the values.
//! 4. The environment is probed and the data pinned now, so a difference
//!    from the parent shows.
//! 5. [`NodeArgs`], whose hash is the arm's fingerprint.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut_types::admission::ResourceNeeds;
use blut_types::cookbook::{
    ArgType, DataPin, EnvSnapshot, NODE_RECIPE, NodeArgs, NodeDecl, OutputDecl,
    SCRIPT_COOKBOOK_PREFIX,
};
use blut_types::experiment::{
    ArgDelta, ArmScript, ArmSpec, DeltaOrigin, ExperimentSpec, FindingLevel, ResolvedArm,
    ResolvedTarget, SuitePins, TrialKeys,
};
use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use super::parent::short;
use super::spec;
use crate::config::overlay;
use crate::cookbooks::manifest::{DeclSite, validate_node};
use crate::framework::Registry;
use crate::snapshot::code::CodeRules;
use crate::snapshot::script::ScriptFacts;

/// The trial key of a script: a node takes its seed as `seed`.
const SEED: &str = "seed";
/// The output of a script that holds the model.
const MODEL_OUTPUT: &str = "model";

/// Where the code, environment and data ids come from.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Freeze {
    /// Nowhere: the ids are placeholders, for a check that must run nothing.
    Offline,
    /// Snapshots of the project as it is now.
    Snapshot,
    /// The parent's, so only the seed differs. For a replicate.
    Parent,
}

/// What a target is resolved from.
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, Copy)]
pub(crate) struct TargetInput<'a> {
    /// The experiment.
    pub(crate) spec: &'a ExperimentSpec,
    /// The directory of its spec file.
    pub(crate) dir: &'a Path,
    /// The arm. `None` is the experiment's own target.
    pub(crate) arm: Option<&'a ArmSpec>,
    /// What the arm starts from.
    pub(crate) parent: Option<&'a ResolvedArm>,
    /// Where the ids come from.
    pub(crate) freeze: Freeze,
}

/// A resolved target.
#[allow(dead_code)] // read by EX-arms
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TargetOutput {
    /// What it trains.
    pub(crate) target: ResolvedTarget,
    /// The arguments of the engine stage that runs it
    /// ([`NodeArgs`](blut_types::cookbook::NodeArgs)), as JSON.
    pub(crate) args: Value,
    /// What differs from the parent.
    pub(crate) deltas: Vec<ArgDelta>,
    /// What could not be checked.
    pub(crate) unchecked: Vec<String>,
    /// What a person should know.
    pub(crate) warnings: Vec<String>,
}

/// What an arm's declaration starts from.
enum Base<'a> {
    /// The experiment's `[target]`: `champion-0`, `defaults`, or a job no arm
    /// record describes.
    Target,
    /// A script arm's record, its node arguments read back.
    Script {
        arm: &'a ResolvedArm,
        target: &'a ResolvedTarget,
        args: Box<NodeArgs>,
    },
    /// A model a recipe trained, or nothing in a recipe experiment.
    Recipe,
}

/// How the project is copied.
#[derive(Debug, Default)]
struct CopyRules {
    python: Option<String>,
    include: Vec<String>,
    exclude: Vec<String>,
}

/// The ids, as frozen.
struct Frozen {
    code: String,
    env: Option<String>,
    pythonpath: Vec<String>,
    pins: Vec<DataPin>,
    interpreter: Option<PathBuf>,
    /// The arm's script, read from its copy.
    facts: Option<ScriptFacts>,
}

/// Resolve `input`. The error lists everything that is wrong.
#[allow(dead_code)] // read by EX-arms
pub(crate) fn resolve(
    _reg: &Registry,
    input: &TargetInput<'_>,
) -> Result<TargetOutput, Vec<String>> {
    if input.freeze == Freeze::Parent {
        return replicate(input);
    }
    let spec = input.spec;
    let root = spec::project_root(spec, input.dir).map_err(|e| vec![e])?;
    let script = input.arm.and_then(|arm| arm.script.as_ref());
    let base = base_of(input)?;
    if matches!(base, Base::Recipe) && script.is_none() {
        return Err(vec![format!(
            "arm `{}` starts from {}, a model a recipe trained, so it needs a [script] table: \
             `blut exp arm new {} {} --script FILE` writes one",
            arm_name(input),
            parent_text(input),
            spec.name,
            arm_name(input)
        )]);
    }

    // 1. The declaration.
    let mut decl = match &base {
        Base::Script { target, .. } => target.decl.clone().unwrap_or_default(),
        Base::Target | Base::Recipe => match &spec.target {
            Some(target) => target.decl.clone(),
            None => empty_decl(spec),
        },
    };
    let mut rules = CopyRules::default();
    if let Some(target) = &spec.target {
        rules.python.clone_from(&target.python);
        rules.include.clone_from(&target.include);
        rules.exclude.clone_from(&target.exclude);
    }
    if let Some(script) = script {
        lay_over(&mut decl, &mut rules, script);
    }
    let site = match script {
        Some(_) => format!("[script] of arm `{}`", arm_name(input)),
        None => "[target]".to_string(),
    };
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    for finding in validate_node(&decl, DeclSite::Experiment) {
        let fix = finding
            .fix
            .as_deref()
            .map(|fix| format!(" ({fix})"))
            .unwrap_or_default();
        let line = format!("{site}: {}{fix}", finding.title);
        match finding.level {
            FindingLevel::Error => errors.push(line),
            _ => warnings.push(line),
        }
    }
    let needs = match decl.needs.as_deref() {
        Some(text) => match text.parse::<ResourceNeeds>() {
            Ok(needs) => Some(needs),
            Err(e) => {
                errors.push(format!("{site}: needs = \"{text}\" does not parse: {e}"));
                None
            }
        },
        None => spec.needs.clone(),
    };
    if !errors.is_empty() {
        return Err(errors);
    }

    // 4., taken first: what rule 2 compares is read from the copy.
    let keep_code = matches!(base, Base::Script { .. }) && script.is_none();
    let frozen = match input.freeze {
        Freeze::Snapshot => freeze(&root, &decl, &rules, &base, keep_code, &mut warnings)?,
        _ => offline(&decl, &base),
    };

    // 2. The base arguments.
    let file = script_file(&decl);
    let parent_facts = match (&base, &frozen.interpreter, keep_code) {
        (Base::Script { target, .. }, Some(python), false) => {
            parent_script_facts(target, python, &mut warnings)
        }
        _ => None,
    };
    let (args, rule2) = base_args(
        input,
        &base,
        &mut decl,
        frozen.facts.as_ref(),
        parent_facts.as_ref(),
        file.as_deref(),
        &mut warnings,
    );

    // 3. The overlay, with the script's own arguments as the schema.
    let set = input.arm.map_or(Value::Null, |arm| arm.set.clone());
    let overrides = input.arm.map_or(&[][..], |arm| arm.overrides.as_slice());
    let schema = crate::cookbooks::schema::args_schema(&decl.args);
    let applied = overlay::apply_arm(
        &Value::Object(args),
        &set,
        overrides,
        &TrialKeys::new(SEED),
        &schema,
        spec.arms.allow_open_paths,
    )
    .map_err(|errors| {
        errors
            .into_iter()
            .map(|e| format!("arm `{}`: {}", arm_name(input), e.message))
            .collect::<Vec<_>>()
    })?;
    let values = match applied.args {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    let errors = flags_that_cannot_be_off(&decl, &values, file.as_deref());
    if !errors.is_empty() {
        return Err(errors);
    }
    let mut deltas = merge_deltas(applied.deltas, rule2);

    // 5. The node.
    let id = spec::script_model_stage(&spec.name);
    let gpus = needs.as_ref().map_or(0, |n| n.gpu.count);
    let env_id = frozen.env.clone();
    let node = NodeArgs::new(&id, &frozen.code)
        .with_env(env_id.clone())
        .with_run(decl.run.clone())
        .with_call(decl.call.clone())
        .with_pythonpath(frozen.pythonpath.clone())
        .with_args(values)
        .with_outputs(decl.outputs.clone())
        .with_data(frozen.pins.clone())
        .with_env_pass(decl.env_pass.clone())
        .with_gpus(gpus);
    let uses_seed = uses_seed(&decl, frozen.facts.as_ref(), &base, keep_code);
    let loader = decl.model_output().and_then(|(_, out)| out.loader.clone());
    let unfrozen = input.freeze == Freeze::Offline;
    if let Base::Script { arm, args, .. } = &base
        && !unfrozen
    {
        deltas.extend(input_deltas(args, &node, script.is_some()));
        if keep_code && let Some(file) = &file {
            edited_since(&root, &args.code, file, &arm.arm, &mut warnings);
        }
    }
    let target = ResolvedTarget::new(NODE_RECIPE, &id, TrialKeys::new(SEED))
        .with_needs(needs)
        .with_code((!unfrozen).then(|| frozen.code.clone()))
        .with_env(env_id.filter(|_| !unfrozen))
        .with_loader(loader)
        .with_decl(Some(decl))
        .with_uses_seed(uses_seed);
    let args = serde_json::to_value(&node).map_err(|e| vec![format!("serialize {id}: {e}")])?;
    Ok(TargetOutput {
        target,
        args,
        deltas,
        unchecked: applied.unchecked,
        warnings,
    })
}

/// The parent's node arguments with the seed taken out. Nothing is read.
fn replicate(input: &TargetInput<'_>) -> Result<TargetOutput, Vec<String>> {
    let Some((parent, target)) = input.parent.and_then(|p| p.target.as_ref().map(|t| (p, t)))
    else {
        return Err(vec![format!(
            "a replicate of {} needs the record of a script arm to copy, and there is none",
            parent_text(input)
        )]);
    };
    let mut args = parent.args.clone();
    if let Some(map) = args.as_object_mut() {
        map.remove(SEED);
    }
    Ok(TargetOutput {
        target: target.clone(),
        args,
        deltas: Vec::new(),
        unchecked: Vec::new(),
        warnings: Vec::new(),
    })
}

fn base_of<'a>(input: &TargetInput<'a>) -> Result<Base<'a>, Vec<String>> {
    let Some(parent) = input.parent else {
        return Ok(match input.spec.target {
            Some(_) => Base::Target,
            None => Base::Recipe,
        });
    };
    let Some(target) = parent.target.as_ref().filter(|t| t.decl.is_some()) else {
        return Ok(Base::Recipe);
    };
    let args: NodeArgs = serde_json::from_value(parent.args.clone()).map_err(|e| {
        vec![format!(
            "the record of arm `{}` does not hold a script's arguments: {e}",
            parent.arm
        )]
    })?;
    Ok(Base::Script {
        arm: parent,
        target,
        args: Box::new(args),
    })
}

/// The declaration of a script in a recipe experiment, before its `[script]`.
fn empty_decl(spec: &ExperimentSpec) -> NodeDecl {
    let model = OutputDecl::new(format!(
        "{SCRIPT_COOKBOOK_PREFIX}{}.{MODEL_OUTPUT}",
        spec.name
    ))
    .with_path(Some(".".to_string()));
    NodeDecl::running("train", Vec::new())
        .with_outputs(BTreeMap::from([(MODEL_OUTPUT.to_string(), model)]))
}

/// Lay `script` over `decl`: `run`, `call`, `loader`, `saves`, `python`,
/// `needs` and `smoke` replace; `args` merges by name; `data`, `include` and
/// `exclude` add.
fn lay_over(decl: &mut NodeDecl, rules: &mut CopyRules, script: &ArmScript) {
    if let Some(run) = &script.run {
        decl.run.clone_from(run);
        decl.call = None;
    }
    if let Some(call) = &script.call {
        decl.call = Some(call.clone());
        decl.run.clear();
    }
    for (name, arg) in &script.args {
        decl.args.insert(name.clone(), arg.clone());
    }
    if script.loader.is_some() || script.saves.is_some() {
        let name = decl
            .model_output()
            .map_or(MODEL_OUTPUT.to_string(), |(name, _)| name.to_string());
        let output = decl
            .outputs
            .entry(name)
            .or_insert_with(|| OutputDecl::new(MODEL_OUTPUT));
        if let Some(loader) = &script.loader {
            output.loader = Some(loader.clone());
        }
        if let Some(saves) = &script.saves {
            output.from = Some(saves.clone());
            output.path = None;
        }
    }
    if script.python.is_some() {
        rules.python.clone_from(&script.python);
    }
    if script.needs.is_some() {
        decl.needs.clone_from(&script.needs);
    }
    if !script.smoke.is_empty() {
        decl.smoke.clone_from(&script.smoke);
    }
    add(&mut decl.data, &script.data);
    add(&mut rules.include, &script.include);
    add(&mut rules.exclude, &script.exclude);
}

fn add(list: &mut Vec<String>, more: &[String]) {
    for item in more {
        if !list.contains(item) {
            list.push(item.clone());
        }
    }
}

/// Whether the program is Python: `python` runs it, or it is a function.
fn is_python(decl: &NodeDecl) -> bool {
    decl.call.is_some()
        || decl.run.first().is_some_and(|program| {
            let name = program.rsplit('/').next().unwrap_or(program);
            name.starts_with("python") || name.ends_with(".py")
        })
}

/// The project file that holds the program: the first `.py` word of `run`,
/// or the module of `call`.
fn script_file(decl: &NodeDecl) -> Option<String> {
    if let Some(call) = &decl.call {
        let module = call.split_once(':').map_or(call.as_str(), |(m, _)| m);
        return Some(format!("{}.py", module.replace('.', "/")));
    }
    decl.run
        .iter()
        .find(|word| word.ends_with(".py") && !word.contains('{'))
        .map(|word| word.strip_prefix("./").unwrap_or(word).to_string())
}

/// Probe the environment, copy the code and pin the data.
fn freeze(
    root: &Path,
    decl: &NodeDecl,
    rules: &CopyRules,
    base: &Base<'_>,
    keep_code: bool,
    warnings: &mut Vec<String>,
) -> Result<Frozen, Vec<String>> {
    let one = |e: anyhow::Error| vec![format!("{e:#}")];
    let mut interpreter = None;
    let env = if is_python(decl) {
        let python = super::scaffold::interpreter(root, rules.python.as_deref()).map_err(one)?;
        let env = crate::snapshot::env::probe(&python, root, &[]).map_err(one)?;
        interpreter = Some(python);
        Some(env)
    } else {
        None
    };
    let kept = match base {
        Base::Script { args, .. } if keep_code && !args.code.is_empty() => {
            Some((args.code.clone(), args.pythonpath.clone()))
        }
        _ => None,
    };
    let (code, pythonpath) = match kept {
        Some(kept) => kept,
        None => {
            let pythonpath = env
                .as_ref()
                .map(|env| crate::snapshot::env::import_roots(env, root))
                .unwrap_or_default();
            let mut exclude = rules.exclude.clone();
            for data in &decl.data {
                if !Path::new(data).is_absolute() && !data.starts_with("~/") {
                    exclude.push(data.clone());
                }
            }
            let copy = CodeRules {
                include: rules.include.clone(),
                exclude,
                import_roots: pythonpath.clone(),
                ..CodeRules::default()
            };
            let snapshot = crate::snapshot::code::take(root, &copy).map_err(one)?;
            (snapshot.id, pythonpath)
        }
    };
    let mut pins = Vec::new();
    let mut errors = Vec::new();
    for path in &decl.data {
        match crate::snapshot::data::pin(root, path) {
            Ok(pin) => pins.push(pin),
            Err(e) => errors.push(format!("{e:#}")),
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let facts = match (&interpreter, script_file(decl)) {
        (Some(python), Some(file)) if !keep_code => match crate::snapshot::code::open(&code) {
            Ok((_, tree)) => match crate::snapshot::script::read(python, &tree.join(&file)) {
                Ok(facts) => Some(facts),
                Err(e) => {
                    warnings.push(format!("{file} could not be read: {e:#}"));
                    None
                }
            },
            Err(e) => return Err(one(e)),
        },
        _ => None,
    };
    Ok(Frozen {
        code,
        env: env.map(|env| env.id),
        pythonpath,
        pins,
        interpreter,
        facts,
    })
}

/// The parent's ids, else placeholders that the node stage refuses
/// (`unfrozen:`): a check that must run nothing.
fn offline(decl: &NodeDecl, base: &Base<'_>) -> Frozen {
    use crate::commands::node::stage::PLACEHOLDER_PREFIX;
    let parent = match base {
        Base::Script { args, .. } => Some(args),
        _ => None,
    };
    let pins = decl
        .data
        .iter()
        .map(|path| {
            parent
                .and_then(|p| p.data.iter().find(|pin| &pin.path == path))
                .cloned()
                .unwrap_or_else(|| DataPin::new(path, format!("{PLACEHOLDER_PREFIX}data"), 0))
        })
        .collect();
    let pythonpath = match parent {
        Some(p) => p.pythonpath.clone(),
        None if is_python(decl) => vec![".".to_string()],
        None => Vec::new(),
    };
    let placeholder = |what: &str| format!("{PLACEHOLDER_PREFIX}{what}");
    let env = match parent {
        Some(p) => p.env.clone(),
        None => is_python(decl).then(|| placeholder("env")),
    };
    Frozen {
        code: parent.map_or_else(|| placeholder("code"), |p| p.code.clone()),
        env,
        pythonpath,
        pins,
        interpreter: None,
        facts: None,
    }
}

/// The parent's script, read from its own copy.
fn parent_script_facts(
    target: &ResolvedTarget,
    python: &Path,
    warnings: &mut Vec<String>,
) -> Option<ScriptFacts> {
    let file = script_file(target.decl.as_ref()?)?;
    let code = target.code.as_deref()?;
    let read = crate::snapshot::code::open(code)
        .and_then(|(_, tree)| crate::snapshot::script::read(python, &tree.join(&file)));
    match read {
        Ok(facts) => Some(facts),
        Err(e) => {
            warnings.push(format!(
                "the parent's {file} could not be read from its copy, so edited defaults were \
                 not compared: {e:#}"
            ));
            None
        }
    }
}

/// Rule 2: the arguments before `[set]`, and a delta for each default the
/// arm's script changed.
fn base_args(
    input: &TargetInput<'_>,
    base: &Base<'_>,
    decl: &mut NodeDecl,
    facts: Option<&ScriptFacts>,
    parent_facts: Option<&ScriptFacts>,
    file: Option<&str>,
    warnings: &mut Vec<String>,
) -> (Map<String, Value>, Vec<ArgDelta>) {
    let mut out = Map::new();
    let mut deltas = Vec::new();
    let file = file.unwrap_or("the program");
    match base {
        Base::Script { arm, args, .. } => {
            for (name, value) in &args.args {
                if name == SEED {
                    continue;
                }
                if decl.args.contains_key(name) {
                    out.insert(name.clone(), value.clone());
                } else {
                    warnings.push(format!(
                        "`{name}` of {} is not an argument of {file}; it is dropped",
                        arm.arm
                    ));
                }
            }
            for (name, arg) in &decl.args {
                if !out.contains_key(name)
                    && let Some(default) = &arg.default
                {
                    out.insert(name.clone(), default.clone());
                }
            }
            let (Some(facts), Some(before)) = (facts, parent_facts) else {
                return (out, deltas);
            };
            for (name, arg) in &facts.args {
                let (Some(now), Some(then)) = (
                    arg.default.as_ref(),
                    before.args.get(name).and_then(|a| a.default.as_ref()),
                ) else {
                    continue;
                };
                if same(now, then) || !decl.args.contains_key(name) {
                    continue;
                }
                let old = out.get(name).cloned();
                if let Some(declared) = decl.args.get_mut(name) {
                    declared.default = Some(now.clone());
                }
                if old.as_ref().is_some_and(|old| same(old, now)) {
                    continue;
                }
                out.insert(name.clone(), now.clone());
                warnings.push(format!(
                    "{name} {} -> {} (the default in {file})",
                    shown(old.as_ref()),
                    shown(Some(now))
                ));
                deltas.push(
                    ArgDelta::new(name, DeltaOrigin::Drift)
                        .with_parent(old)
                        .with_arm(Some(now.clone())),
                );
            }
        }
        Base::Recipe => {
            for (name, arg) in &decl.args {
                let literal = facts
                    .and_then(|f| f.args.get(name))
                    .and_then(|a| a.default.as_ref());
                if let Some(value) = literal.or(arg.default.as_ref()) {
                    out.insert(name.clone(), value.clone());
                }
            }
            warnings.push(format!(
                "parent {} is a recipe; its arguments do not apply to a script",
                parent_text(input)
            ));
        }
        Base::Target => {
            for (name, arg) in &decl.args {
                let Some(declared) = &arg.default else {
                    continue;
                };
                out.insert(name.clone(), declared.clone());
                if let Some(literal) = facts
                    .and_then(|f| f.args.get(name))
                    .and_then(|a| a.default.as_ref())
                    && !same(literal, declared)
                {
                    warnings.push(format!(
                        "{name}: [target.args] has {} and {file}'s default is {}; {} is used",
                        shown(Some(declared)),
                        shown(Some(literal)),
                        shown(Some(declared))
                    ));
                }
            }
        }
    }
    (out, deltas)
}

/// A flag whose default is true and which has no `off` flag cannot be turned
/// off from the command line: `false` would silently stay `true`.
fn flags_that_cannot_be_off(
    decl: &NodeDecl,
    values: &Map<String, Value>,
    file: Option<&str>,
) -> Vec<String> {
    let file = file.unwrap_or("the program");
    decl.args
        .iter()
        .filter(|(name, arg)| {
            arg.ty == ArgType::Bool
                && arg.default == Some(Value::Bool(true))
                && arg.off.is_none()
                && values.get(*name) == Some(&Value::Bool(false))
        })
        .map(|(name, _)| {
            format!(
                "{name} = false cannot reach {file}: its default is true and it has no flag that \
                 turns it off. Give it one in [script.args], such as {name} = {{ type = \"bool\", \
                 default = true, off = \"--no-{}\" }}",
                name.replace('_', "-")
            )
        })
        .collect()
}

/// The overlay's rows, and each rule-2 row that `[set]` did not replace. A
/// `[set]` row over an edited default starts from the parent's value.
fn merge_deltas(mut applied: Vec<ArgDelta>, rule2: Vec<ArgDelta>) -> Vec<ArgDelta> {
    for row in rule2 {
        match applied.iter_mut().find(|d| d.path == row.path) {
            Some(own) => own.parent = row.parent,
            None => applied.push(row),
        }
    }
    applied.retain(|d| d.parent != d.arm);
    applied.sort_by(|a, b| a.path.cmp(&b.path));
    applied
}

/// Whether the program uses its seed: `{seed}` is in `run`, an argument
/// named `seed` is declared, or the script mentions a seed without taking
/// `--seed` (so it reads `BLUT_SEED`).
fn uses_seed(
    decl: &NodeDecl,
    facts: Option<&ScriptFacts>,
    base: &Base<'_>,
    keep_code: bool,
) -> bool {
    if let (Base::Script { target, .. }, true) = (base, keep_code) {
        return target.uses_seed;
    }
    decl.run.iter().any(|word| word.contains("{seed}"))
        || decl.args.contains_key(SEED)
        || facts.is_some_and(|f| f.mentions_seed && !f.flags.iter().any(|flag| flag == "--seed"))
}

/// One row for the code, one per data file and one for the environment, where
/// the arm differs from its parent.
fn input_deltas(parent: &NodeArgs, arm: &NodeArgs, asked: bool) -> Vec<ArgDelta> {
    let mut rows = Vec::new();
    if !parent.code.is_empty() && parent.code != arm.code {
        let what = match crate::snapshot::code::diff(&parent.code, &arm.code) {
            Ok(changes) => changes
                .into_iter()
                .map(|(path, change)| {
                    use crate::snapshot::code::FileChange;
                    match change {
                        FileChange::Added => format!("{path} (new)"),
                        FileChange::Removed => format!("{path} (gone)"),
                        FileChange::Changed { plus, minus } => format!("{path} +{plus} -{minus}"),
                    }
                })
                .collect::<Vec<_>>()
                .join(", "),
            Err(e) => format!("{} (no file list: {e:#})", short(&arm.code)),
        };
        let origin = if asked {
            DeltaOrigin::Set
        } else {
            DeltaOrigin::Drift
        };
        rows.push(
            ArgDelta::new("code", origin)
                .with_parent(Some(Value::from(short(&parent.code))))
                .with_arm(Some(Value::from(what))),
        );
    }
    for line in data_changes(&parent.data, &arm.data) {
        rows.push(
            ArgDelta::new(line.path, DeltaOrigin::Drift)
                .with_parent(line.before.map(Value::from))
                .with_arm(line.after.map(Value::from)),
        );
    }
    if let (Some(then), Some(now)) = (&parent.env, &arm.env)
        && then != now
    {
        let what = match package_changes(then, now) {
            Ok(lines) if !lines.is_empty() => lines.join(", "),
            Ok(_) => short(now).to_string(),
            Err(e) => format!("{} ({e})", short(now)),
        };
        rows.push(
            ArgDelta::new("env", DeltaOrigin::Drift)
                .with_parent(Some(Value::from(short(then))))
                .with_arm(Some(Value::from(what))),
        );
    }
    rows
}

/// Warn when the parent's script on disk is no longer the one in its copy.
fn edited_since(root: &Path, code: &str, file: &str, parent: &str, warnings: &mut Vec<String>) {
    let Ok((snapshot, _)) = crate::snapshot::code::open(code) else {
        return;
    };
    let Some(kept) = snapshot.files.iter().find(|f| f.path == file) else {
        return;
    };
    let Ok(bytes) = std::fs::read(root.join(file)) else {
        return;
    };
    let now = faster_hex::hex_string(&Sha256::digest(&bytes));
    if now != kept.sha256 {
        warnings.push(format!(
            "{file} changed since {parent}; this arm trains {parent}'s copy. To try the edit: \
             --script {file}"
        ));
    }
}

/// One data file that differs.
struct DataChange {
    path: String,
    before: Option<String>,
    after: Option<String>,
}

fn data_changes(before: &[DataPin], after: &[DataPin]) -> Vec<DataChange> {
    let old: BTreeMap<&str, &DataPin> = before.iter().map(|p| (p.path.as_str(), p)).collect();
    let new: BTreeMap<&str, &DataPin> = after.iter().map(|p| (p.path.as_str(), p)).collect();
    let paths: BTreeSet<&str> = old.keys().chain(new.keys()).copied().collect();
    paths
        .into_iter()
        .filter_map(|path| {
            let (a, b) = (old.get(path), new.get(path));
            if let (Some(a), Some(b)) = (a, b)
                && a.sha256 == b.sha256
            {
                return None;
            }
            Some(DataChange {
                path: path.to_string(),
                before: a.map(|p| short(&p.sha256).to_string()),
                after: b.map(|p| short(&p.sha256).to_string()),
            })
        })
        .collect()
}

/// The recorded environment `id`.
fn env_record(id: &str) -> Result<EnvSnapshot, String> {
    let hex = id.strip_prefix("sha256:").unwrap_or(id);
    let path = crate::snapshot::store_root()
        .map_err(|e| e.to_string())?
        .join("env")
        .join(format!("{hex}.json"));
    let text = std::fs::read_to_string(&path)
        .map_err(|_| format!("environment {} is not recorded", short(id)))?;
    serde_json::from_str(&text).map_err(|e| format!("read {}: {e}", path.display()))
}

/// `torch 2.9.0 -> 2.10.0` for each package that differs between the
/// recorded environments `then` and `now`.
fn package_changes(then: &str, now: &str) -> Result<Vec<String>, String> {
    let (a, b) = (env_record(then)?, env_record(now)?);
    let mut lines = Vec::new();
    if a.python_version != b.python_version {
        lines.push(format!(
            "python {} -> {}",
            a.python_version, b.python_version
        ));
    }
    if a.platform != b.platform {
        lines.push(format!("platform {} -> {}", a.platform, b.platform));
    }
    let new: BTreeMap<&str, _> = b.packages.iter().map(|p| (p.name.as_str(), p)).collect();
    for old in &a.packages {
        match new.get(old.name.as_str()) {
            None => lines.push(format!("{} {} -> (removed)", old.name, old.version)),
            Some(p) if p.version != old.version => {
                lines.push(format!("{} {} -> {}", old.name, old.version, p.version));
            }
            Some(p) if p.source != old.source => {
                lines.push(format!("{} {} (its files changed)", old.name, old.version));
            }
            Some(_) => {}
        }
    }
    for p in &b.packages {
        if !a.packages.iter().any(|old| old.name == p.name) {
            lines.push(format!("{} {} (added)", p.name, p.version));
        }
    }
    Ok(lines)
}

/// The inputs other than code and arguments in which `arm` differs from
/// `champion`: data files and package versions.
#[allow(dead_code)] // read by EX-score
pub(crate) fn changed(arm: &ResolvedArm, champion: &ResolvedArm) -> Vec<String> {
    let (Some(a), Some(b)) = (node_args(champion), node_args(arm)) else {
        return Vec::new();
    };
    let mut out: Vec<String> = data_changes(&a.data, &b.data)
        .into_iter()
        .map(|change| match (change.before, change.after) {
            (None, _) => format!("{} (only in this arm)", change.path),
            (_, None) => format!("{} (only in the champion)", change.path),
            _ => change.path,
        })
        .collect();
    if let (Some(then), Some(now)) = (&a.env, &b.env)
        && then != now
    {
        match package_changes(then, now) {
            Ok(lines) => out.extend(lines),
            Err(e) => out.push(format!("the environment ({e})")),
        }
    }
    out
}

/// What makes a comparison on `suite` doubtful, in finished sentences, such as
/// a test file that `arm` was also trained on.
#[allow(dead_code)] // read by EX-score
pub(crate) fn cautions(arm: &ResolvedArm, suite: &SuitePins) -> Vec<String> {
    let Some(args) = node_args(arm) else {
        return Vec::new();
    };
    let trained: BTreeSet<&str> = args
        .data
        .iter()
        .map(|pin| pin.sha256.as_str())
        .filter(|sha| !sha.is_empty())
        .collect();
    suite
        .data
        .iter()
        .filter(|pin| trained.contains(pin.sha256.as_str()))
        .map(|pin| format!("{} was given to training and to scoring", pin.path))
        .collect()
}

/// A script arm's node arguments; `None` for a recipe arm.
fn node_args(arm: &ResolvedArm) -> Option<NodeArgs> {
    arm.target.as_ref()?.decl.as_ref()?;
    serde_json::from_value(arm.args.clone()).ok()
}

/// Whether two values are the same argument value: numbers by value, so
/// `1e-3` and `0.001` are equal.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn shown(value: Option<&Value>) -> String {
    value.map_or("(none)".to_string(), Value::to_string)
}

fn arm_name<'a>(input: &TargetInput<'a>) -> &'a str {
    input.arm.map_or("champion-0", |arm| arm.name.as_str())
}

fn parent_text(input: &TargetInput<'_>) -> String {
    input
        .arm
        .map_or("@champion".to_string(), |arm| arm.parent.reference.clone())
}

#[cfg(all(test, unix))]
mod tests {
    use std::ffi::OsString;
    use std::process::Command;

    use blut_types::experiment::ParentRef;
    use serde_json::json;

    use super::*;
    use crate::exp::fingerprint::arm_fingerprint;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp_target")
    }

    /// DESIGN.md §1.1's project in a git work tree with an empty virtual
    /// environment, its experiment.toml as `exp init` writes it, and the
    /// snapshot store in the same temporary folder. Holds the crate's
    /// environment lock.
    struct Kit {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<OsString>)>,
        site: PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Kit {
        fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let mut kit = Self {
                dir,
                saved: Vec::new(),
                site: PathBuf::new(),
                _lock: lock,
            };
            let store = kit.path().join("store");
            kit.set("BLUT_CODE_DIR", store.into_os_string());
            let root = kit.root();
            for rel in [
                "train.py",
                "train_v2.py",
                "score.py",
                "pyproject.toml",
                "uv.lock",
                "data/train.npz",
                "data/test.npz",
            ] {
                let text = std::fs::read_to_string(fixtures().join("digits").join(rel)).unwrap();
                kit.write(rel, &text);
            }
            let ignore = std::fs::read_to_string(fixtures().join("digits/gitignore")).unwrap();
            kit.write(".gitignore", &ignore);
            let toml = std::fs::read_to_string(fixtures().join("digits/experiment.toml")).unwrap();
            kit.write("experiments/digits/experiment.toml", &toml);
            let path = std::env::var_os("PATH").unwrap_or_default();
            let git = Command::new("git")
                .args(["init", "-q"])
                .current_dir(&root)
                .env_clear()
                .env("PATH", &path)
                .env("HOME", kit.path())
                .status()
                .unwrap();
            assert!(git.success());
            let python3 = which::which("python3").expect("python3 on PATH");
            let venv = Command::new(python3)
                .args(["-m", "venv", "--without-pip"])
                .arg(root.join(".venv"))
                .status()
                .unwrap();
            assert!(venv.success());
            let out = Command::new(root.join(".venv/bin/python"))
                .args([
                    "-I",
                    "-c",
                    "import sysconfig; print(sysconfig.get_paths()['purelib'])",
                ])
                .output()
                .unwrap();
            kit.site = PathBuf::from(String::from_utf8(out.stdout).unwrap().trim());
            kit
        }

        fn set(&mut self, key: &'static str, value: OsString) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes every env mutation in the
            // crate's tests.
            unsafe { std::env::set_var(key, value) };
        }

        fn path(&self) -> PathBuf {
            self.dir.path().canonicalize().unwrap()
        }

        fn root(&self) -> PathBuf {
            self.path().join("digits")
        }

        fn spec_dir(&self) -> PathBuf {
            self.root().join("experiments/digits")
        }

        fn write(&self, rel: &str, text: &str) {
            let path = self.root().join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn read(&self, rel: &str) -> String {
            std::fs::read_to_string(self.root().join(rel)).unwrap()
        }

        /// Install a distribution's metadata into the environment.
        fn dist(&self, name: &str, version: &str) {
            let info = self.site.join(format!("{name}-{version}.dist-info"));
            std::fs::create_dir_all(&info).unwrap();
            std::fs::write(
                info.join("METADATA"),
                format!("Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"),
            )
            .unwrap();
            std::fs::write(info.join("RECORD"), "").unwrap();
        }

        fn remove_dist(&self, name: &str, version: &str) {
            std::fs::remove_dir_all(self.site.join(format!("{name}-{version}.dist-info"))).unwrap();
        }

        fn spec(&self) -> ExperimentSpec {
            spec::load_experiment(&self.spec_dir()).unwrap()
        }

        fn resolve(
            &self,
            spec: &ExperimentSpec,
            arm: Option<&ArmSpec>,
            parent: Option<&ResolvedArm>,
            freeze: Freeze,
        ) -> Result<TargetOutput, Vec<String>> {
            let dir = self.spec_dir();
            let input = TargetInput {
                spec,
                dir: &dir,
                arm,
                parent,
                freeze,
            };
            resolve(&Registry::new(), &input)
        }

        /// The first champion.
        fn champion(&self) -> ResolvedArm {
            let out = self
                .resolve(&self.spec(), None, None, Freeze::Snapshot)
                .unwrap();
            recorded("champion-0", &out)
        }
    }

    impl Drop for Kit {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: as in `set`; the lock is still held.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
            let _ = Command::new("chmod")
                .args(["-R", "u+w"])
                .arg(self.dir.path())
                .status();
        }
    }

    /// The record of arm `name` with `out`, as EX-arms writes it.
    fn recorded(name: &str, out: &TargetOutput) -> ResolvedArm {
        ResolvedArm::new(
            "digits",
            name,
            NODE_RECIPE,
            out.args.clone(),
            fingerprint(out),
            ParentRef::new("@champion"),
        )
        .with_target(Some(out.target.clone()))
    }

    fn fingerprint(out: &TargetOutput) -> String {
        arm_fingerprint(NODE_RECIPE, &out.args, &[SEED.to_string()])
    }

    /// An arm file: `body` holds its tables.
    fn arm(name: &str, parent: &str, body: &str) -> ArmSpec {
        let text = format!(
            "schema = \"blut.arm/v1\"\nname = \"{name}\"\nhypothesis = \"it is better\"\n\
             author = {{ kind = \"user\", id = \"you\" }}\n\n[parent]\nreference = \"{parent}\"\n\n\
             {body}"
        );
        spec::parse_arm(&text, name).unwrap()
    }

    fn script_arm(name: &str, file: &str, extra: &str) -> ArmSpec {
        arm(
            name,
            "@champion",
            &format!(
                "[script]\nrun = [\"python\", \"{file}\", \"{{args}}\", \"--seed\", \"{{seed}}\", \
                 \"--out\", \"{{out}}\"]\nloader = \"{file}:load_model\"\n{extra}"
            ),
        )
    }

    fn node(out: &TargetOutput) -> NodeArgs {
        serde_json::from_value(out.args.clone()).unwrap()
    }

    fn arg(out: &TargetOutput, name: &str) -> Value {
        node(out).args[name].clone()
    }

    /// The node args with the environment id, which names this machine's
    /// Python, replaced.
    fn masked(out: &TargetOutput) -> String {
        let mut args = out.args.clone();
        assert!(args["env"].as_str().unwrap().starts_with("sha256:"));
        args["env"] = json!("<env>");
        serde_json::to_string_pretty(&args).unwrap() + "\n"
    }

    /// The fixture target gives the golden node args, byte for byte, twice.
    #[test]
    fn the_target_gives_the_golden_node_args() {
        let kit = Kit::new();
        let first = kit
            .resolve(&kit.spec(), None, None, Freeze::Snapshot)
            .unwrap();
        let second = kit
            .resolve(&kit.spec(), None, None, Freeze::Snapshot)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&first.args).unwrap(),
            serde_json::to_vec(&second.args).unwrap()
        );
        let golden = fixtures().join("champion_node_args.json");
        if std::env::var_os("BLUT_BLESS").is_some() {
            std::fs::write(&golden, masked(&first)).unwrap();
        }
        assert_eq!(masked(&first), std::fs::read_to_string(golden).unwrap());
        let target = &first.target;
        assert_eq!(target.recipe, NODE_RECIPE);
        assert_eq!(target.model_stage, "exp-digits.train");
        assert_eq!(target.trial, TrialKeys::new(SEED));
        assert_eq!(target.loader.as_deref(), Some("train.py:load_model"));
        assert!(target.uses_seed);
        assert_eq!(target.code.as_deref(), Some(node(&first).code.as_str()));
        let files: Vec<String> = crate::snapshot::code::open(&node(&first).code)
            .unwrap()
            .0
            .files
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(
            files,
            [
                ".gitignore",
                "pyproject.toml",
                "score.py",
                "train.py",
                "train_v2.py",
                "uv.lock"
            ]
        );
        assert!(first.deltas.is_empty() && first.warnings.is_empty());
    }

    /// The must-have case: an edited default is what the arm trains.
    #[test]
    fn an_edited_default_is_what_the_arm_trains() {
        let kit = Kit::new();
        let champion = kit.champion();
        let edited = kit.read("train.py").replace("default=1e-3", "default=3e-4");
        kit.write("train_lr.py", &edited);
        let arm = script_arm("train-lr", "train_lr.py", "");
        let out = kit
            .resolve(&kit.spec(), Some(&arm), Some(&champion), Freeze::Snapshot)
            .unwrap();
        assert_eq!(arg(&out, "lr"), json!(0.0003));
        let row = out.deltas.iter().find(|d| d.path == "lr").unwrap();
        assert_eq!(
            (row.parent.clone(), row.arm.clone()),
            (Some(json!(0.001)), Some(json!(0.0003)))
        );
        assert!(
            out.warnings
                .iter()
                .any(|w| w == "lr 0.001 -> 0.0003 (the default in train_lr.py)"),
            "{:?}",
            out.warnings
        );
        assert_ne!(fingerprint(&out), champion.fingerprint);

        // Edited again before submit: the arm follows.
        kit.write(
            "train_lr.py",
            &edited.replace("default=3e-4", "default=1e-4"),
        );
        let again = kit
            .resolve(&kit.spec(), Some(&arm), Some(&champion), Freeze::Snapshot)
            .unwrap();
        assert_eq!(arg(&again, "lr"), json!(0.0001));

        // [set] wins over both, and its row starts from the parent's value.
        let set = script_arm("train-lr", "train_lr.py", "\n[set]\nlr = 0.01\n");
        let out = kit
            .resolve(&kit.spec(), Some(&set), Some(&champion), Freeze::Snapshot)
            .unwrap();
        assert_eq!(arg(&out, "lr"), json!(0.01));
        let row = out.deltas.iter().find(|d| d.path == "lr").unwrap();
        assert_eq!(row.origin, DeltaOrigin::Set);
        assert_eq!(row.parent, Some(json!(0.001)));
    }

    /// After the champion is a script arm, an arm with only [set] trains its
    /// program and code, and a replicate is the champion whatever changed.
    #[test]
    fn an_arm_of_a_script_champion_keeps_its_program() {
        let kit = Kit::new();
        // As in DESIGN.md, train_v2.py is written after the first champion.
        let v2 = kit.read("train_v2.py");
        std::fs::remove_file(kit.root().join("train_v2.py")).unwrap();
        let first = kit.champion();
        kit.write("train_v2.py", &v2);
        let conv = kit
            .resolve(
                &kit.spec(),
                Some(&script_arm("conv", "train_v2.py", "")),
                Some(&first),
                Freeze::Snapshot,
            )
            .unwrap();
        let code_row = conv.deltas.iter().find(|d| d.path == "code").unwrap();
        assert_eq!(code_row.origin, DeltaOrigin::Set);
        let conv = recorded("conv", &conv);

        let wide = arm("wide", "@champion", "[set]\nwidth = 256\n");
        let out = kit
            .resolve(&kit.spec(), Some(&wide), Some(&conv), Freeze::Snapshot)
            .unwrap();
        let (now, then) = (
            node(&out),
            serde_json::from_value::<NodeArgs>(conv.args.clone()).unwrap(),
        );
        assert_eq!(now.run, then.run);
        assert_eq!(now.run[1], "train_v2.py");
        assert_eq!(now.code, then.code);
        assert_eq!(now.args["width"], json!(256));
        assert!(
            out.deltas.iter().all(|d| d.path == "width"),
            "{:?}",
            out.deltas
        );

        for rel in [
            "train.py",
            "train_v2.py",
            "score.py",
            "pyproject.toml",
            "uv.lock",
        ] {
            let text = kit.read(rel);
            kit.write(rel, &format!("{text}\n# edited\n"));
        }
        kit.write("data/train.npz", "new images\n");
        let replicate = kit
            .resolve(&kit.spec(), None, Some(&conv), Freeze::Parent)
            .unwrap();
        assert_eq!(fingerprint(&replicate), conv.fingerprint);
        assert_eq!(replicate.target, conv.target.clone().unwrap());

        // The edit on disk is named, with the way to try it.
        let out = kit
            .resolve(&kit.spec(), Some(&wide), Some(&conv), Freeze::Snapshot)
            .unwrap();
        assert!(
            out.warnings
                .iter()
                .any(|w| w.contains("train_v2.py changed since conv")
                    && w.contains("--script train_v2.py")),
            "{:?}",
            out.warnings
        );
    }

    /// Equal across seeds and needs; different for one byte of code, the
    /// environment, the data and an argument.
    #[test]
    fn the_fingerprint_covers_code_env_data_and_args() {
        let kit = Kit::new();
        let spec = kit.spec();
        let base = kit.resolve(&spec, None, None, Freeze::Snapshot).unwrap();
        let fp = fingerprint(&base);
        let mut seeded = base.args.clone();
        seeded["seed"] = json!(3);
        assert_eq!(
            arm_fingerprint(NODE_RECIPE, &seeded, &[SEED.to_string()]),
            fp
        );
        let champion = recorded("champion-0", &base);
        let needs = |vram: &str| {
            let a = arm(
                "n",
                "@champion",
                &format!("[script]\nneeds = \"gpu=1,vram={vram}\"\n"),
            );
            fingerprint(
                &kit.resolve(&spec, Some(&a), Some(&champion), Freeze::Snapshot)
                    .unwrap(),
            )
        };
        assert_eq!(needs("1G"), needs("2G"));

        let fp_now =
            |kit: &Kit| fingerprint(&kit.resolve(&spec, None, None, Freeze::Snapshot).unwrap());
        let code = kit.read("train.py");
        kit.write("train.py", &format!("{code} "));
        assert_ne!(fp_now(&kit), fp);
        kit.write("train.py", &code);
        assert_eq!(fp_now(&kit), fp);

        kit.dist("einops", "0.8.0");
        assert_ne!(fp_now(&kit), fp);
        kit.remove_dist("einops", "0.8.0");
        assert_eq!(fp_now(&kit), fp);

        kit.write("data/train.npz", "other images\n");
        assert_ne!(fp_now(&kit), fp);
        kit.write(
            "data/train.npz",
            &std::fs::read_to_string(fixtures().join("digits/data/train.npz")).unwrap(),
        );
        assert_eq!(fp_now(&kit), fp);

        let wide = arm("wide", "@champion", "[set]\nwidth = 64\n");
        let out = kit
            .resolve(&spec, Some(&wide), Some(&champion), Freeze::Snapshot)
            .unwrap();
        assert_ne!(fingerprint(&out), fp);
    }

    /// A recipe champion: the script arm runs as the recipe `node`, from the
    /// script's own defaults.
    #[test]
    fn a_script_arm_of_a_recipe_champion_uses_the_script_defaults() {
        let kit = Kit::new();
        let mut spec = kit.spec();
        spec.target = None;
        spec.recipe = "toy_train".to_string();
        spec.model_stage = "train".to_string();
        let champion = ResolvedArm::new(
            "digits",
            "champion-0",
            "toy_train",
            json!({"lr": 0.5, "width": 4}),
            "f".repeat(64),
            ParentRef::new("job:1"),
        );
        let full = script_arm(
            "conv",
            "train_v2.py",
            "\n[script.args]\nlr = 0.001\nsteps = 3000\nwidth = 128\n",
        );
        let out = kit
            .resolve(&spec, Some(&full), Some(&champion), Freeze::Snapshot)
            .unwrap();
        assert_eq!(out.target.recipe, NODE_RECIPE);
        assert_eq!(out.target.model_stage, "exp-digits.train");
        let args = node(&out).args;
        assert_eq!(
            Value::Object(args),
            json!({"lr": 0.001, "steps": 3000, "width": 128})
        );
        assert!(
            out.warnings.iter().any(
                |w| w == "parent @champion is a recipe; its arguments do not apply to a script"
            ),
            "{:?}",
            out.warnings
        );
        let bare = arm("bare", "@champion", "[set]\nlr = 0.1\n");
        let errors = kit
            .resolve(&spec, Some(&bare), Some(&champion), Freeze::Snapshot)
            .unwrap_err();
        assert!(errors[0].contains("needs a [script] table"), "{errors:?}");
    }

    #[test]
    fn set_names_trial_keys_flags_and_dropped_arguments() {
        let kit = Kit::new();
        let spec = kit.spec();
        let champion = kit.champion();
        let refused = |body: &str| {
            kit.resolve(
                &spec,
                Some(&arm("x", "@champion", body)),
                Some(&champion),
                Freeze::Snapshot,
            )
            .unwrap_err()
            .join("\n")
        };
        let typo = refused("[set]\nwidht = 64\n");
        assert!(typo.contains("widht") && typo.contains("width"), "{typo}");
        let seed = refused("[set]\nseed = 3\n");
        assert!(
            seed.contains("`seed`") && seed.contains("each trial sets it"),
            "{seed}"
        );
        // Built here: the arm reader does not take a full declaration under
        // [script.args] yet (an inline table there fails to parse).
        let mut flag = arm("x", "@champion", "[set]\namp = false\n");
        flag.script = Some(ArmScript::new().with_args(BTreeMap::from([(
            "amp".to_string(),
            blut_types::cookbook::ArgDecl::new(ArgType::Bool).with_default(Some(json!(true))),
        )])));
        let amp = kit
            .resolve(&spec, Some(&flag), Some(&champion), Freeze::Snapshot)
            .unwrap_err()
            .join("\n");
        assert!(amp.contains("amp = false cannot reach train.py"), "{amp}");
        assert!(amp.contains("off = \"--no-amp\""), "{amp}");

        let mut parent = champion.clone();
        parent.args["args"]["momentum"] = json!(0.9);
        let out = kit
            .resolve(
                &spec,
                Some(&arm("x", "@champion", "[set]\nwidth = 64\n")),
                Some(&parent),
                Freeze::Snapshot,
            )
            .unwrap();
        assert!(node(&out).args.get("momentum").is_none());
        assert!(
            out.warnings
                .iter()
                .any(|w| w
                    == "`momentum` of champion-0 is not an argument of train.py; it is dropped"),
            "{:?}",
            out.warnings
        );
    }

    #[test]
    fn a_script_without_a_seed_does_not_use_one() {
        let kit = Kit::new();
        kit.write(
            "noseed.py",
            "import argparse\np = argparse.ArgumentParser()\np.add_argument('--out')\n\
             a = p.parse_args()\n\n\ndef load_model(path):\n    return path\n",
        );
        let mut spec = kit.spec();
        let target = spec.target.as_mut().unwrap();
        target.decl.run = ["python", "noseed.py", "{args}", "--out", "{out}"]
            .map(String::from)
            .to_vec();
        target.decl.args.clear();
        target.decl.smoke.clear();
        let out = kit.resolve(&spec, None, None, Freeze::Snapshot).unwrap();
        assert!(!out.target.uses_seed);
    }

    /// A regenerated data file, a new torch and a test file used for
    /// training each give one line; an unchanged arm gives none.
    #[test]
    fn changed_and_cautions_name_one_line_each() {
        let kit = Kit::new();
        kit.dist("torch", "2.9.0");
        let spec = kit.spec();
        let champion = kit.champion();
        let suite = SuitePins::new("score.py:score").with_data(vec![
            crate::snapshot::data::pin(&kit.root(), "data/test.npz").unwrap(),
        ]);
        let same = recorded(
            "same",
            &kit.resolve(
                &spec,
                Some(&arm("same", "@champion", "[set]\nwidth = 64\n")),
                Some(&champion),
                Freeze::Snapshot,
            )
            .unwrap(),
        );
        assert_eq!(changed(&same, &champion), Vec::<String>::new());
        assert_eq!(cautions(&same, &suite), Vec::<String>::new());

        kit.write("data/train.npz", "regenerated\n");
        let data = recorded(
            "data",
            &kit.resolve(
                &spec,
                Some(&arm("data", "@champion", "[set]\nwidth = 64\n")),
                Some(&champion),
                Freeze::Snapshot,
            )
            .unwrap(),
        );
        assert_eq!(changed(&data, &champion), ["data/train.npz"]);

        kit.write(
            "data/train.npz",
            &std::fs::read_to_string(fixtures().join("digits/data/train.npz")).unwrap(),
        );
        kit.remove_dist("torch", "2.9.0");
        kit.dist("torch", "2.10.0");
        let torch = kit
            .resolve(
                &spec,
                Some(&arm("torch", "@champion", "[set]\nwidth = 64\n")),
                Some(&champion),
                Freeze::Snapshot,
            )
            .unwrap();
        let row = torch.deltas.iter().find(|d| d.path == "env").unwrap();
        assert_eq!(row.arm, Some(json!("torch 2.9.0 -> 2.10.0")));
        assert_eq!(
            changed(&recorded("torch", &torch), &champion),
            ["torch 2.9.0 -> 2.10.0"]
        );

        let leak = recorded(
            "leak",
            &kit.resolve(
                &spec,
                Some(&arm(
                    "leak",
                    "@champion",
                    "[script]\ndata = [\"data/test.npz\"]\n",
                )),
                Some(&champion),
                Freeze::Snapshot,
            )
            .unwrap(),
        );
        assert_eq!(
            cautions(&leak, &suite),
            ["data/test.npz was given to training and to scoring"]
        );
    }

    /// Offline, nothing is copied and no interpreter runs: the planted
    /// interpreter would leave a mark.
    #[test]
    fn offline_runs_nothing_and_is_unfrozen() {
        let kit = Kit::new();
        let marker = kit.path().join("ran");
        let planted = kit.root().join(".venv/bin/python");
        std::fs::remove_file(&planted).unwrap();
        std::fs::write(&planted, format!("#!/bin/sh\ntouch {}\n", marker.display())).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&planted, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = kit
            .resolve(&kit.spec(), None, None, Freeze::Offline)
            .unwrap();
        assert!(!marker.exists(), "the interpreter ran");
        assert!(!kit.path().join("store").exists(), "a snapshot was taken");
        assert_eq!(
            (out.target.code.clone(), out.target.env.clone()),
            (None, None)
        );
        // Placeholders the node stage refuses, so it can never be queued.
        let args = node(&out);
        assert_eq!(args.code, "unfrozen:code");
        assert_eq!(args.env.as_deref(), Some("unfrozen:env"));
        assert_eq!(args.data[0].sha256, "unfrozen:data");
        // The planted interpreter does run when a snapshot is asked for.
        assert!(
            kit.resolve(&kit.spec(), None, None, Freeze::Snapshot)
                .is_err()
        );
        assert!(marker.exists());
    }
}
