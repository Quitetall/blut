// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Replaces the cookbook nodes of a plan with the engine's own stages and their
//! pinned arguments. Written by package CF-catalog.
//!
//! A plan names a node as `<cookbook>.<node>` (or its short name when only one
//! installed cookbook has it). Its `args` hold the node's declared arguments
//! and `in`, which binds each input:
//!
//! ```json
//! {"stage": "tinyclf.score",
//!  "args": {"in": {"model": {"node": 0, "port": "model"}, "data": {"path": "test.csv"}}}}
//! ```
//!
//! `{"node": INDEX}` is an output of another cookbook node of the plan (its
//! model output when `port` is left out); `{"path": P}` is a file or folder,
//! relative to the folder the command runs in. The plan's edges are made from
//! `in`; an ordinary edge into or out of a cookbook node is refused, so there is
//! one way to wire an input. Kinds compare by equality. In v0.1 cookbook nodes
//! connect only to cookbook nodes.
//!
//! Each such node becomes `node`, or `node_gpu` when its needs ask for a GPU,
//! with [`NodeArgs`] as its arguments. [`lower_for_check`] runs and reads
//! nothing: the code id is the pinned one, and the environment and data are
//! `unfrozen:` placeholders that the stage refuses to run. [`lower_for_launch`]
//! probes the environment with its interpreter and pins every input and data
//! file by its digest.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use blut_types::admission::{NodeLaunch, ResourceNeeds};
use blut_types::cookbook::{
    DataPin, NODE_GPU_STAGE, NODE_STAGE, NodeArgs, NodeDecl, NodeInput, RESERVED_ARG, node_ref,
};
use serde_json::{Map, Value};

use crate::commands::node::stage::PLACEHOLDER_PREFIX;
use crate::cookbooks::install::ManifestCookbook;
use crate::framework::cookbook::{Registry, ResolvedStage};
use crate::framework::plan_spec::{PlanSpec, SpecNode};

/// `spec` ready to launch: every cookbook node is an engine stage whose
/// arguments pin its code, its environment and its inputs. A plan without
/// cookbook nodes is returned as it is.
pub fn lower_for_launch(spec: &PlanSpec, reg: &Registry) -> anyhow::Result<PlanSpec> {
    lower(spec, reg, &mut Launch::default())
}

/// The same for a check: nothing is run or copied, so the pins are
/// placeholders that no launch accepts.
pub fn lower_for_check(spec: &PlanSpec, reg: &Registry) -> anyhow::Result<PlanSpec> {
    lower(spec, reg, &mut Check)
}

/// Whether `spec` names a node of an installed cookbook.
pub fn has_cookbook_nodes(spec: &PlanSpec, reg: &Registry) -> bool {
    spec.nodes.iter().any(|node| {
        matches!(
            reg.resolve_stage(&node.stage),
            Ok(ResolvedStage::Manifest { .. })
        )
    })
}

// ── what differs between a check and a launch ───────────────────────

/// How the pins of a node are made.
trait Pins {
    /// The environment of `cookbook`'s nodes run with the interpreter
    /// `python`.
    fn env(&mut self, cookbook: &ManifestCookbook, python: &str) -> anyhow::Result<EnvPins>;
    /// The file or folder `path` (absolute).
    fn input(&mut self, path: &Path) -> anyhow::Result<String>;
    /// The data file `path` of `cookbook`, as the manifest writes it.
    fn data(&mut self, cookbook: &ManifestCookbook, path: &str) -> anyhow::Result<DataPin>;
}

/// An environment id and the import folders of the copy.
#[derive(Clone)]
struct EnvPins {
    id: String,
    pythonpath: Vec<String>,
}

/// Placeholders; nothing runs and nothing is read.
struct Check;

impl Pins for Check {
    fn env(&mut self, cookbook: &ManifestCookbook, _python: &str) -> anyhow::Result<EnvPins> {
        let mut pythonpath = vec![".".to_string()];
        if cookbook.tree.join("src").is_dir() {
            pythonpath.push("src".to_string());
        }
        Ok(EnvPins {
            id: format!("{PLACEHOLDER_PREFIX}env"),
            pythonpath,
        })
    }

    fn input(&mut self, _path: &Path) -> anyhow::Result<String> {
        Ok(format!("{PLACEHOLDER_PREFIX}data"))
    }

    fn data(&mut self, _cookbook: &ManifestCookbook, path: &str) -> anyhow::Result<DataPin> {
        Ok(DataPin::new(path, format!("{PLACEHOLDER_PREFIX}data"), 0))
    }
}

/// Real pins. One probe per cookbook and interpreter.
#[derive(Default)]
struct Launch {
    envs: HashMap<(String, String), EnvPins>,
}

impl Pins for Launch {
    fn env(&mut self, cookbook: &ManifestCookbook, python: &str) -> anyhow::Result<EnvPins> {
        let key = (cookbook.name().to_string(), python.to_string());
        if let Some(found) = self.envs.get(&key) {
            return Ok(found.clone());
        }
        let source = PathBuf::from(&cookbook.entry.source);
        let interpreter = interpreter(&source, python).with_context(|| {
            format!(
                "cookbook {}: find its interpreter `{python}`",
                cookbook.name()
            )
        })?;
        let env = crate::snapshot::env::probe(
            &interpreter,
            &source,
            &cookbook.manifest.env.allow_editable,
        )
        .with_context(|| {
            format!(
                "cookbook {}: record the environment of {}",
                cookbook.name(),
                interpreter.display()
            )
        })?;
        let pins = EnvPins {
            pythonpath: crate::snapshot::env::import_roots(&env, &source),
            id: env.id,
        };
        self.envs.insert(key, pins.clone());
        Ok(pins)
    }

    fn input(&mut self, path: &Path) -> anyhow::Result<String> {
        let text = path.to_string_lossy();
        Ok(crate::snapshot::data::pin(Path::new("/"), &text)?.sha256)
    }

    fn data(&mut self, cookbook: &ManifestCookbook, path: &str) -> anyhow::Result<DataPin> {
        crate::snapshot::data::pin(Path::new(&cookbook.entry.source), path)
            .with_context(|| format!("cookbook {}: data {path}", cookbook.name()))
    }
}

/// The interpreter `python` names for the folder `source`: a path relative
/// to it, an absolute path, or a program on PATH.
pub(crate) fn interpreter(source: &Path, python: &str) -> anyhow::Result<PathBuf> {
    if !(python.contains('/') || python.contains('\\')) {
        return which::which(python)
            .with_context(|| format!("`{python}` is not on PATH; set `[env] python`"));
    }
    let path = if let Some(rest) = python.strip_prefix("~/") {
        dirs::home_dir()
            .context("expand ~/: no home folder")?
            .join(rest)
    } else {
        source.join(python)
    };
    if !path.is_file() {
        bail!(
            "the interpreter {python} is not there ({}); create the environment, or add the \
             cookbook again with `--python`",
            path.display()
        );
    }
    Ok(path)
}

// ── lowering ────────────────────────────────────────────────────────

/// One input binding as a plan writes it.
enum Binding {
    Node { index: usize, port: Option<String> },
    Path(PathBuf),
}

fn lower(spec: &PlanSpec, reg: &Registry, pins: &mut dyn Pins) -> anyhow::Result<PlanSpec> {
    let resolved: Vec<Option<(&ManifestCookbook, &NodeDecl)>> = spec
        .nodes
        .iter()
        .map(|node| match reg.resolve_stage(&node.stage) {
            Ok(ResolvedStage::Manifest { cookbook, node }) => Some((cookbook, node)),
            _ => None,
        })
        .collect();
    for m in &spec.expansions {
        if has_cookbook_nodes(&m.template, reg) {
            bail!(
                "the map over node {} names a cookbook node; cookbook nodes cannot be \
                 mapped over in v0.1",
                m.parent
            );
        }
    }
    if resolved.iter().all(Option::is_none) {
        return Ok(spec.clone());
    }
    let label = |i: usize| format!("node {i} ({})", spec.nodes[i].stage);
    for gate in &spec.condition_gates {
        for i in [gate.condition, gate.target] {
            if resolved.get(i as usize).is_some_and(Option::is_some) {
                bail!(
                    "{} is in a condition gate; cookbook nodes cannot be gated in v0.1",
                    label(i as usize)
                );
            }
        }
    }
    for &(from, to) in &spec.edges {
        let (from, to) = (from as usize, to as usize);
        let cookbook_from = resolved.get(from).is_some_and(Option::is_some);
        let cookbook_to = resolved.get(to).is_some_and(Option::is_some);
        if cookbook_to {
            bail!(
                "the edge ({from}, {to}) goes into a cookbook node. Bind its input in \
                 `in` instead and remove the edge, as in \"args\": {{\"in\": {{\"<input>\": \
                 {{\"node\": {from}, \"port\": \"<output>\"}}}}}}"
            );
        }
        if cookbook_from {
            bail!(
                "the edge ({from}, {to}) goes from cookbook node {} into {}, which is not \
                 a cookbook node; in v0.1 cookbook nodes connect only to cookbook nodes",
                label(from),
                label(to)
            );
        }
    }

    // Where they run, refused before anything is probed or pinned.
    for (i, found) in resolved.iter().enumerate() {
        if found.is_some()
            && matches!(
                spec.nodes[i].launch,
                Some(NodeLaunch::Ssh { .. }) | Some(NodeLaunch::P2p)
            )
        {
            bail!(
                "{}: cookbook nodes run on this machine only in 0.4; remove its `launch`",
                label(i)
            );
        }
    }

    let mut nodes = spec.nodes.clone();
    let mut edges = spec.edges.clone();
    for (i, found) in resolved.iter().enumerate() {
        let Some((cookbook, decl)) = found else {
            continue;
        };
        let source = &spec.nodes[i];
        let at = label(i);
        let (args, bindings) = split_args(&source.args).map_err(|e| anyhow!("{at}: {e}"))?;

        // Inputs.
        let mut inputs = BTreeMap::new();
        let mut upstream: Vec<usize> = Vec::new();
        for (port, binding) in &bindings {
            let Some(want) = decl.inputs.get(port) else {
                bail!(
                    "{at}: node {} has no input '{port}'; its inputs are: {}",
                    node_ref(cookbook.name(), &decl.id),
                    names(decl.inputs.keys())
                );
            };
            let wired = match binding {
                Binding::Path(path) => {
                    let path = absolute(path)?;
                    NodeInput::Path {
                        sha256: pins
                            .input(&path)
                            .with_context(|| format!("{at}: input '{port}'"))?,
                        path: path.to_string_lossy().into_owned(),
                        kind: want.kind.clone(),
                    }
                }
                Binding::Node { index, port: out } => {
                    let index = *index;
                    if index >= spec.nodes.len() || index == i {
                        bail!(
                            "{at}: input '{port}' names node {index}, which is not another node \
                             of this plan ({} nodes)",
                            spec.nodes.len()
                        );
                    }
                    let Some((producer_book, producer)) = resolved[index] else {
                        bail!(
                            "{at}: input '{port}' comes from {}, which is not a cookbook node; \
                             in v0.1 cookbook nodes connect only to cookbook nodes",
                            label(index)
                        );
                    };
                    let producer_id = node_ref(producer_book.name(), &producer.id);
                    let (out_name, out_decl) = match out {
                        Some(name) => match producer.outputs.get(name) {
                            Some(found) => (name.clone(), found),
                            None => bail!(
                                "{at}: input '{port}' names output '{name}' of {producer_id}, \
                                 which has: {}",
                                names(producer.outputs.keys())
                            ),
                        },
                        None => match producer.model_output() {
                            Some((name, decl)) => (name.to_string(), decl),
                            None => bail!(
                                "{at}: input '{port}' names {producer_id} without a port, and \
                                 it has several outputs; add \"port\": one of {}",
                                names(producer.outputs.keys())
                            ),
                        },
                    };
                    if out_decl.kind != want.kind {
                        bail!(
                            "{at}: input '{port}' takes kind '{}', but output '{out_name}' of \
                             {producer_id} is '{}'",
                            want.kind,
                            out_decl.kind
                        );
                    }
                    let edge = match upstream.iter().position(|&u| u == index) {
                        Some(edge) => edge,
                        None => {
                            upstream.push(index);
                            upstream.len() - 1
                        }
                    };
                    NodeInput::Member {
                        index: edge as u32,
                        port: Some(out_name),
                        kind: want.kind.clone(),
                    }
                }
            };
            inputs.insert(port.clone(), wired);
        }
        let missing: Vec<&String> = decl
            .inputs
            .keys()
            .filter(|port| !bindings.contains_key(*port))
            .collect();
        if !missing.is_empty() {
            bail!(
                "{at}: input {} is not bound; add it to \"in\", as {{\"path\": \"<file>\"}} or \
                 {{\"node\": <index>}}",
                names(missing.into_iter())
            );
        }

        // Arguments: every declared one, the default where none is given.
        let mut values = Map::new();
        for (name, value) in &args {
            let Some(arg) = decl.args.get(name) else {
                bail!(
                    "{at}: argument '{name}' is not declared; the declared ones are: {}",
                    names(decl.args.keys())
                );
            };
            crate::cookbooks::argv::check_value(arg, value)
                .map_err(|why| anyhow!("{at}: argument '{name}': {why}"))?;
            values.insert(name.clone(), value.clone());
        }
        for (name, arg) in &decl.args {
            if values.contains_key(name) {
                continue;
            }
            match &arg.default {
                Some(default) => {
                    values.insert(name.clone(), default.clone());
                }
                None => bail!("{at}: argument '{name}' is required and has no value"),
            }
        }

        // On what it runs.
        let needs = match (&source.needs, &decl.needs) {
            (Some(needs), _) => Some(needs.clone()),
            (None, Some(text)) => Some(
                text.parse::<ResourceNeeds>()
                    .map_err(|e| anyhow!("{at}: needs '{text}': {e}"))?,
            ),
            (None, None) => None,
        };
        let gpus = needs.as_ref().map(|n| n.gpu.count).unwrap_or(0);

        let (env, pythonpath) = match cookbook.python_for(decl) {
            Some(python) => {
                let env = pins.env(cookbook, &python)?;
                (Some(env.id), env.pythonpath)
            }
            None => (None, Vec::new()),
        };
        let mut data = Vec::new();
        for path in &decl.data {
            data.push(pins.data(cookbook, path)?);
        }

        let args = NodeArgs::new(node_ref(cookbook.name(), &decl.id), &cookbook.entry.code)
            .with_env(env)
            .with_run(decl.run.clone())
            .with_call(decl.call.clone())
            .with_pythonpath(pythonpath)
            .with_args(values)
            .with_inputs(inputs)
            .with_outputs(decl.outputs.clone())
            .with_data(data)
            .with_env_pass(decl.env_pass.clone())
            .with_gpus(gpus);
        let node = &mut nodes[i];
        node.stage = if gpus > 0 { NODE_GPU_STAGE } else { NODE_STAGE }.to_string();
        node.args = serde_json::to_value(&args)?;
        node.needs = needs;
        if matches!(source.launch, Some(NodeLaunch::Auto)) {
            node.launch = Some(NodeLaunch::Local);
        }
        for producer in upstream {
            edges.push((producer as u32, i as u32));
        }
    }
    Ok(PlanSpec {
        nodes,
        edges,
        ..spec.clone()
    })
}

/// A node's declared arguments and its `in` bindings.
type SplitArgs = (Map<String, Value>, BTreeMap<String, Binding>);

/// The declared arguments of a node's `args`, and its `in` bindings.
fn split_args(args: &Value) -> Result<SplitArgs, String> {
    let mut object = match args {
        Value::Null => Map::new(),
        Value::Object(object) => object.clone(),
        other => return Err(format!("args must be an object, not {other}")),
    };
    let mut bindings = BTreeMap::new();
    if let Some(raw) = object.remove(RESERVED_ARG) {
        let Value::Object(raw) = raw else {
            return Err("\"in\" must be an object of input name to binding".to_string());
        };
        for (port, binding) in raw {
            let hint =
                "write {\"node\": <index>, \"port\": \"<output>\"} or {\"path\": \"<file>\"}";
            let Value::Object(fields) = &binding else {
                return Err(format!(
                    "input '{port}': {binding} is not a binding; {hint}"
                ));
            };
            let parsed = match (fields.get("node"), fields.get("path")) {
                (Some(node), None) => {
                    let index = node
                        .as_u64()
                        .ok_or_else(|| format!("input '{port}': node must be a node index"))?;
                    let port_name = match fields.get("port") {
                        None | Some(Value::Null) => None,
                        Some(Value::String(name)) => Some(name.clone()),
                        Some(_) => return Err(format!("input '{port}': port must be a name")),
                    };
                    if fields.keys().any(|k| k != "node" && k != "port") {
                        return Err(format!("input '{port}': unknown key in {binding}; {hint}"));
                    }
                    Binding::Node {
                        index: index as usize,
                        port: port_name,
                    }
                }
                (None, Some(Value::String(path))) if fields.len() == 1 => {
                    Binding::Path(PathBuf::from(path))
                }
                _ => {
                    return Err(format!(
                        "input '{port}': {binding} is not a binding; {hint}"
                    ));
                }
            };
            bindings.insert(port, parsed);
        }
    }
    Ok((object, bindings))
}

/// `path` made absolute against the folder the command runs in.
fn absolute(path: &Path) -> anyhow::Result<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    Ok(std::env::current_dir()
        .context("read the current folder")?
        .join(path))
}

fn names<'a>(items: impl Iterator<Item = &'a String>) -> String {
    let all: Vec<&str> = items.map(String::as_str).collect();
    if all.is_empty() {
        "none".to_string()
    } else {
        all.join(", ")
    }
}

/// A one-node plan for `blut cookbook run`: node `id` with `args` and inputs
/// bound to paths.
pub fn one_node_plan(
    id: &str,
    args: Map<String, Value>,
    inputs: &BTreeMap<String, String>,
) -> PlanSpec {
    let mut args = args;
    if !inputs.is_empty() {
        let bound: Map<String, Value> = inputs
            .iter()
            .map(|(port, path)| (port.clone(), serde_json::json!({ "path": path })))
            .collect();
        args.insert(RESERVED_ARG.to_string(), Value::Object(bound));
    }
    let mut spec: PlanSpec = serde_json::from_value(serde_json::json!({
        "name": id,
        "nodes": [],
    }))
    .expect("an empty plan spec parses");
    spec.nodes.push(SpecNode::new(id, Value::Object(args)));
    spec
}
