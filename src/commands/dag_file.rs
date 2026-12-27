// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The command DAG TOML (#137): a file of command nodes and their
//! dependencies, lowered to a PlanSpec of command stages.
//!
//! ```toml
//! version = 1
//!
//! [defaults]                       # optional; every key is optional
//! cwd = "."                        # relative to the file's directory
//! env = { RUST_LOG = "info" }
//! env_pass = ["GITHUB_TOKEN"]      # names only; values come from the caller
//! needs = "cpu=2,ram=4G"
//! timeout = "30m"
//! retry = 2                        # attempts, including the first
//!
//! [[node]]
//! id = "build"                     # [a-z0-9_-]+, unique
//! run = ["cargo", "build", "--release"]
//! outputs = ["target/release/app"]
//!
//! [[node]]
//! id = "test"
//! sh = "cargo test 2>&1 | tee test.log"
//! after = ["build"]
//! inputs = ["target/release/app"]
//! ```
//!
//! A node gives exactly one of `run` (argv) and `sh` (a `/bin/sh -c`
//! script). Its other keys are `after`, `needs`, `launch`, `cache`,
//! `timeout`, `retry`, `inputs`, `outputs`, `env`, `env_pass`, `toolchain`,
//! `label`, `effect`, `cwd`, `success_codes`, `checkpoint` (true gives the
//! command a checkpoint directory that a retry finds again) and
//! `preemptible` (true lets a GPU node give its GPU back by checkpointing
//! and exiting when a participation profile takes the GPU, then resume;
//! needs `checkpoint`) and `drain` (true says the command can also stop at
//! its next checkpoint when asked, CONTRACT.md §13; needs `preemptible`)
//! and `sync` (`"git"` sends the committed tree of the git checkout holding
//! `cwd` to the same path on an SSH host the node is placed on, before it
//! runs there; docs/GENERAL_RUNNER.md, "Placement").
//! A node's `env` adds to the default `env`, its `env_pass` to the default
//! `env_pass`; its `needs`, `timeout`, `retry`, `cwd`, `checkpoint`,
//! `preemptible`, `drain` and `sync` replace the defaults.
//!
//! Lowering refuses, naming the node and its line: a missing or unsupported
//! `version`, an unknown key, a bad or duplicate id, an `after` id that names
//! no node, a dependency cycle, and `effect = "pure"`. Nodes are ordered
//! topologically, in file order where the graph allows, so a node's index in
//! the plan (and in its log directory, `logs/<idx>-command/`) is its position
//! in that order.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use blut_types::admission::{CachePolicy, NodeLaunch, ResourceNeeds};
use blut_types::semantics::Effect;
use serde::Deserialize;
use toml::Spanned;

use super::spec::{CommandSpec, TreeSync};
use super::stage::{CommandGpuStage, CommandStage};
use crate::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use crate::framework::retry::{Backoff, RetryOn, RetryPolicy, StageTimeout};
use crate::framework::stage::Stage;

/// The DAG file format version this build reads.
pub const DAG_FILE_VERSION: i64 = 1;

/// How long after a node's `timeout` (the soft limit, which cancels it) the
/// hard limit drops it.
pub const HARD_TIMEOUT_GRACE: Duration = Duration::from_secs(30);

/// The PlanSpec name [`lower_toml`] gives a DAG; [`lower_file`] uses the file
/// name instead.
const DEFAULT_PLAN_NAME: &str = "command-dag";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DagFile {
    version: Option<i64>,
    #[serde(default)]
    defaults: Defaults,
    #[serde(default)]
    node: Vec<NodeToml>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Defaults {
    needs: Option<String>,
    timeout: Option<String>,
    retry: Option<toml::Value>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    env_pass: Vec<String>,
    cwd: Option<String>,
    checkpoint: Option<bool>,
    preemptible: Option<bool>,
    drain: Option<bool>,
    sync: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeToml {
    id: Spanned<String>,
    run: Option<Vec<String>>,
    sh: Option<String>,
    #[serde(default)]
    after: Vec<Spanned<String>>,
    needs: Option<String>,
    launch: Option<String>,
    cache: Option<String>,
    timeout: Option<String>,
    retry: Option<toml::Value>,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    outputs: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    env_pass: Vec<String>,
    #[serde(default)]
    toolchain: Vec<String>,
    label: Option<String>,
    effect: Option<String>,
    cwd: Option<String>,
    success_codes: Option<Vec<i32>>,
    checkpoint: Option<bool>,
    preemptible: Option<bool>,
    drain: Option<bool>,
    sync: Option<String>,
}

/// 1-based line of byte `offset` in `text`.
fn line_of(text: &str, offset: usize) -> usize {
    text[..offset.min(text.len())].matches('\n').count() + 1
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// `path` without `.` components and with `..` applied, lexically.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(component);
                }
            }
            other => out.push(other),
        }
    }
    out
}

fn parse_timeout(text: &str) -> Result<StageTimeout> {
    let soft = crate::human_duration::parse(text).map_err(|e| anyhow!("timeout '{text}': {e}"))?;
    if soft.is_zero() {
        bail!("timeout '{text}' must be longer than zero");
    }
    Ok(StageTimeout {
        soft: Some(soft),
        hard: Some(soft.saturating_add(HARD_TIMEOUT_GRACE)),
    })
}

fn parse_retry(value: &toml::Value) -> Result<RetryPolicy> {
    let policy = match value {
        toml::Value::Integer(n) => {
            let attempts = u32::try_from(*n)
                .map_err(|_| anyhow!("retry = {n}: give the number of attempts (at least 1)"))?;
            RetryPolicy {
                max_attempts: attempts,
                backoff: Backoff::None,
                retry_on: RetryOn::Transient,
            }
        }
        toml::Value::Table(_) => value
            .clone()
            .try_into::<RetryPolicy>()
            .map_err(|e| anyhow!("retry: {e}"))?,
        other => bail!(
            "retry must be a number of attempts or a table, got {}",
            other.type_str()
        ),
    };
    if policy.max_attempts == 0 {
        bail!("retry: max_attempts must be at least 1 (it counts the first attempt)");
    }
    Ok(policy)
}

fn parse_effect(text: &str) -> Result<Effect> {
    match text {
        "idempotent" => Ok(Effect::Idempotent),
        "at_least_once" => Ok(Effect::AtLeastOnce),
        "at_most_once" => Ok(Effect::AtMostOnce),
        "pure" => bail!(
            "effect = \"pure\" is not allowed for a command: a command writes files, and a \
             pure node that nothing consumes may be dropped from the plan"
        ),
        other => bail!("unknown effect '{other}' (idempotent, at_least_once or at_most_once)"),
    }
}

fn parse_cache(text: &str) -> Result<CachePolicy> {
    match text {
        "auto" => Ok(CachePolicy::Auto),
        "never" => Ok(CachePolicy::Never),
        other => bail!("unknown cache policy '{other}' (auto or never)"),
    }
}

fn parse_needs(text: &str) -> Result<ResourceNeeds> {
    text.parse::<ResourceNeeds>()
        .map_err(|e| anyhow!("needs '{text}': {e}"))
}

/// Lower a command DAG TOML document to a PlanSpec named `command-dag`.
/// Relative paths in it are resolved against `base_dir` (itself resolved
/// against the current directory when relative).
pub fn lower_toml(text: &str, base_dir: &Path) -> Result<PlanSpec> {
    let base_dir = if base_dir.is_absolute() {
        base_dir.to_path_buf()
    } else {
        std::env::current_dir()
            .context("resolve the DAG file's directory")?
            .join(base_dir)
    };
    let file: DagFile = toml::from_str(text).map_err(|e| anyhow!("{e}"))?;
    match file.version {
        None => bail!("missing `version = {DAG_FILE_VERSION}` at the top of the file"),
        Some(DAG_FILE_VERSION) => {}
        Some(other) => {
            bail!("unsupported version {other}: this blut reads version {DAG_FILE_VERSION}")
        }
    }
    if file.node.is_empty() {
        bail!("no [[node]] entries: nothing to run");
    }
    let defaults = &file.defaults;
    let default_needs = defaults
        .needs
        .as_deref()
        .map(parse_needs)
        .transpose()
        .context("[defaults]")?;
    let default_timeout = defaults
        .timeout
        .as_deref()
        .map(parse_timeout)
        .transpose()
        .context("[defaults]")?;
    let default_retry = defaults
        .retry
        .as_ref()
        .map(parse_retry)
        .transpose()
        .context("[defaults]")?;

    // Ids: well-formed and unique.
    let mut index: HashMap<&str, usize> = HashMap::new();
    for (i, node) in file.node.iter().enumerate() {
        let id = node.id.get_ref().as_str();
        let line = line_of(text, node.id.span().start);
        if !valid_id(id) {
            bail!("node id '{id}' (line {line}) must match [a-z0-9_-]+");
        }
        if let Some(&first) = index.get(id) {
            let first_line = line_of(text, file.node[first].id.span().start);
            bail!("duplicate node id '{id}' (lines {first_line} and {line})");
        }
        index.insert(id, i);
    }

    // Dependencies, in `after` order.
    let n = file.node.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in file.node.iter().enumerate() {
        let id = node.id.get_ref();
        for after in &node.after {
            let name = after.get_ref().as_str();
            let line = line_of(text, after.span().start);
            let Some(&p) = index.get(name) else {
                bail!("node '{id}' (line {line}): after = '{name}' names no node");
            };
            if p == i {
                bail!("node '{id}' (line {line}) lists itself in `after`");
            }
            if preds[i].contains(&p) {
                bail!("node '{id}' (line {line}) lists '{name}' in `after` twice");
            }
            preds[i].push(p);
        }
    }
    let order = topological_order(&preds).map_err(|cycle| {
        let names: Vec<&str> = cycle
            .iter()
            .map(|&i| file.node[i].id.get_ref().as_str())
            .collect();
        anyhow!("dependency cycle: {}", names.join(" after "))
    })?;
    let mut position = vec![0u32; n];
    for (k, &i) in order.iter().enumerate() {
        position[i] = k as u32;
    }

    let mut nodes = Vec::with_capacity(n);
    let mut edges = Vec::new();
    for (k, &i) in order.iter().enumerate() {
        let node = &file.node[i];
        let id = node.id.get_ref();
        let line = line_of(text, node.id.span().start);
        let mut spec_node = lower_node(node, defaults, &base_dir, &default_needs)
            .with_context(|| format!("node '{id}' (line {line})"))?;
        if spec_node.timeout.is_none() {
            spec_node.timeout = default_timeout;
        }
        if spec_node.retry.is_none() {
            spec_node.retry = default_retry;
        }
        nodes.push(spec_node);
        edges.extend(preds[i].iter().map(|&p| (position[p], k as u32)));
    }
    Ok(PlanSpec {
        name: DEFAULT_PLAN_NAME.to_string(),
        nodes,
        edges,
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    })
}

/// Lower the DAG file at `path`: [`lower_toml`] against the file's directory,
/// with the PlanSpec named after the file.
pub fn lower_file(path: &Path) -> Result<PlanSpec> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read command DAG file {}", path.display()))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new(""));
    let mut spec = lower_toml(&text, base_dir).with_context(|| format!("{}", path.display()))?;
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        && !stem.is_empty()
    {
        spec.name = stem.to_string();
    }
    Ok(spec)
}

/// Give every command node of `spec` that declares no needs these `needs`
/// (`--needs`). A node that then needs a GPU becomes a `command_gpu` node.
pub fn apply_default_needs(spec: &mut PlanSpec, needs: &ResourceNeeds) -> Result<()> {
    for node in &mut spec.nodes {
        let is_command = node.stage == CommandStage::NAME || node.stage == CommandGpuStage::NAME;
        if !is_command || node.needs.is_some() {
            continue;
        }
        node.needs = Some(needs.clone());
        if needs.gpu.count > 0 {
            let command: CommandSpec = serde_json::from_value(node.args.clone())
                .context("decode a command node's args")?;
            let command = command.with_gpus(needs.gpu.count, needs.gpu.min_vram_mib);
            node.args = serde_json::to_value(&command)?;
            node.stage = CommandGpuStage::NAME.to_string();
        }
    }
    Ok(())
}

/// The FIFO topological order of nodes `0..n` (roots in index order, then
/// each node's dependants in index order as they become ready): the order
/// the executor computes for a plan whose nodes are already in this order,
/// so a node's plan index is its executor index. `Err` holds a cycle, each
/// node running after the next.
fn topological_order(preds: &[Vec<usize>]) -> Result<Vec<usize>, Vec<usize>> {
    let n = preds.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    for (i, ps) in preds.iter().enumerate() {
        indeg[i] = ps.len();
        for &p in ps {
            succs[p].push(i);
        }
    }
    let mut ready: VecDeque<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(i) = ready.pop_front() {
        order.push(i);
        for &s in &succs[i] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push_back(s);
            }
        }
    }
    if order.len() == n {
        return Ok(order);
    }
    // Walk unresolved predecessors from the first unresolved node until one
    // repeats: that loop is a cycle.
    let start = (0..n).find(|&i| indeg[i] > 0).unwrap_or(0);
    let mut path = vec![start];
    let mut current = start;
    loop {
        let Some(&next) = preds[current].iter().find(|&&p| indeg[p] > 0) else {
            return Err(path);
        };
        if let Some(at) = path.iter().position(|&x| x == next) {
            let mut cycle = path[at..].to_vec();
            cycle.push(next);
            return Err(cycle);
        }
        path.push(next);
        current = next;
    }
}

fn lower_node(
    node: &NodeToml,
    defaults: &Defaults,
    base_dir: &Path,
    default_needs: &Option<ResourceNeeds>,
) -> Result<SpecNode> {
    let id = node.id.get_ref().clone();
    let cwd_text = node
        .cwd
        .as_deref()
        .or(defaults.cwd.as_deref())
        .unwrap_or(".");
    let cwd = normalize(&base_dir.join(cwd_text));
    let mut command = match (&node.run, &node.sh) {
        (Some(_), Some(_)) => bail!("give one of `run` and `sh`, not both"),
        (None, None) => bail!("give the command: `run = [argv]` or `sh = \"script\"`"),
        (Some(argv), None) => CommandSpec::from_argv(id, argv.clone(), cwd),
        (None, Some(script)) => CommandSpec::from_shell(id, script.clone(), cwd),
    };
    let mut env = defaults.env.clone();
    env.extend(node.env.clone());
    let mut env_pass = defaults.env_pass.clone();
    for name in &node.env_pass {
        if !env_pass.contains(name) {
            env_pass.push(name.clone());
        }
    }
    command = command
        .with_env(env)
        .with_env_pass(env_pass)
        .with_inputs(node.inputs.clone())
        .with_outputs(node.outputs.clone())
        .with_toolchain(node.toolchain.clone())
        .with_label(node.label.clone())
        .with_checkpoint(node.checkpoint.or(defaults.checkpoint).unwrap_or(false))
        .with_preemptible(node.preemptible.or(defaults.preemptible).unwrap_or(false))
        .with_drain(node.drain.or(defaults.drain).unwrap_or(false));
    if let Some(word) = node.sync.as_deref().or(defaults.sync.as_deref()) {
        let sync = TreeSync::parse(word)
            .ok_or_else(|| anyhow!("sync '{word}': the one kind is \"git\""))?;
        command = command.with_sync(Some(sync));
    }
    if let Some(codes) = &node.success_codes {
        command = command.with_success_codes(codes.clone());
    }
    if let Some(effect) = &node.effect {
        command = command.with_effect(parse_effect(effect)?);
    }
    let needs = match &node.needs {
        Some(text) => Some(parse_needs(text)?),
        None => default_needs.clone(),
    };
    let gpu_count = needs.as_ref().map_or(0, |needs| needs.gpu.count);
    let stage = if gpu_count > 0 {
        let vram = needs.as_ref().map_or(0, |needs| needs.gpu.min_vram_mib);
        command = command.with_gpus(gpu_count, vram);
        CommandGpuStage::NAME
    } else {
        CommandStage::NAME
    };
    command.validate().map_err(|e| anyhow!("{e}"))?;

    let mut spec_node = SpecNode::new(stage, serde_json::to_value(&command)?);
    spec_node.needs = needs;
    spec_node.launch = node
        .launch
        .as_deref()
        .map(|text| {
            text.parse::<NodeLaunch>()
                .map_err(|e| anyhow!("launch '{text}': {e}"))
        })
        .transpose()?;
    spec_node.cache = node.cache.as_deref().map(parse_cache).transpose()?;
    spec_node.timeout = node.timeout.as_deref().map(parse_timeout).transpose()?;
    spec_node.retry = node.retry.as_ref().map(parse_retry).transpose()?;
    Ok(spec_node)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> PathBuf {
        std::env::temp_dir().join("blut-dag-file-test")
    }

    fn lower(text: &str) -> Result<PlanSpec> {
        lower_toml(text, &base())
    }

    fn err(text: &str) -> String {
        format!("{:#}", lower(text).expect_err("the file is refused"))
    }

    fn ids(spec: &PlanSpec) -> Vec<String> {
        spec.nodes
            .iter()
            .map(|n| n.args["node_id"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn a_small_dag_lowers_to_command_nodes_in_topological_order() {
        let spec = lower(
            r#"
version = 1

[[node]]
id = "test"
run = ["make", "test"]
after = ["build", "fetch"]

[[node]]
id = "build"
run = ["make", "all"]
after = ["fetch"]

[[node]]
id = "fetch"
run = ["git", "pull"]
"#,
        )
        .unwrap();
        assert_eq!(ids(&spec), ["fetch", "build", "test"]);
        // Edges in `after` order: test's inputs are build then fetch.
        assert_eq!(spec.edges, vec![(0, 1), (1, 2), (0, 2)]);
        assert!(spec.nodes.iter().all(|n| n.stage == "command"));
        assert_eq!(
            spec.nodes[2].args["argv"],
            serde_json::json!(["make", "test"])
        );
        assert_eq!(
            spec.nodes[1].args["argv"],
            serde_json::json!(["make", "all"])
        );
        assert_eq!(
            spec.nodes[0].args["cwd"].as_str().unwrap(),
            base().to_str().unwrap()
        );
    }

    #[test]
    fn a_shell_node_runs_under_sh_and_is_refused_on_windows() {
        let result = lower("version = 1\n[[node]]\nid = \"a\"\nsh = \"make test\"\n");
        if cfg!(windows) {
            let message = format!("{:#}", result.expect_err("no POSIX shell"));
            assert!(message.contains("POSIX shell"), "{message}");
            assert!(message.contains("node 'a' (line 3)"), "{message}");
        } else {
            let spec = result.expect("a shell node lowers");
            assert_eq!(spec.nodes[0].args["shell"], "make test");
            assert!(spec.nodes[0].args.get("argv").is_none());
        }
    }

    #[test]
    fn the_order_matches_the_executors_order() {
        // Spec order a, b, c, d with b after a and d after c: file order
        // alone (a, b, c, d) is not what a FIFO topological walk gives.
        let spec = lower(
            r#"
version = 1
[[node]]
id = "a"
run = ["true"]
[[node]]
id = "b"
run = ["true"]
after = ["a"]
[[node]]
id = "c"
run = ["true"]
[[node]]
id = "d"
run = ["true"]
after = ["c", "a"]
"#,
        )
        .unwrap();
        assert_eq!(ids(&spec), ["a", "c", "b", "d"]);
        let mut reg = crate::framework::Catalog::new();
        super::super::register(&mut reg);
        let plan = spec.compile(&reg).unwrap();
        let order = plan.topo_order().unwrap();
        assert_eq!(
            order,
            (0..4).collect::<Vec<_>>(),
            "plan index == executor index"
        );
    }

    #[test]
    fn unknown_keys_are_refused_with_their_line() {
        let message =
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\ncolour = \"red\"\n");
        assert!(message.contains("colour"), "{message}");
        assert!(message.contains("line 5"), "{message}");
        let message = err("version = 1\nnodes = []\n");
        assert!(message.contains("nodes"), "{message}");
        let message = err(
            "version = 1\n[defaults]\nshell = \"bash\"\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n",
        );
        assert!(message.contains("shell"), "{message}");
    }

    #[test]
    fn cycles_unknown_ids_and_bad_ids_are_refused() {
        let message = err(r#"
version = 1
[[node]]
id = "a"
run = ["true"]
after = ["b"]
[[node]]
id = "b"
run = ["true"]
after = ["a"]
"#);
        assert!(message.contains("dependency cycle"), "{message}");
        assert!(
            message.contains("a after b after a") || message.contains("b after a after b"),
            "{message}"
        );

        let message =
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nafter = [\"nope\"]\n");
        assert!(message.contains("'nope' names no node"), "{message}");
        assert!(message.contains("line 5"), "{message}");

        let message = err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nafter = [\"a\"]\n");
        assert!(message.contains("itself"), "{message}");

        let message = err("version = 1\n[[node]]\nid = \"Build\"\nrun = [\"true\"]\n");
        assert!(message.contains("[a-z0-9_-]+"), "{message}");

        let message = err(
            "version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n",
        );
        assert!(
            message.contains("duplicate node id 'a' (lines 3 and 6)"),
            "{message}"
        );
    }

    #[test]
    fn the_version_is_required_and_pure_is_refused() {
        assert!(err("[[node]]\nid = \"a\"\nrun = [\"true\"]\n").contains("missing `version = 1`"));
        assert!(err("version = 2\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n").contains("version 2"));
        let message =
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\neffect = \"pure\"\n");
        assert!(message.contains("\"pure\" is not allowed"), "{message}");
        assert!(message.contains("node 'a' (line 3)"), "{message}");
        assert!(err("version = 1\n").contains("no [[node]]"));
        assert!(
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nsh = \"true\"\n")
                .contains("not both")
        );
    }

    #[test]
    fn a_gpu_need_makes_a_command_gpu_node() {
        let spec = lower(
            r#"
version = 1
[defaults]
needs = "cpu=1,ram=1G"
[[node]]
id = "train"
run = ["python", "train.py"]
needs = "cpu=4,ram=16G,gpu=2,vram=10G"
[[node]]
id = "report"
run = ["true"]
after = ["train"]
"#,
        )
        .unwrap();
        assert_eq!(spec.nodes[0].stage, "command_gpu");
        assert_eq!(spec.nodes[0].args["gpus"], 2);
        assert_eq!(spec.nodes[0].args["gpu_vram_mib"], 10240);
        assert_eq!(spec.nodes[0].needs.as_ref().unwrap().gpu.count, 2);
        assert_eq!(spec.nodes[1].stage, "command");
        assert_eq!(
            spec.nodes[1].needs.as_ref().unwrap().cpu_millis,
            1000,
            "the default needs apply"
        );

        let mut plain = lower("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n").unwrap();
        let needs: ResourceNeeds = "gpu=1".parse().unwrap();
        apply_default_needs(&mut plain, &needs).unwrap();
        assert_eq!(plain.nodes[0].stage, "command_gpu");
        assert_eq!(plain.nodes[0].args["gpus"], 1);
    }

    #[test]
    fn preemptible_reaches_the_node_and_needs_checkpoint() {
        let spec = lower(
            "version = 1\n[defaults]\ncheckpoint = true\npreemptible = true\n\
             [[node]]\nid = \"train\"\nrun = [\"t\"]\nneeds = \"gpu=1\"\n\
             [[node]]\nid = \"eval\"\nrun = [\"e\"]\npreemptible = false\n",
        )
        .unwrap();
        assert_eq!(spec.nodes[0].args["preemptible"], true);
        assert_eq!(spec.nodes[0].args["checkpoint"], true);
        assert!(
            spec.nodes[1].args.get("preemptible").is_none(),
            "false stays out of the args, and out of the cache key: {}",
            spec.nodes[1].args
        );
        let err = lower("version = 1\n[[node]]\nid = \"t\"\nrun = [\"t\"]\npreemptible = true\n")
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("preemptible needs checkpoint = true"),
            "{err:#}"
        );
    }

    #[test]
    fn drain_reaches_the_node_and_needs_preemptible() {
        let spec = lower(
            "version = 1\n[defaults]\ncheckpoint = true\npreemptible = true\ndrain = true\n\
             [[node]]\nid = \"train\"\nrun = [\"t\"]\nneeds = \"gpu=1\"\n\
             [[node]]\nid = \"eval\"\nrun = [\"e\"]\ndrain = false\n",
        )
        .unwrap();
        assert_eq!(spec.nodes[0].args["drain"], true);
        assert!(
            spec.nodes[1].args.get("drain").is_none(),
            "false stays out of the args, and out of the cache key: {}",
            spec.nodes[1].args
        );
        let err = lower(
            "version = 1\n[[node]]\nid = \"t\"\nrun = [\"t\"]\ncheckpoint = true\ndrain = true\n",
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("drain needs preemptible = true"),
            "{err:#}"
        );
    }

    #[test]
    fn timeout_and_retry_map_to_the_node_policies() {
        let spec = lower(
            r#"
version = 1
[defaults]
timeout = "10m"
retry = 2
[[node]]
id = "a"
run = ["true"]
[[node]]
id = "b"
run = ["true"]
timeout = "90s"
retry = { max_attempts = 4, backoff = "None", retry_on = "AllErrors" }
"#,
        )
        .unwrap();
        let a = &spec.nodes[0];
        assert_eq!(
            a.timeout,
            Some(StageTimeout {
                soft: Some(Duration::from_secs(600)),
                hard: Some(Duration::from_secs(630)),
            })
        );
        assert_eq!(
            a.retry,
            Some(RetryPolicy {
                max_attempts: 2,
                backoff: Backoff::None,
                retry_on: RetryOn::Transient,
            })
        );
        let b = &spec.nodes[1];
        assert_eq!(b.timeout.unwrap().soft, Some(Duration::from_secs(90)));
        assert_eq!(b.timeout.unwrap().hard, Some(Duration::from_secs(120)));
        assert_eq!(b.retry.unwrap().max_attempts, 4);
        assert_eq!(b.retry.unwrap().retry_on, RetryOn::AllErrors);

        assert!(
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\ntimeout = \"30\"\n")
                .contains("unit")
        );
        assert!(
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nretry = 0\n")
                .contains("at least 1")
        );
    }

    #[test]
    fn defaults_merge_into_each_node() {
        let spec = lower(
            r#"
version = 1
[defaults]
cwd = "work/../src"
env = { A = "1", B = "2" }
env_pass = ["TOKEN"]
[[node]]
id = "a"
run = ["true"]
env = { B = "3" }
env_pass = ["OTHER", "TOKEN"]
cache = "never"
launch = "local"
label = "a node"
"#,
        )
        .unwrap();
        let a = &spec.nodes[0];
        assert_eq!(a.args["env"], serde_json::json!({"A": "1", "B": "3"}));
        assert_eq!(a.args["env_pass"], serde_json::json!(["TOKEN", "OTHER"]));
        assert_eq!(
            a.args["cwd"].as_str().unwrap(),
            base().join("src").to_str().unwrap()
        );
        assert_eq!(a.cache, Some(CachePolicy::Never));
        assert_eq!(a.launch, Some(NodeLaunch::Local));
        assert_eq!(a.args["label"], "a node");
    }

    /// `sync = "git"`, in a node or the defaults, sends the checkout to an
    /// SSH host first; a node without it sends nothing (and moves no other
    /// node's cache key: the key is absent); another word is refused.
    #[test]
    fn sync_is_a_node_key_and_a_default() {
        let spec = lower(
            r#"
version = 1
[defaults]
sync = "git"
[[node]]
id = "a"
run = ["true"]
launch = "ssh:laptop"
"#,
        )
        .unwrap();
        assert_eq!(spec.nodes[0].args["sync"], "git");
        let spec =
            lower("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nsync = \"git\"\n").unwrap();
        assert_eq!(spec.nodes[0].args["sync"], "git");
        let spec = lower("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\n").unwrap();
        assert!(spec.nodes[0].args.get("sync").is_none());
        assert!(
            err("version = 1\n[[node]]\nid = \"a\"\nrun = [\"true\"]\nsync = \"rsync\"\n")
                .contains("sync 'rsync'")
        );
    }
}
