// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Builds the train and eval plans of a trial. Written by package EX-trial.
//!
//! Both builders are deterministic: the same [`TrialSpec`] gives the same node
//! args, and the same subject gives the same eval plan, so a retry and a
//! re-evaluation with unchanged code are cache hits (D4).
//!
//! - [`build_train_plan`] compiles the trial's recipe with the trial keys set,
//!   finds the node whose output is the model, and gives that node, and only
//!   it, the trial's host needs and hard timeout.
//! - [`build_eval_plan`] scores ONE subject per job, through the suite's
//!   recipe, or through the recipe `node` for a `score` suite.
//!
//! What the host decides (`[queue.default_needs]`, a GPU memory need filled in
//! by a preflight, the default timeout) is read by [`TrainInputs::from_host`]
//! and passed in, so [`build_train_plan_with`] reads nothing.

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::cookbook::{NODE_GPU_STAGE, NODE_RECIPE, NODE_STAGE, SmokeSpec};
use blut_types::experiment::{
    EvalSubject, ExpRecord, ExperimentSpec, PreflightOutcome, ResolvedArm, SuitePins, SuiteSpec,
    TrialMarker, TrialSpec, is_valid_seed,
};
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::ledger::{ExpLedger, ExpLedgerRead};
use crate::config::launcher::LaunchTarget;
use crate::framework::Registry;
use crate::framework::artifact::ContentHash;
use crate::framework::cache::CacheHandle;
use crate::framework::plan::{CompiledPlan, NodeId, PlanNode};
use crate::framework::resource::Resource;
use crate::framework::retry::StageTimeout;
use crate::recipes::recipe::RecipeDef;
use crate::tenant::Tenant;

/// Hex digits of the trial uid in a run name.
const RUN_UID_DIGITS: usize = 8;

// ── the trial ───────────────────────────────────────────────────────

/// The trial `marker` names, of arm `arm` of experiment `spec`, scored with
/// `suite_pins` when the suite is a `score` suite.
///
/// The recipe, the model stage, the trial keys and the host needs come from
/// the arm's own target when it has one (a script arm), else from the
/// experiment. A `node` target has the trial key `seed` and no run name, so a
/// retry and an equal trial hit the cache. The config fingerprint is the
/// marker's, else the arm's.
pub fn trial_spec(
    spec: &ExperimentSpec,
    arm: &ResolvedArm,
    marker: &TrialMarker,
    suite_pins: Option<SuitePins>,
) -> TrialSpec {
    let (recipe, model_stage, keys, needs) = match &arm.target {
        Some(target) => (
            target.recipe.clone(),
            target.model_stage.clone(),
            target.trial.clone(),
            target.needs.clone(),
        ),
        None => (
            spec.recipe.clone(),
            spec.model_stage.clone(),
            spec.trial.clone(),
            spec.needs.clone(),
        ),
    };
    let marker = if marker.config_fingerprint.is_empty() {
        marker
            .clone()
            .with_config_fingerprint(arm.fingerprint.clone())
    } else {
        marker.clone()
    };
    TrialSpec::new(
        &marker,
        recipe,
        arm.args.clone(),
        keys,
        model_stage,
        spec.suite.clone(),
    )
    .with_suite_pins(suite_pins)
    .with_needs(needs)
    .with_timeout_secs(spec.timeout_secs)
    .with_class(spec.class)
    .with_project(spec.project.clone())
    .with_priority(spec.priority)
    .with_early_stop(spec.early_stop.clone())
    .with_track(spec.track.clone())
}

/// `<arm>-s<seed>-<uid8>`: the run name of a trial. It is the same for every
/// retry of the trial and differs between trials: the uid covers the tenant,
/// the trial id and the config fingerprint, so a revised arm with the same
/// name and seed does not write over the earlier run.
pub fn run_name(spec: &TrialSpec) -> String {
    let mut hash = Sha256::new();
    for part in [
        "blut.trial-run.v1",
        spec.tenant.as_str(),
        spec.trial_id.as_str(),
        spec.config_fingerprint.as_str(),
    ] {
        hash.update(part.as_bytes());
        hash.update([0u8]);
    }
    let hex: String = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{}-s{}-{}", spec.arm, spec.seed, &hex[..RUN_UID_DIGITS])
}

/// The recipe arguments of a trial: the arm's, then `trial.fixed`, then the
/// seed and the run name. The trial keys are set last, so neither an arm nor
/// a fixed value can choose the seed.
pub fn trial_args(spec: &TrialSpec) -> Result<Value> {
    if !is_valid_seed(spec.seed) {
        bail!(
            "trial {}: seed {} is above {}",
            spec.trial_id,
            spec.seed,
            i64::MAX
        );
    }
    let keys = &spec.trial_keys;
    if keys.seed_arg.is_empty() {
        bail!("trial {}: the trial keys name no seed_arg", spec.trial_id);
    }
    let mut args = match &spec.args {
        Value::Object(map) => Value::Object(map.clone()),
        Value::Null => Value::Object(Map::new()),
        other => bail!(
            "trial {}: the arm's arguments are {}, not a table",
            spec.trial_id,
            kind_of(other)
        ),
    };
    for (path, value) in &keys.fixed {
        set_path(&mut args, path, value.clone())
            .with_context(|| format!("trial {}: trial.fixed", spec.trial_id))?;
    }
    set_path(&mut args, &keys.seed_arg, json!(spec.seed))
        .with_context(|| format!("trial {}: seed_arg", spec.trial_id))?;
    if let Some(run_arg) = keys.run_arg.as_deref().filter(|arg| !arg.is_empty()) {
        set_path(&mut args, run_arg, json!(run_name(spec)))
            .with_context(|| format!("trial {}: run_arg", spec.trial_id))?;
    }
    Ok(args)
}

// ── the train plan ──────────────────────────────────────────────────

/// What the host adds to a train plan. [`TrainInputs::new`] adds nothing.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrainInputs {
    /// `[queue.default_needs]` for the trial's class. A launch gives them to
    /// every node that declares no needs, so they decide a GPU count.
    pub default_needs: Option<ResourceNeeds>,
    /// The GPU memory a preflight measured for this config, in MiB.
    pub vram_mib_filled: Option<u64>,
    /// The hard timeout of the model node when the trial sets none, in
    /// seconds (EX-budget's default).
    pub default_timeout_secs: Option<u64>,
}

impl TrainInputs {
    /// Nothing from the host.
    pub fn new() -> Self {
        Self::default()
    }

    /// With `[queue.default_needs]` for the trial's class.
    pub fn with_default_needs(mut self, default_needs: Option<ResourceNeeds>) -> Self {
        self.default_needs = default_needs;
        self
    }

    /// With the GPU memory a preflight filled in.
    pub fn with_vram_mib_filled(mut self, vram_mib_filled: Option<u64>) -> Self {
        self.vram_mib_filled = vram_mib_filled;
        self
    }

    /// With the default hard timeout.
    pub fn with_default_timeout_secs(mut self, default_timeout_secs: Option<u64>) -> Self {
        self.default_timeout_secs = default_timeout_secs;
        self
    }

    /// What this host says for `spec`: `[queue.default_needs]` of the trial's
    /// class from `broker.toml`, and the GPU memory of the newest passed or
    /// partial preflight of its config in the experiment ledger. The default
    /// timeout is left to the caller (EX-budget).
    pub fn from_host(spec: &TrialSpec) -> Result<Self> {
        let cfg = crate::config::broker::load().map_err(|e| anyhow!("{e}"))?;
        let class = spec.class.unwrap_or(QueueClass::Batch);
        let ledger = ExpLedger::at(ExpLedger::default_path().map_err(|e| anyhow!("{e}"))?);
        let read = ledger
            .read()
            .map_err(|e| anyhow!("read {}: {e}", ledger.path().display()))?;
        Ok(Self::new()
            .with_default_needs(cfg.queue.default_needs(class).cloned())
            .with_vram_mib_filled(filled_vram(
                &read,
                &spec.tenant,
                &spec.exp,
                &spec.config_fingerprint,
            )))
    }
}

/// The GPU memory filled in by the newest `Passed` or `Partial` preflight of
/// config `fingerprint` of `exp` in `tenant`, in MiB.
pub fn filled_vram(
    read: &ExpLedgerRead,
    tenant: &str,
    exp: &str,
    fingerprint: &str,
) -> Option<u64> {
    let tenant = super::spec::tenant_key(tenant);
    read.records.iter().rev().find_map(|record| match record {
        ExpRecord::PreflightRecorded(found)
            if found.experiment == exp
                && super::spec::tenant_key(&found.tenant) == tenant
                && found.record.config_fingerprint == fingerprint
                && matches!(
                    found.record.outcome,
                    PreflightOutcome::Passed | PreflightOutcome::Partial { .. }
                ) =>
        {
            Some(found.record.vram_mib_filled)
        }
        _ => None,
    })?
}

/// One node of a train plan, as a budget sees it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NodeWorkload {
    /// Its place in the plan's topological order: the index a job's stage
    /// directory and events carry.
    pub node_idx: u32,
    /// Its label, else its stage name: the `broker::history` workload key.
    pub workload: String,
    /// The GPUs it asks for, after `[queue.default_needs]`.
    pub gpu_count: u32,
    /// Its hard timeout, serialized in seconds.
    #[serde(rename = "timeout_secs", serialize_with = "ser_secs")]
    pub timeout: Option<Duration>,
}

/// The train plan of a trial.
#[non_exhaustive]
pub struct TrainPlan {
    /// The plan.
    pub plan: CompiledPlan,
    /// The node whose output is the model, by topological index (what
    /// `trial.json` records).
    pub model_node: u32,
    /// Every node, in topological order.
    pub workloads: Vec<NodeWorkload>,
}

/// The train plan of `spec`, with what this host adds
/// ([`TrainInputs::from_host`]).
pub fn build_train_plan(reg: &Registry, spec: &TrialSpec) -> Result<TrainPlan> {
    build_train_plan_with(reg, spec, &TrainInputs::from_host(spec)?)
}

/// The train plan of `spec`, with `inputs` from the host. It reads nothing.
///
/// - The recipe is compiled with [`trial_args`].
/// - The model node is the one node whose stage is `model_stage`, or, for the
///   stages `node` and `node_gpu`, whose `id` is. None or several is an error
///   that lists the stages and ids.
/// - That node, and no other, gets the trial's needs (else its own), with the
///   preflight's GPU memory when nobody declared one. RAM is never added: a
///   RAM need lowers the unit's MemoryMax.
/// - Its hard timeout is the trial's, else the default in `inputs`.
pub fn build_train_plan_with(
    reg: &Registry,
    spec: &TrialSpec,
    inputs: &TrainInputs,
) -> Result<TrainPlan> {
    let def = find_recipe(reg, &spec.recipe)?;
    let args = trial_args(spec)?;
    let mut plan = compile(def, args, &spec.tenant)
        .with_context(|| format!("the train plan of trial {}", spec.trial_id))?;
    let model = model_node(&plan, &spec.model_stage).with_context(|| {
        format!(
            "trial {}: model_stage `{}` of recipe `{}`",
            spec.trial_id, spec.model_stage, spec.recipe
        )
    })?;
    let node = &mut plan.nodes[model as usize];
    let needs = spec.needs.clone().or_else(|| node.control.needs.clone());
    node.control.needs = with_filled_vram(node, needs, inputs);
    if let Some(secs) = spec.timeout_secs.or(inputs.default_timeout_secs) {
        let soft = node.timeout.unwrap_or_else(|| node.stage.timeout()).soft;
        node.timeout = Some(StageTimeout {
            soft,
            hard: Some(Duration::from_secs(secs)),
        });
    }
    let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
    let index = topo_index(&order);
    let workloads = order
        .iter()
        .map(|&id| {
            let node = &plan.nodes[id as usize];
            NodeWorkload {
                node_idx: index[&id],
                workload: workload(node),
                gpu_count: gpu_count(node, inputs.default_needs.as_ref()),
                timeout: node.timeout.unwrap_or_else(|| node.stage.timeout()).hard,
            }
        })
        .collect();
    Ok(TrainPlan {
        model_node: index[&model],
        plan,
        workloads,
    })
}

/// The id of the one node of `plan` whose stage is `model_stage`, or which is
/// a `node`/`node_gpu` stage with that `id`.
fn model_node(plan: &CompiledPlan, model_stage: &str) -> Result<NodeId> {
    let matches: Vec<NodeId> = plan
        .nodes
        .iter()
        .filter(|node| node.stage.name() == model_stage || node_id_arg(node) == Some(model_stage))
        .map(|node| node.id)
        .collect();
    if let [one] = matches.as_slice() {
        return Ok(*one);
    }
    let stages: Vec<String> = plan
        .nodes
        .iter()
        .map(|node| match node_id_arg(node) {
            Some(id) => format!("{} (id {id})", node.stage.name()),
            None => node.stage.name().to_string(),
        })
        .collect();
    let count = if matches.is_empty() {
        "no node".to_string()
    } else {
        format!("{} nodes", matches.len())
    };
    bail!(
        "{count} of the plan match, and exactly one must. The plan's stages: {}",
        stages.join(", ")
    )
}

/// The `id` of a `node` or `node_gpu` stage.
fn node_id_arg(node: &PlanNode) -> Option<&str> {
    let name = node.stage.name();
    if name != NODE_STAGE && name != NODE_GPU_STAGE {
        return None;
    }
    node.args.get("id").and_then(Value::as_str)
}

/// `needs` with the preflight's GPU memory when nobody declared one. Without
/// needs and without `[queue.default_needs]`, a stage that uses a GPU gets its
/// own GPU count with that memory, and no RAM.
fn with_filled_vram(
    node: &PlanNode,
    needs: Option<ResourceNeeds>,
    inputs: &TrainInputs,
) -> Option<ResourceNeeds> {
    let Some(vram) = inputs.vram_mib_filled.filter(|vram| *vram > 0) else {
        return needs;
    };
    match needs {
        Some(mut needs) => {
            if needs.gpu.count > 0 && needs.gpu.min_vram_mib == 0 {
                needs.gpu.min_vram_mib = vram;
            }
            Some(needs)
        }
        None if inputs.default_needs.is_some() => None,
        None => {
            let count = stage_gpu_count(node);
            (count > 0).then(|| {
                ResourceNeeds::new()
                    .with_cpu_millis(node.stage.cpu_cores().saturating_mul(1000))
                    .with_gpu(count, vram)
            })
        }
    }
}

/// The GPUs a node asks for: its needs, else `[queue.default_needs]` (which a
/// launch gives it), else what its stage declares.
fn gpu_count(node: &PlanNode, default_needs: Option<&ResourceNeeds>) -> u32 {
    match (&node.control.needs, default_needs) {
        (Some(needs), _) | (None, Some(needs)) => needs.gpu.count,
        (None, None) => stage_gpu_count(node),
    }
}

fn stage_gpu_count(node: &PlanNode) -> u32 {
    if node.stage.resources().contains(&Resource::Gpu) {
        node.stage.gpu_request(&node.args).count
    } else {
        0
    }
}

/// A node's label, else its stage name.
fn workload(node: &PlanNode) -> String {
    node.stage
        .node_label_erased(&node.args)
        .unwrap_or_else(|| node.stage.name().to_string())
}

// ── the eval plan ───────────────────────────────────────────────────

/// The plan that scores ONE subject on the suite of `spec`.
///
/// - A `score` suite: the node args come from
///   [`script_suite::eval_args`](super::script_suite::eval_args) with the
///   frozen `pins`, never files on disk, compiled through the recipe `node`.
/// - Otherwise the named suite (`Registry::suite`) or the inline one, with its
///   `model_arg` set to the model in the subject's location
///   ([`model_path`](crate::commands::node::output::model_path)).
///
/// The subject's location comes from `model_origins`, so the plan, and its
/// cache keys, are the same in every trial that scores it. The plan is
/// typechecked as `blut plan check` does whenever its stages are named stages
/// of this binary.
pub fn build_eval_plan(
    reg: &Registry,
    spec: &ExperimentSpec,
    pins: Option<&SuitePins>,
    subject: &EvalSubject,
    smoke: Option<&SmokeSpec>,
) -> Result<CompiledPlan> {
    let suite = resolve_suite(reg, &spec.suite)?;
    let plan = if suite.score.is_some() {
        let pins = pins.ok_or_else(|| {
            anyhow!(
                "the suite of experiment `{}` is a scoring function; scoring needs its frozen pins",
                spec.name
            )
        })?;
        let args = super::script_suite::eval_args(spec, pins, subject, smoke)?;
        compile(find_recipe(reg, NODE_RECIPE)?, args, &spec.tenant)?
    } else {
        let recipe = suite
            .recipe
            .as_deref()
            .ok_or_else(|| anyhow!("the suite of experiment `{}` names no recipe", spec.name))?;
        if suite.model_arg.is_empty() {
            bail!(
                "the suite of experiment `{}` names no model_arg for recipe `{recipe}`",
                spec.name
            );
        }
        let mut args = match &suite.args {
            Value::Object(map) => Value::Object(map.clone()),
            Value::Null => Value::Object(Map::new()),
            other => bail!("the suite's args are {}, not a table", kind_of(other)),
        };
        let model = crate::commands::node::output::model_path(Path::new(&subject.location))?;
        let model = model
            .to_str()
            .ok_or_else(|| anyhow!("{} is not valid UTF-8", model.display()))?;
        set_path(&mut args, &suite.model_arg, json!(model))?;
        compile(find_recipe(reg, recipe)?, args, &spec.tenant)?
    };
    typecheck(reg, &plan)
        .with_context(|| format!("the eval plan of {} for `{}`", subject.label, spec.name))?;
    Ok(plan)
}

/// The suite `suite` stands for: the cookbook's when it is named.
fn resolve_suite(reg: &Registry, suite: &SuiteSpec) -> Result<SuiteSpec> {
    match &suite.name {
        Some(name) => reg
            .suite(name)
            .map(|def| def.suite)
            .ok_or_else(|| anyhow!("suite `{name}` is not in this binary's cookbooks")),
        None => Ok(suite.clone()),
    }
}

/// Check `plan` as `blut plan check` checks a PlanSpec, when it can be written
/// as one: a plain graph of named stages of this binary. Any other plan was
/// kind-checked by its recipe's compile.
fn typecheck(reg: &Registry, plan: &CompiledPlan) -> Result<()> {
    let named = plan
        .nodes
        .iter()
        .all(|node| reg.find_erased_stage(node.stage.name()).is_some());
    if !named || !plan.expansions.is_empty() || !plan.condition_gates.is_empty() {
        return Ok(());
    }
    let nodes: Vec<Value> = plan
        .nodes
        .iter()
        .map(|node| json!({"stage": node.stage.name(), "args": node.args}))
        .collect();
    let edges: Vec<(NodeId, NodeId)> = plan.edges.iter().map(|e| (e.from, e.to)).collect();
    let spec: crate::framework::plan_spec::PlanSpec =
        serde_json::from_value(json!({"name": plan.name, "nodes": nodes, "edges": edges}))
            .context("write the plan as a PlanSpec")?;
    crate::registry_db::typecheck(reg, &spec).map_err(|e| anyhow!("{e}"))?;
    Ok(())
}

// ── subjects ────────────────────────────────────────────────────────

/// The subject `alias` of model `name` in `tenant` points at, labelled
/// `label`: its oldest recorded origin with a location, on this host when one
/// is. `None` when the alias is unset or no origin says where it is.
pub fn registry_subject(
    conn: &rusqlite::Connection,
    tenant: &str,
    name: &str,
    alias: &str,
    label: &str,
) -> Result<Option<EvalSubject>> {
    let tenant = super::spec::tenant_key(tenant);
    let Some(hash) = crate::model_registry::resolve_pointer(conn, &tenant, name, alias)
        .map_err(|e| anyhow!("{e}"))?
    else {
        return Ok(None);
    };
    let origins = crate::model_registry::origins(conn, &hash).map_err(|e| anyhow!("{e}"))?;
    let here = crate::host_identity::hostname();
    let located = || origins.iter().filter(|o| o.location.is_some());
    let Some(origin) = located()
        .find(|o| o.host.as_deref().is_none_or(|host| host == here))
        .or_else(|| located().next())
    else {
        return Ok(None);
    };
    let host = origin.host.clone().filter(|host| *host != here);
    let location = origin.location.clone().unwrap_or_default();
    Ok(Some(
        EvalSubject::new(label, hash, location).with_host(host),
    ))
}

// ── reading a plan ──────────────────────────────────────────────────

/// The invocation key of each node of `plan`, as hex, in topological order:
/// the cache key function over the node's stage, schema, canonical args, code
/// and partition. A root's input is the plan's seed artifact; a later node's
/// is the keys of its predecessors. Two plans of one binary with equal keys
/// are cache hits of each other.
pub fn invocation_keys(plan: &CompiledPlan) -> Result<Vec<String>> {
    let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
    let mut keys: HashMap<NodeId, String> = HashMap::new();
    let mut out = Vec::with_capacity(order.len());
    for id in order {
        let node = &plan.nodes[id as usize];
        let preds: Vec<NodeId> = plan
            .edges
            .iter()
            .filter(|e| e.to == id)
            .map(|e| e.from)
            .collect();
        let input = if preds.is_empty() {
            match plan.initial.get(&id) {
                Some(seed) => {
                    let mut bytes = seed.kind.as_bytes().to_vec();
                    bytes.extend_from_slice(&seed.schema.to_le_bytes());
                    bytes.extend_from_slice(&seed.payload);
                    ContentHash::of_bytes(&bytes)
                }
                None => ContentHash::of_bytes(b"blut.trial.no-input"),
            }
        } else {
            let mut bytes = b"preds".to_vec();
            for pred in &preds {
                bytes.extend_from_slice(keys[pred].as_bytes());
            }
            ContentHash::of_bytes(&bytes)
        };
        let key = CacheHandle::key_for_canon_bytes_partitioned(
            node.stage.name(),
            node.stage.schema(),
            input,
            &node.canon_args,
            &code_sha(node),
            node.partition.as_ref(),
        )
        .to_hex();
        keys.insert(id, key.clone());
        out.push(key);
    }
    Ok(out)
}

/// The executor's code identity of a node.
fn code_sha(node: &PlanNode) -> Vec<u8> {
    let mut hash = Sha256::new();
    hash.update(b"blut.code-sha.v3");
    hash.update(crate::framework::code_identity::current_digest());
    if let Some(fp) = node.stage.code_fingerprint() {
        hash.update([0u8]);
        hash.update(&fp);
    }
    hash.finalize().to_vec()
}

/// A plan as `blut exp trial plan` prints it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanView {
    /// The plan's name.
    pub name: String,
    /// Its nodes, in topological order.
    pub nodes: Vec<NodeView>,
    /// Its edges, by topological index.
    pub edges: Vec<(u32, u32)>,
}

/// One node of a [`PlanView`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NodeView {
    /// Its topological index.
    pub idx: u32,
    /// Its stage.
    pub stage: String,
    /// Its label.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Its arguments.
    pub args: Value,
    /// Its host needs, as a needs string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
    /// Its hard timeout, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
}

/// `plan` in a form to print and compare.
pub fn plan_view(plan: &CompiledPlan) -> Result<PlanView> {
    let order = plan.topo_order().map_err(|e| anyhow!("{e}"))?;
    let index = topo_index(&order);
    let nodes = order
        .iter()
        .map(|id| {
            let node = &plan.nodes[*id as usize];
            NodeView {
                idx: index[id],
                stage: node.stage.name().to_string(),
                label: node.stage.node_label_erased(&node.args),
                args: node.args.clone(),
                needs: node.control.needs.as_ref().map(ToString::to_string),
                timeout_secs: node
                    .timeout
                    .unwrap_or_else(|| node.stage.timeout())
                    .hard
                    .map(|hard| hard.as_secs()),
            }
        })
        .collect();
    let mut edges: Vec<(u32, u32)> = plan
        .edges
        .iter()
        .map(|e| (index[&e.from], index[&e.to]))
        .collect();
    edges.sort_unstable();
    Ok(PlanView {
        name: plan.name.clone(),
        nodes,
        edges,
    })
}

// ── helpers ─────────────────────────────────────────────────────────

fn topo_index(order: &[NodeId]) -> HashMap<NodeId, u32> {
    order
        .iter()
        .zip(0u32..)
        .map(|(id, idx)| (*id, idx))
        .collect()
}

fn find_recipe(reg: &Registry, name: &str) -> Result<&'static RecipeDef> {
    reg.find(name)
        .ok_or_else(|| anyhow!("recipe `{name}` is not in this binary's cookbooks"))
}

/// Resolve the registry handles in `args`, as `recipe run` does, then compile
/// `def`. Arguments without a handle pass through without I/O.
fn compile(def: &RecipeDef, args: Value, tenant: &str) -> Result<CompiledPlan> {
    let tenant =
        Tenant::parse(tenant).ok_or_else(|| anyhow!("`{tenant}` is not a valid tenant"))?;
    let args = crate::registry_args::resolve_recipe_args(args, &tenant, LaunchTarget::Local)
        .map_err(|e| anyhow!("registry arg resolution: {e}"))?;
    (def.compile_fn)(args).map_err(|e| anyhow!("recipe `{}` does not compile: {e}", def.name))
}

/// Set dotted `path` of `args` to `value`, making tables on the way. A value
/// on the way that is not a table is an error.
fn set_path(args: &mut Value, path: &str, value: Value) -> Result<()> {
    let keys: Vec<&str> = path.split('.').collect();
    if keys.iter().any(|key| key.is_empty()) {
        bail!("`{path}` is not a dotted path");
    }
    let mut here = args;
    for (i, key) in keys.iter().enumerate() {
        let Value::Object(table) = here else {
            bail!(
                "`{path}`: `{}` is {}, not a table",
                keys[..i].join("."),
                kind_of(here)
            );
        };
        if i + 1 == keys.len() {
            table.insert((*key).to_string(), value);
            return Ok(());
        }
        here = table
            .entry((*key).to_string())
            .or_insert_with(|| Value::Object(Map::new()));
    }
    Ok(())
}

fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "a table",
    }
}

fn ser_secs<S: serde::Serializer>(
    value: &Option<Duration>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    match value {
        Some(duration) => s.serialize_some(&duration.as_secs()),
        None => s.serialize_none(),
    }
}
