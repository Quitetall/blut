// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads, checks and finds `experiment.toml` and the arm files
//! (docs/EXPERIMENTS.md §4 and §9 "EX-spec").
//!
//! A spec directory holds:
//!
//! - `experiment.toml`, the experiment (schema `blut.experiment/v1`);
//! - `arms/<arm>.toml` or `arms/<arm>/arm.toml`, one arm each (`blut.arm/v1`);
//! - `spaces/*.yaml`, search spaces.
//!
//! Reading is strict: an unknown key is an error, and every error is collected
//! before anything is reported. [`parse_experiment`] and [`parse_arm`] read the
//! text alone. [`validate`] then checks the experiment against this binary's
//! cookbooks and its spec directory, and [`check_arm`] an arm against its
//! experiment. Arms are only read here; `exp arm` resolves them.
//!
//! [`suite_hash`] is the one implementation of an experiment's suite hash, and
//! [`declared`] builds the ledger record that declares an experiment.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::cookbook::{
    ArgDecl, NODE_RECIPE, NodeDecl, OutputDecl, SCRIPT_COOKBOOK_PREFIX, node_ref,
};
use blut_types::experiment::{
    ARM_SCHEMA, ApprovalRule, ArmFamily, ArmRules, ArmScript, ArmSpec, Author, AuthorKind,
    BudgetSpec, Direction, EXPERIMENT_SCHEMA, EarlyStopSpec, ExpRecord, ExperimentDeclared,
    ExperimentSpec, FindingLevel, GeneratorRecord, MetricPolicy, MetricRole, MetricSet,
    PRIORITY_MAX, PRIORITY_MIN, ParentRef, PreflightSpec, PromotionPolicy, Replication,
    RescoreChampion, RetryCause, RetrySpec, ScriptTarget, SeedPolicy, SeedSpec, StatsLevel,
    StatsPolicy, StopRule, SuitePins, SuiteSpec, TargetRule, TrackHints, TrialKeys, UsePolicy,
    is_reserved_arm_name, is_valid_arm_name, is_valid_exp_name, is_valid_seed,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::cookbooks::manifest::{DeclSite, parse_args_table, validate_node};
use crate::exp::ids;
use crate::exp::ledger::ExpLedger;
use crate::framework::{CompiledPlan, Registry};
use crate::recipes::recipe::{PathStatus, RecipeDef, closest_name, schema_path_status};
use crate::tenant::Tenant;

/// The experiment's file in its spec directory.
pub const EXPERIMENT_FILE: &str = "experiment.toml";
/// The folder of arm files in a spec directory.
pub const ARMS_DIR: &str = "arms";
/// The file of an arm that has a folder of its own: `arms/<arm>/arm.toml`.
pub const ARM_FILE: &str = "arm.toml";
/// The folder of search spaces in a spec directory.
pub const SPACES_DIR: &str = "spaces";
/// The folder, in a project, that holds its spec directories.
pub const EXPERIMENTS_DIR: &str = "experiments";
/// The variable whose `<exp>` subfolder is a spec directory.
pub const EXP_DIR_ENV: &str = "BLUT_EXP_DIR";

/// The node id of a script target: its model stage is `exp-<experiment>.train`.
const SCRIPT_NODE_ID: &str = "train";
/// The output of a script target that holds the model.
const MODEL_OUTPUT: &str = "model";
/// The trial key of a script: a node takes its seed as `seed`.
const SCRIPT_SEED_ARG: &str = "seed";
/// What a suite recipe's model argument holds while the suite is compiled to
/// read its stages. A trial puts the checkpoint's path there.
const MODEL_PLACEHOLDER: &str = "/blut/model";

// ── errors ──────────────────────────────────────────────────────────

/// Everything wrong with one spec file.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecErrors {
    /// The file. Empty for text that was not read from a file.
    pub file: PathBuf,
    /// Every problem, in the order found.
    pub errors: Vec<String>,
}

impl SpecErrors {
    /// `errors` of `file`.
    pub fn new(file: impl Into<PathBuf>, errors: Vec<String>) -> Self {
        Self {
            file: file.into(),
            errors,
        }
    }

    fn at(mut self, file: &Path) -> Self {
        self.file = file.to_path_buf();
        self
    }
}

impl fmt::Display for SpecErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.errors.len();
        let what = if n == 1 { "problem" } else { "problems" };
        if self.file.as_os_str().is_empty() {
            write!(f, "{n} {what}:")?;
        } else {
            write!(f, "{}: {n} {what}:", self.file.display())?;
        }
        for error in &self.errors {
            write!(f, "\n  - {error}")?;
        }
        Ok(())
    }
}

impl std::error::Error for SpecErrors {}

/// What [`validate`] found: errors stop a submit; warnings are printed.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Checked {
    /// What must be fixed.
    pub errors: Vec<String>,
    /// What a person should know.
    pub warnings: Vec<String>,
}

impl Checked {
    /// Whether nothing must be fixed.
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

// ── reading TOML ────────────────────────────────────────────────────

type Spanned = toml::Spanned<toml::Value>;

/// The 1-based line of byte `offset` in `text`.
fn line_of(text: &str, offset: usize) -> usize {
    text.get(..offset.min(text.len()))
        .map_or(1, |head| head.bytes().filter(|b| *b == b'\n').count() + 1)
}

/// Reads one file's keys and tables, collecting every error.
struct Reader<'a> {
    text: &'a str,
    errors: Vec<String>,
}

impl<'a> Reader<'a> {
    /// The top-level keys of `text`, or the one error that stops TOML itself.
    fn open(text: &'a str) -> Result<(Self, BTreeMap<String, Spanned>), Vec<String>> {
        match toml::from_str::<BTreeMap<String, Spanned>>(text) {
            Ok(doc) => Ok((
                Self {
                    text,
                    errors: Vec::new(),
                },
                doc,
            )),
            Err(error) => {
                let message = error.message().trim().to_string();
                Err(vec![match error.span() {
                    Some(span) => format!("line {}: {message}", line_of(text, span.start)),
                    None => message,
                }])
            }
        }
    }

    fn line(&self, value: &Spanned) -> usize {
        line_of(self.text, value.span().start)
    }

    fn error(&mut self, message: impl Into<String>) {
        self.errors.push(message.into());
    }

    /// The value of `result`; `None` when it is an error, which is recorded.
    fn keep<T>(&mut self, result: Result<T, String>) -> Option<T> {
        result.map_err(|error| self.error(error)).ok()
    }

    /// An optional value read by `read`; `None` when reading it failed.
    fn keep_opt<V, T>(
        &mut self,
        value: Option<V>,
        read: impl FnOnce(V) -> Result<T, String>,
    ) -> Option<Option<T>> {
        let result = value.map(read).transpose();
        self.keep(result)
    }

    /// Read `value`, the key or table `what`, as `T`.
    fn read<T: DeserializeOwned>(&mut self, what: &str, value: Spanned) -> Option<T> {
        let line = self.line(&value);
        match T::deserialize(value.into_inner()) {
            Ok(read) => Some(read),
            Err(error) => {
                self.error(format!("{what} (line {line}): {}", error.message().trim()));
                None
            }
        }
    }

    /// An unknown top-level key, with the closest known one.
    fn unknown(&mut self, key: &str, value: &Spanned, known: &[&str]) {
        let line = self.line(value);
        let hint = closest_name(key, known.iter().copied())
            .map(|close| format!("; did you mean `{close}`?"))
            .unwrap_or_default();
        self.error(format!("unknown key `{key}` (line {line}){hint}"));
    }

    /// The `schema` key, which must be exactly `expected`.
    fn schema(&mut self, value: Option<Spanned>, expected: &str) {
        let Some(value) = value else {
            self.error(format!(
                "`schema` is missing: write schema = \"{expected}\""
            ));
            return;
        };
        if let Some(schema) = self.read::<String>("`schema`", value)
            && schema != expected
        {
            self.error(format!(
                "schema = \"{schema}\" is not a version this binary reads; it reads \"{expected}\""
            ));
        }
    }
}

/// `value` as JSON. Dates and non-finite numbers have no JSON form.
fn toml_to_json(value: &toml::Value) -> Result<Value, String> {
    Ok(match value {
        toml::Value::String(text) => Value::String(text.clone()),
        toml::Value::Integer(n) => Value::from(*n),
        toml::Value::Float(x) => serde_json::Number::from_f64(*x)
            .map(Value::Number)
            .ok_or_else(|| format!("{x} is not a finite number"))?,
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(date) => {
            return Err(format!(
                "{date} is a TOML date; write it as a quoted string"
            ));
        }
        toml::Value::Array(items) => {
            Value::Array(items.iter().map(toml_to_json).collect::<Result<_, _>>()?)
        }
        toml::Value::Table(table) => Value::Object(table_to_json(table)?),
    })
}

fn table_to_json(table: &toml::Table) -> Result<Map<String, Value>, String> {
    table
        .iter()
        .map(|(key, value)| Ok((key.clone(), toml_to_json(value)?)))
        .collect()
}

/// A program and its arguments: a list of strings, never a shell string.
fn run_list(value: toml::Value, what: &str) -> Result<Vec<String>, String> {
    match value {
        toml::Value::String(text) => {
            let words: Vec<String> = text
                .split_whitespace()
                .map(|word| toml::Value::String(word.to_string()).to_string())
                .collect();
            Err(format!(
                "{what} `run` is a list, never a shell string: write run = [{}]",
                words.join(", ")
            ))
        }
        toml::Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                toml::Value::String(word) => Ok(word),
                other => Err(format!(
                    "{what} `run` holds only strings, not {}",
                    other.type_str()
                )),
            })
            .collect(),
        other => Err(format!(
            "{what} `run` is a list of strings, not {}",
            other.type_str()
        )),
    }
}

/// A seed list: integers from 0 to `i64::MAX`.
fn seed_list(values: Vec<toml::Value>, what: &str) -> Result<Vec<u64>, String> {
    values
        .into_iter()
        .map(|value| match value {
            toml::Value::Integer(n) => {
                u64::try_from(n).map_err(|_| format!("{what}: seed {n} is negative"))
            }
            other => Err(format!(
                "{what}: a seed is an integer from 0 to {}, not {}",
                i64::MAX,
                other.type_str()
            )),
        })
        .collect()
}

/// Seconds, from an integer or a duration such as `90m` or `1h 30m`.
fn duration_secs(value: &toml::Value, what: &str) -> Result<u64, String> {
    match value {
        toml::Value::Integer(n) => {
            u64::try_from(*n).map_err(|_| format!("{what} = {n} is negative"))
        }
        toml::Value::String(text) => crate::human_duration::parse(text)
            .map(|duration| duration.as_secs())
            .map_err(|error| format!("{what} = \"{text}\": {error}")),
        other => Err(format!(
            "{what} is a duration such as \"2h\", not {}",
            other.type_str()
        )),
    }
}

fn parse_needs(text: &str, what: &str) -> Result<ResourceNeeds, String> {
    text.parse::<ResourceNeeds>()
        .map_err(|error| format!("{what} = \"{text}\": {error}"))
}

/// Whether `entry` reads `file:function`.
fn is_entry(entry: &str) -> bool {
    entry
        .rsplit_once(':')
        .is_some_and(|(file, function)| !file.trim().is_empty() && !function.trim().is_empty())
}

/// The names of the `(name, set)` pairs that are set.
fn set_keys<'k>(pairs: &[(&'k str, bool)]) -> Vec<&'k str> {
    pairs
        .iter()
        .filter_map(|(key, set)| set.then_some(*key))
        .collect()
}

// ── experiment.toml: the mirrors ────────────────────────────────────

/// Every top-level key of `experiment.toml`.
const EXPERIMENT_KEYS: &[&str] = &[
    "schema",
    "name",
    "tenant",
    "description",
    "class",
    "project",
    "priority",
    "comparability",
    "max_parallel",
    "target",
    "preflight",
    "trial",
    "seeds",
    "suite",
    "metric",
    "stats",
    "policy",
    "budget",
    "arms",
    "use",
    "retry",
    "early_stop",
    "track",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetFile {
    kind: String,
    model: Option<String>,
    recipe: Option<String>,
    model_stage: Option<String>,
    run: Option<toml::Value>,
    call: Option<String>,
    args: Option<toml::Value>,
    python: Option<String>,
    lock: Option<String>,
    data: Option<Vec<String>>,
    loader: Option<String>,
    saves: Option<String>,
    smoke: Option<toml::Table>,
    env_pass: Option<Vec<String>>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    root: Option<String>,
}

impl TargetFile {
    /// The keys of a script target that are set.
    fn script_keys(&self) -> Vec<&'static str> {
        set_keys(&[
            ("run", self.run.is_some()),
            ("call", self.call.is_some()),
            ("args", self.args.is_some()),
            ("python", self.python.is_some()),
            ("lock", self.lock.is_some()),
            ("data", self.data.is_some()),
            ("loader", self.loader.is_some()),
            ("saves", self.saves.is_some()),
            ("smoke", self.smoke.is_some()),
            ("env_pass", self.env_pass.is_some()),
            ("include", self.include.is_some()),
            ("exclude", self.exclude.is_some()),
            ("root", self.root.is_some()),
        ])
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreflightFile {
    enabled: Option<bool>,
    run_secs: Option<u32>,
    smoke_steps: Option<u32>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrialFile {
    seed_arg: Option<String>,
    run_arg: Option<String>,
    fixed: Option<toml::Table>,
    locked: Option<Vec<String>>,
    needs: Option<String>,
    timeout: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedsFile {
    list: Option<Vec<toml::Value>>,
    per_arm: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteFile {
    name: Option<String>,
    recipe: Option<String>,
    model_arg: Option<String>,
    args: Option<toml::Table>,
    datasets: Option<Vec<String>>,
    rescore_champion: Option<RescoreChampion>,
    score: Option<String>,
    files: Option<Vec<String>>,
    data: Option<Vec<String>>,
    loader: Option<String>,
    python: Option<String>,
    needs: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MetricFile {
    metric: String,
    source: Option<String>,
    direction: String,
    role: MetricRole,
    min_effect: Option<f64>,
    margin: Option<f64>,
    unit: Option<String>,
    requires: Option<Vec<String>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StatsFile {
    alpha: Option<f64>,
    guardrail_alpha: Option<f64>,
    power: Option<f64>,
    resamples: Option<u32>,
    rng_seed: Option<u64>,
    target_rule: Option<TargetRule>,
    max_looks: Option<u32>,
    level: Option<StatsLevel>,
    replication: Option<Replication>,
    generated_family: Option<ArmFamily>,
    min_units_shifted: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PolicyFile {
    promotion: Option<PromotionPolicy>,
    approval: Option<ApprovalRule>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetFile {
    gpu_hours: Option<toml::Value>,
    wall: Option<toml::Value>,
    usd: Option<f64>,
    timeout_factor: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmsFile {
    max_generated: Option<u32>,
    allow_open_paths: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UseFile {
    allow_unverified: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetryFile {
    attempts: Option<u32>,
    on: Option<Vec<RetryCause>>,
    exit_codes: Option<Vec<i32>>,
    backoff: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EarlyStopFile {
    metric: String,
    rule: String,
    budget_key: Option<String>,
    grace: Option<u64>,
    invariant_keys: Option<Vec<String>>,
    margin: Option<f64>,
    patience: Option<u32>,
    p: Option<f64>,
    min: Option<u64>,
    max: Option<u64>,
    eta: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TrackFile {
    project: Option<String>,
    group: Option<String>,
    tags: Option<Vec<String>>,
    mirror: Option<Vec<String>>,
}

// ── experiment.toml: reading ────────────────────────────────────────

/// The keys and tables of `experiment.toml`, each read on its own so that an
/// error in one does not hide those of another.
#[derive(Default)]
struct ExperimentParts {
    schema: Option<Spanned>,
    name: Option<String>,
    tenant: Option<String>,
    description: Option<String>,
    class: Option<String>,
    project: Option<String>,
    priority: Option<i64>,
    comparability: Option<Vec<String>>,
    max_parallel: Option<u32>,
    target: Option<(TargetFile, usize)>,
    preflight: Option<PreflightFile>,
    trial: Option<TrialFile>,
    seeds: Option<SeedsFile>,
    suite: Option<(SuiteFile, usize)>,
    metrics: Vec<MetricFile>,
    stats: Option<StatsFile>,
    policy: Option<PolicyFile>,
    budget: Option<BudgetFile>,
    arms: Option<ArmsFile>,
    use_policy: Option<UseFile>,
    retry: Option<RetryFile>,
    early_stop: Option<EarlyStopFile>,
    track: Option<TrackFile>,
}

/// Read the text of an `experiment.toml`. The error lists everything that is
/// wrong with the text on its own; [`validate`] checks the rest.
///
/// A script target gets the recipe `node`, the model stage
/// `exp-<experiment>.train` and the trial key `seed`. `[target] model`
/// defaults to the experiment's name.
pub fn parse_experiment(text: &str) -> Result<ExperimentSpec, SpecErrors> {
    let (mut reader, doc) = Reader::open(text).map_err(|errors| SpecErrors::new("", errors))?;
    let mut parts = ExperimentParts::default();
    for (key, value) in doc {
        match key.as_str() {
            "schema" => parts.schema = Some(value),
            "name" => parts.name = reader.read("`name`", value),
            "tenant" => parts.tenant = reader.read("`tenant`", value),
            "description" => parts.description = reader.read("`description`", value),
            "class" => parts.class = reader.read("`class`", value),
            "project" => parts.project = reader.read("`project`", value),
            "priority" => parts.priority = reader.read("`priority`", value),
            "comparability" => parts.comparability = reader.read("`comparability`", value),
            "max_parallel" => parts.max_parallel = reader.read("`max_parallel`", value),
            "target" => {
                let line = reader.line(&value);
                parts.target = reader.read("[target]", value).map(|target| (target, line));
            }
            "preflight" => parts.preflight = reader.read("[preflight]", value),
            "trial" => parts.trial = reader.read("[trial]", value),
            "seeds" => parts.seeds = reader.read("[seeds]", value),
            "suite" => {
                let line = reader.line(&value);
                parts.suite = reader.read("[suite]", value).map(|suite| (suite, line));
            }
            "metric" => read_metric_tables(&mut reader, value, &mut parts.metrics),
            "stats" => parts.stats = reader.read("[stats]", value),
            "policy" => parts.policy = reader.read("[policy]", value),
            "budget" => parts.budget = reader.read("[budget]", value),
            "arms" => parts.arms = reader.read("[arms]", value),
            "use" => parts.use_policy = reader.read("[use]", value),
            "retry" => parts.retry = reader.read("[retry]", value),
            "early_stop" => parts.early_stop = reader.read("[early_stop]", value),
            "track" => parts.track = reader.read("[track]", value),
            _ => reader.unknown(&key, &value, EXPERIMENT_KEYS),
        }
    }
    let schema = parts.schema.take();
    reader.schema(schema, EXPERIMENT_SCHEMA);
    let spec = build_experiment(&mut reader, parts);
    match spec {
        Some(spec) if reader.errors.is_empty() => Ok(spec),
        _ => Err(SpecErrors::new("", reader.errors)),
    }
}

fn read_metric_tables(reader: &mut Reader<'_>, value: Spanned, metrics: &mut Vec<MetricFile>) {
    let line = reader.line(&value);
    match value.into_inner() {
        toml::Value::Array(items) => {
            for (i, item) in items.into_iter().enumerate() {
                match MetricFile::deserialize(item) {
                    Ok(metric) => metrics.push(metric),
                    Err(error) => reader.error(format!(
                        "[[metric]] #{} (from line {line}): {}",
                        i + 1,
                        error.message().trim()
                    )),
                }
            }
        }
        other => reader.error(format!(
            "`metric` (line {line}) is a list of tables, written [[metric]], not {}",
            other.type_str()
        )),
    }
}

/// The experiment the parts declare, or `None` when a part it needs is
/// missing. Every error goes to `reader`.
fn build_experiment(reader: &mut Reader<'_>, parts: ExperimentParts) -> Option<ExperimentSpec> {
    if parts.name.is_none() {
        reader.error("`name` is missing: write name = \"<experiment>\"");
    }
    let name = parts.name.clone().unwrap_or_default();
    let target = match parts.target {
        Some((target, line)) => read_target(reader, target, line, &name),
        None => {
            reader.error("[target] is missing: write kind = \"recipe\" or kind = \"script\"");
            None
        }
    };
    let trial = read_trial(reader, parts.trial.unwrap_or_default(), target.as_ref());
    let suite = match parts.suite {
        Some((suite, line)) => read_suite(reader, suite, line),
        None => {
            reader.error("[suite] is missing: write one of name, recipe or score");
            None
        }
    };
    let metrics = read_metrics(reader, parts.metrics, parts.stats);
    let seeds = parts
        .seeds
        .map(|seeds| read_seeds(reader, seeds))
        .unwrap_or_default();
    let budget = parts.budget.map(|budget| read_budget(reader, budget));
    let class = parts
        .class
        .and_then(|class| match class.parse::<QueueClass>() {
            Ok(class) => Some(class),
            Err(error) => {
                reader.error(format!("class = \"{class}\": {error}"));
                None
            }
        });
    let priority = parts
        .priority
        .and_then(|priority| match i8::try_from(priority) {
            Ok(priority) => Some(priority),
            Err(_) => {
                reader.error(format!(
                    "priority = {priority} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"
                ));
                None
            }
        });
    let early_stop = parts
        .early_stop
        .and_then(|early_stop| read_early_stop(reader, early_stop));
    let retry = parts.retry.map(|retry| read_retry(reader, retry));

    let (trial, needs, timeout_secs) = trial;
    let (target, suite) = (target?, suite?);
    let mut spec = ExperimentSpec::new(
        name,
        target.recipe,
        target.model,
        target.model_stage,
        trial,
        suite,
        metrics,
    )
    .with_needs(needs)
    .with_timeout_secs(timeout_secs)
    .with_seeds(seeds)
    .with_class(class)
    .with_project(parts.project)
    .with_priority(priority)
    .with_max_parallel(parts.max_parallel)
    .with_early_stop(early_stop)
    .with_target(target.script)
    .with_tenant(parts.tenant.unwrap_or_default())
    .with_description(parts.description);
    if let Some(comparability) = parts.comparability {
        spec.comparability = comparability;
    }
    if let Some(budget) = budget {
        spec.budget = budget;
    }
    if let Some(policy) = parts.policy {
        if let Some(promotion) = policy.promotion {
            spec.promotion = promotion;
        }
        if let Some(approval) = policy.approval {
            spec.approval = approval;
        }
    }
    if let Some(retry) = retry {
        spec.retry = retry;
    }
    if let Some(arms) = parts.arms {
        let mut rules = ArmRules::new();
        if let Some(max_generated) = arms.max_generated {
            rules.max_generated = max_generated;
        }
        if let Some(allow) = arms.allow_open_paths {
            rules.allow_open_paths = allow;
        }
        spec.arms = rules;
    }
    if let Some(allow) = parts
        .use_policy
        .and_then(|use_policy| use_policy.allow_unverified)
    {
        spec.use_policy = UsePolicy::new().with_allow_unverified(allow);
    }
    if let Some(track) = parts.track {
        spec.track = TrackHints::new()
            .with_project(track.project)
            .with_group(track.group)
            .with_tags(track.tags.unwrap_or_default())
            .with_mirror(track.mirror.unwrap_or_default());
    }
    if let Some(preflight) = parts.preflight {
        let mut read = PreflightSpec::new();
        if let Some(enabled) = preflight.enabled {
            read.enabled = enabled;
        }
        if let Some(run_secs) = preflight.run_secs {
            read.run_secs = run_secs;
        }
        if let Some(smoke_steps) = preflight.smoke_steps {
            read.smoke_steps = smoke_steps;
        }
        spec.preflight = read;
    }
    Some(spec)
}

/// What `[target]` declares.
struct TargetRead {
    recipe: String,
    model: String,
    model_stage: String,
    script: Option<ScriptTarget>,
}

fn read_target(
    reader: &mut Reader<'_>,
    target: TargetFile,
    line: usize,
    exp: &str,
) -> Option<TargetRead> {
    let model = target.model.clone().unwrap_or_else(|| exp.to_string());
    match target.kind.as_str() {
        "recipe" => {
            for key in target.script_keys() {
                reader.error(format!(
                    "[target] (line {line}) `{key}` belongs to kind = \"script\", not \"recipe\""
                ));
            }
            if target.recipe.is_none() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"recipe\" needs `recipe`, the recipe that \
                     trains"
                ));
            }
            if target.model_stage.is_none() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"recipe\" needs `model_stage`, the stage whose \
                     output is the model; `blut exp init` fills it from the cookbook"
                ));
            }
            Some(TargetRead {
                recipe: target.recipe?,
                model,
                model_stage: target.model_stage?,
                script: None,
            })
        }
        "script" => {
            if target.recipe.is_some() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"script\" takes no `recipe`: a script runs as \
                     the recipe `{NODE_RECIPE}`"
                ));
            }
            if target.model_stage.is_some() {
                reader.error(format!(
                    "[target] (line {line}) kind = \"script\" takes no `model_stage`: the model is \
                     the output of `{}`",
                    script_model_stage(exp)
                ));
            }
            let script = read_script_target(reader, target, line, exp);
            Some(TargetRead {
                recipe: NODE_RECIPE.to_string(),
                model,
                model_stage: script_model_stage(exp),
                script: Some(script),
            })
        }
        other => {
            reader.error(format!(
                "[target] (line {line}) kind = \"{other}\" is not a target kind; write \"recipe\" \
                 or \"script\""
            ));
            None
        }
    }
}

/// `exp-<experiment>.train`: the model stage of a script target.
pub fn script_model_stage(exp: &str) -> String {
    node_ref(&format!("{SCRIPT_COOKBOOK_PREFIX}{exp}"), SCRIPT_NODE_ID)
}

fn read_script_target(
    reader: &mut Reader<'_>,
    target: TargetFile,
    line: usize,
    exp: &str,
) -> ScriptTarget {
    let what = format!("[target] (line {line})");
    let run = reader
        .keep_opt(target.run, |run| run_list(run, &what))
        .flatten()
        .unwrap_or_default();
    let args = read_args(reader, target.args.as_ref(), "[target.args]");
    let smoke = read_smoke(reader, target.smoke.as_ref(), &what);
    let model = OutputDecl::new(format!("{SCRIPT_COOKBOOK_PREFIX}{exp}.{MODEL_OUTPUT}"))
        .with_path(target.saves.is_none().then(|| ".".to_string()))
        .with_from(target.saves)
        .with_loader(target.loader);
    let mut decl = match target.call {
        Some(call) => NodeDecl::calling(SCRIPT_NODE_ID, call),
        None => NodeDecl::running(SCRIPT_NODE_ID, Vec::new()),
    };
    decl.run = run;
    let decl = decl
        .with_args(args)
        .with_outputs(BTreeMap::from([(MODEL_OUTPUT.to_string(), model)]))
        .with_env_pass(target.env_pass.unwrap_or_default())
        .with_data(target.data.unwrap_or_default())
        .with_smoke(smoke);
    ScriptTarget::new(decl)
        .with_python(target.python)
        .with_lock(target.lock)
        .with_root(target.root)
        .with_include(target.include.unwrap_or_default())
        .with_exclude(target.exclude.unwrap_or_default())
}

/// An `args` table, read by the cookbook manifest's reader.
fn read_args(
    reader: &mut Reader<'_>,
    args: Option<&toml::Value>,
    what: &str,
) -> BTreeMap<String, ArgDecl> {
    match args.map(parse_args_table).transpose() {
        Ok(args) => args.unwrap_or_default(),
        Err(errors) => {
            for error in errors {
                reader.error(format!("{what}: {error}"));
            }
            BTreeMap::new()
        }
    }
}

/// A `smoke` table: arguments that make a program finish in seconds.
fn read_smoke(
    reader: &mut Reader<'_>,
    smoke: Option<&toml::Table>,
    what: &str,
) -> BTreeMap<String, Value> {
    let read = reader.keep_opt(smoke, |smoke| {
        table_to_json(smoke).map_err(|error| format!("{what} `smoke`: {error}"))
    });
    read.flatten().unwrap_or_default().into_iter().collect()
}

/// The trial keys, the training needs and the timeout.
type TrialRead = (TrialKeys, Option<ResourceNeeds>, Option<u64>);

fn read_trial(reader: &mut Reader<'_>, trial: TrialFile, target: Option<&TargetRead>) -> TrialRead {
    let script = target.is_some_and(|target| target.script.is_some());
    if script {
        for key in set_keys(&[
            ("seed_arg", trial.seed_arg.is_some()),
            ("run_arg", trial.run_arg.is_some()),
        ]) {
            reader.error(format!(
                "[trial] `{key}` is for a recipe; a script takes its seed as {{seed}} in `run`"
            ));
        }
    } else if target.is_some() && trial.seed_arg.is_none() {
        reader.error(
            "[trial] `seed_arg` is missing: the dotted path of the recipe argument that takes \
             the seed",
        );
    }
    let fixed = reader.keep_opt(trial.fixed.as_ref(), |fixed| {
        table_to_json(fixed).map_err(|error| format!("[trial] `fixed`: {error}"))
    });
    let needs = reader.keep_opt(trial.needs.as_deref(), |needs| {
        parse_needs(needs, "[trial] needs")
    });
    let timeout = reader.keep_opt(trial.timeout.as_ref(), |timeout| {
        duration_secs(timeout, "[trial] timeout")
    });
    let (seed_arg, run_arg) = if script {
        (SCRIPT_SEED_ARG.to_string(), None)
    } else {
        (trial.seed_arg.unwrap_or_default(), trial.run_arg)
    };
    let keys = TrialKeys::new(seed_arg)
        .with_run_arg(run_arg)
        .with_fixed(
            fixed
                .flatten()
                .unwrap_or_default()
                .into_iter()
                .collect::<BTreeMap<_, _>>(),
        )
        .with_locked(trial.locked.unwrap_or_default());
    (keys, needs.flatten(), timeout.flatten())
}

fn read_suite(reader: &mut Reader<'_>, suite: SuiteFile, line: usize) -> Option<SuiteSpec> {
    let what = format!("[suite] (line {line})");
    let forms = set_keys(&[
        ("name", suite.name.is_some()),
        ("recipe", suite.recipe.is_some()),
        ("score", suite.score.is_some()),
    ]);
    let form = match forms.as_slice() {
        [form] => *form,
        [] => {
            reader.error(format!(
                "{what} names no suite: write one of name, recipe or score"
            ));
            return None;
        }
        several => {
            reader.error(format!(
                "{what} sets {}: a suite is exactly one of name, recipe or score",
                several.join(" and ")
            ));
            return None;
        }
    };
    let allowed: &[&str] = match form {
        "name" => &[],
        "recipe" => &["model_arg", "args", "datasets"],
        _ => &["files", "data", "loader", "python", "args", "needs"],
    };
    for key in set_keys(&[
        ("model_arg", suite.model_arg.is_some()),
        ("args", suite.args.is_some()),
        ("datasets", suite.datasets.is_some()),
        ("files", suite.files.is_some()),
        ("data", suite.data.is_some()),
        ("loader", suite.loader.is_some()),
        ("python", suite.python.is_some()),
        ("needs", suite.needs.is_some()),
    ]) {
        if !allowed.contains(&key) {
            reader.error(format!(
                "{what} `{key}` does not apply to a suite by {form}"
            ));
        }
    }
    let args = reader.keep_opt(suite.args.as_ref(), |args| {
        table_to_json(args).map_err(|error| format!("{what} `args`: {error}"))
    });
    let needs = reader.keep_opt(suite.needs.as_deref(), |needs| {
        parse_needs(needs, "[suite] needs")
    });
    let base = if let Some(name) = suite.name {
        SuiteSpec::named(name)
    } else if let Some(recipe) = suite.recipe {
        SuiteSpec::from_recipe(recipe, suite.model_arg.unwrap_or_default())
    } else {
        SuiteSpec::from_score(suite.score.unwrap_or_default())
    };
    Some(
        base.with_args(args.flatten().map_or(Value::Null, Value::Object))
            .with_datasets(suite.datasets.unwrap_or_default())
            .with_rescore_champion(suite.rescore_champion.unwrap_or_default())
            .with_files(suite.files.unwrap_or_default())
            .with_data(suite.data.unwrap_or_default())
            .with_loader(suite.loader)
            .with_python(suite.python)
            .with_needs(needs.flatten()),
    )
}

fn read_metrics(
    reader: &mut Reader<'_>,
    metrics: Vec<MetricFile>,
    stats: Option<StatsFile>,
) -> MetricSet {
    let mut policies = Vec::new();
    for metric in metrics {
        let Some(direction) = Direction::parse(&metric.direction) else {
            reader.error(format!(
                "[[metric]] `{}`: direction = \"{}\" is not a direction; write \"maximize\" or \
                 \"minimize\"",
                metric.metric, metric.direction
            ));
            continue;
        };
        policies.push(
            MetricPolicy::new(metric.metric, direction, metric.role)
                .with_source(metric.source)
                .with_min_effect(metric.min_effect)
                .with_margin(metric.margin)
                .with_unit(metric.unit)
                .with_requires(metric.requires.unwrap_or_default()),
        );
    }
    let mut policy = StatsPolicy::new();
    if let Some(stats) = stats {
        macro_rules! take {
            ($($field:ident),*) => {$(
                if let Some(value) = stats.$field {
                    policy.$field = value;
                }
            )*};
        }
        take!(
            alpha,
            guardrail_alpha,
            power,
            resamples,
            rng_seed,
            target_rule,
            max_looks,
            level,
            replication,
            generated_family,
            min_units_shifted
        );
    }
    MetricSet::new(policies).with_stats(policy)
}

fn read_seeds(reader: &mut Reader<'_>, seeds: SeedsFile) -> SeedPolicy {
    let list = reader
        .keep_opt(seeds.list, |list| seed_list(list, "[seeds] list"))
        .flatten()
        .unwrap_or_default();
    SeedPolicy::new(list).with_per_arm(seeds.per_arm)
}

fn read_budget(reader: &mut Reader<'_>, budget: BudgetFile) -> BudgetSpec {
    let mut spec = BudgetSpec::new();
    match budget.gpu_hours {
        Some(toml::Value::String(text)) if text == "unlimited" => {}
        Some(toml::Value::Integer(n)) => spec.gpu_hours = Some(n as f64),
        Some(toml::Value::Float(x)) => spec.gpu_hours = Some(x),
        Some(other) => reader.error(format!(
            "[budget] gpu_hours is a number of hours or \"unlimited\", not {other}"
        )),
        None => {}
    }
    spec.wall_secs = reader
        .keep_opt(budget.wall.as_ref(), |wall| {
            duration_secs(wall, "[budget] wall")
        })
        .flatten();
    if let Some(usd) = budget.usd {
        if usd.is_finite() && usd >= 0.0 {
            spec.usd_micros = Some((usd * 1e6).round() as u64);
        } else {
            reader.error(format!(
                "[budget] usd = {usd} is not an amount of US dollars"
            ));
        }
    }
    if let Some(factor) = budget.timeout_factor {
        spec.timeout_factor = factor;
    }
    spec
}

fn read_retry(reader: &mut Reader<'_>, retry: RetryFile) -> RetrySpec {
    let mut spec = RetrySpec::new();
    if let Some(attempts) = retry.attempts {
        spec.attempts = attempts;
    }
    if let Some(on) = retry.on {
        spec.on = on;
    }
    if let Some(exit_codes) = retry.exit_codes {
        spec.exit_codes = exit_codes;
    }
    if let Some(Some(secs)) = reader.keep_opt(retry.backoff.as_ref(), |backoff| {
        duration_secs(backoff, "[retry] backoff")
    }) {
        spec.backoff_secs = secs;
    }
    spec
}

fn read_early_stop(reader: &mut Reader<'_>, stop: EarlyStopFile) -> Option<EarlyStopSpec> {
    let (rule, takes): (Option<StopRule>, &[&str]) = match stop.rule.as_str() {
        "margin" => (
            stop.margin
                .zip(stop.patience)
                .map(|(margin, patience)| StopRule::Margin { margin, patience }),
            &["margin", "patience"][..],
        ),
        "percentile" => (stop.p.map(|p| StopRule::Percentile { p }), &["p"][..]),
        "asha" => (
            match (stop.min, stop.max, stop.eta) {
                (Some(min), Some(max), Some(eta)) => Some(StopRule::Asha { min, max, eta }),
                _ => None,
            },
            &["min", "max", "eta"][..],
        ),
        other => {
            reader.error(format!(
                "[early_stop] rule = \"{other}\" is not a rule; write \"margin\", \"percentile\" \
                 or \"asha\""
            ));
            return None;
        }
    };
    let mut ok = true;
    for key in set_keys(&[
        ("margin", stop.margin.is_some()),
        ("patience", stop.patience.is_some()),
        ("p", stop.p.is_some()),
        ("min", stop.min.is_some()),
        ("max", stop.max.is_some()),
        ("eta", stop.eta.is_some()),
    ]) {
        if !takes.contains(&key) {
            reader.error(format!(
                "[early_stop] `{key}` does not apply to rule = \"{}\"",
                stop.rule
            ));
            ok = false;
        }
    }
    let Some(rule) = rule else {
        reader.error(format!(
            "[early_stop] rule = \"{}\" needs {}",
            stop.rule,
            takes.join(", ")
        ));
        return None;
    };
    let mut spec = EarlyStopSpec::new(stop.metric, rule)
        .with_grace(stop.grace.unwrap_or_default())
        .with_invariant_keys(stop.invariant_keys.unwrap_or_default());
    if let Some(budget_key) = stop.budget_key {
        spec.budget_key = budget_key;
    }
    ok.then_some(spec)
}

// ── arm files ───────────────────────────────────────────────────────

/// Every top-level key of an arm file.
const ARM_KEYS: &[&str] = &[
    "schema",
    "name",
    "hypothesis",
    "author",
    "tags",
    "created",
    "control",
    "parent",
    "set",
    "overrides",
    "seeds",
    "generator",
    "script",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuthorFile {
    kind: AuthorKind,
    id: String,
    on_behalf_of: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParentFile {
    reference: String,
    model: Option<String>,
    job: Option<String>,
    fingerprint: Option<String>,
    champion_seq: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmSeedsFile {
    count: Option<u32>,
    list: Option<Vec<toml::Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratorFile {
    algo: String,
    space_sha: String,
    seed: u64,
    index: u32,
    batch_id: String,
    batch_size: u32,
    history_digest: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptFile {
    run: Option<toml::Value>,
    call: Option<String>,
    args: Option<toml::Value>,
    loader: Option<String>,
    saves: Option<String>,
    python: Option<String>,
    data: Option<Vec<String>>,
    include: Option<Vec<String>>,
    exclude: Option<Vec<String>>,
    smoke: Option<toml::Table>,
    needs: Option<String>,
}

#[derive(Default)]
struct ArmParts {
    schema: Option<Spanned>,
    name: Option<String>,
    hypothesis: Option<String>,
    author: Option<AuthorFile>,
    tags: Option<Vec<String>>,
    created: Option<String>,
    control: Option<bool>,
    parent: Option<ParentFile>,
    set: Option<Value>,
    overrides: Option<Vec<String>>,
    seeds: Option<SeedSpec>,
    generator: Option<GeneratorFile>,
    script: Option<ArmScript>,
}

/// Whether `hypothesis` says nothing yet.
fn is_placeholder(hypothesis: &str) -> bool {
    let text = hypothesis.trim();
    let bare = text.trim_start_matches('<').trim_end_matches('>');
    text.is_empty()
        || bare.eq_ignore_ascii_case("todo")
        || text.starts_with("TODO:")
        || text.starts_with("TODO ")
}

/// Read the text of the file of arm `name`: the file's stem, or the name of
/// its folder for `arms/<arm>/arm.toml`. The error lists everything that is
/// wrong with the text on its own; [`check_arm`] checks it against its
/// experiment.
///
/// `[parent]` defaults to `reference = "@champion"`.
pub fn parse_arm(text: &str, name: &str) -> Result<ArmSpec, SpecErrors> {
    let (mut reader, doc) = Reader::open(text).map_err(|errors| SpecErrors::new("", errors))?;
    let mut parts = ArmParts::default();
    for (key, value) in doc {
        match key.as_str() {
            "schema" => parts.schema = Some(value),
            "name" => parts.name = reader.read("`name`", value),
            "hypothesis" => parts.hypothesis = reader.read("`hypothesis`", value),
            "author" => parts.author = reader.read("`author`", value),
            "tags" => parts.tags = reader.read("`tags`", value),
            "created" => {
                let line = reader.line(&value);
                match value.into_inner() {
                    toml::Value::String(text) => parts.created = Some(text),
                    toml::Value::Datetime(date) => parts.created = Some(date.to_string()),
                    other => reader.error(format!(
                        "`created` (line {line}) is an RFC 3339 time, not {}",
                        other.type_str()
                    )),
                }
            }
            "control" => parts.control = reader.read("`control`", value),
            "parent" => parts.parent = reader.read("[parent]", value),
            "set" => {
                let line = reader.line(&value);
                match value.into_inner() {
                    toml::Value::Table(table) => match table_to_json(&table) {
                        Ok(set) => parts.set = Some(Value::Object(set)),
                        Err(error) => reader.error(format!("[set] (line {line}): {error}")),
                    },
                    other => reader.error(format!(
                        "`set` (line {line}) is a table, not {}",
                        other.type_str()
                    )),
                }
            }
            "overrides" => parts.overrides = reader.read("`overrides`", value),
            "seeds" => {
                let line = reader.line(&value);
                if let Some(seeds) = reader.read::<ArmSeedsFile>("[seeds]", value) {
                    parts.seeds = read_arm_seeds(&mut reader, seeds, line);
                }
            }
            "generator" => parts.generator = reader.read("[generator]", value),
            "script" => {
                let line = reader.line(&value);
                if let Some(script) = reader.read::<ScriptFile>("[script]", value) {
                    parts.script = Some(read_arm_script(&mut reader, script, line));
                }
            }
            _ => reader.unknown(&key, &value, ARM_KEYS),
        }
    }
    let schema = parts.schema.take();
    reader.schema(schema, ARM_SCHEMA);
    let arm = build_arm(&mut reader, parts, name);
    match arm {
        Some(arm) if reader.errors.is_empty() => Ok(arm),
        _ => Err(SpecErrors::new("", reader.errors)),
    }
}

fn read_arm_seeds(reader: &mut Reader<'_>, seeds: ArmSeedsFile, line: usize) -> Option<SeedSpec> {
    match (seeds.count, seeds.list) {
        (Some(count), None) => Some(SeedSpec::Count(count)),
        (None, Some(list)) => match seed_list(list, "[seeds] list") {
            Ok(list) => Some(SeedSpec::List(list)),
            Err(error) => {
                reader.error(error);
                None
            }
        },
        _ => {
            reader.error(format!(
                "[seeds] (line {line}) holds exactly one of count and list"
            ));
            None
        }
    }
}

fn read_arm_script(reader: &mut Reader<'_>, script: ScriptFile, line: usize) -> ArmScript {
    let what = format!("[script] (line {line})");
    let run = reader
        .keep_opt(script.run, |run| run_list(run, &what))
        .flatten();
    let args = read_args(reader, script.args.as_ref(), "[script.args]");
    let smoke = read_smoke(reader, script.smoke.as_ref(), &what);
    if let Some(needs) = &script.needs
        && let Err(error) = parse_needs(needs, "[script] needs")
    {
        reader.error(error);
    }
    ArmScript::new()
        .with_run(run)
        .with_call(script.call)
        .with_args(args)
        .with_loader(script.loader)
        .with_saves(script.saves)
        .with_python(script.python)
        .with_data(script.data.unwrap_or_default())
        .with_include(script.include.unwrap_or_default())
        .with_exclude(script.exclude.unwrap_or_default())
        .with_smoke(smoke)
        .with_needs(script.needs)
}

fn build_arm(reader: &mut Reader<'_>, parts: ArmParts, stem: &str) -> Option<ArmSpec> {
    match parts.name.as_deref() {
        None => reader.error(format!("`name` is missing: write name = \"{stem}\"")),
        Some(name) if name != stem => reader.error(format!(
            "name = \"{name}\" differs from its file, which names the arm `{stem}`"
        )),
        Some(name) if is_reserved_arm_name(name) => reader.error(format!(
            "arm name `{name}` is reserved: only the engine makes `champion` and `champion-*` arms"
        )),
        Some(name) if !is_valid_arm_name(name) => reader.error(format!(
            "arm name `{name}` is not valid: a lower-case letter or digit, then up to 62 of a-z, \
             0-9 and -"
        )),
        Some(_) => {}
    }
    match parts.hypothesis.as_deref() {
        None => reader
            .error("`hypothesis` is missing: say why this arm should beat what it starts from"),
        Some(text) if is_placeholder(text) => reader.error(format!(
            "hypothesis = \"{text}\" says nothing yet: say why this arm should beat what it \
             starts from"
        )),
        Some(_) => {}
    }
    let author = match parts.author {
        Some(author) if author.id.trim().is_empty() => {
            reader.error("`author` has an empty id");
            None
        }
        Some(author) => {
            Some(Author::new(author.kind, author.id).with_on_behalf_of(author.on_behalf_of))
        }
        None => {
            reader.error("`author` is missing: write author = { kind = \"user\", id = \"<you>\" }");
            None
        }
    };
    if let Some(SeedSpec::List(list)) = &parts.seeds {
        for error in seed_errors(list, "[seeds] list") {
            reader.error(error);
        }
    }
    let parent = match parts.parent {
        Some(parent) => ParentRef::new(parent.reference)
            .with_model(parent.model)
            .with_job(parent.job)
            .with_fingerprint(parent.fingerprint)
            .with_champion_seq(parent.champion_seq),
        None => ParentRef::new("@champion"),
    };
    let generator = parts.generator.map(|generator| {
        GeneratorRecord::new(
            generator.algo,
            generator.space_sha,
            generator.seed,
            generator.batch_id,
            generator.index,
            generator.batch_size,
        )
        .with_history_digest(generator.history_digest.unwrap_or_default())
    });
    let arm = ArmSpec::new(parts.name?, parts.hypothesis?, author?, parent)
        .with_tags(parts.tags.unwrap_or_default())
        .with_created(parts.created.unwrap_or_default())
        .with_control(parts.control.unwrap_or_default())
        .with_set(parts.set.unwrap_or(Value::Null))
        .with_overrides(parts.overrides.unwrap_or_default())
        .with_seeds(parts.seeds)
        .with_generator(generator)
        .with_script(parts.script);
    Some(arm)
}

/// What is wrong with `arm` as an arm of `spec`.
///
/// An arm's `[script]` changes a script, so there must be one: the arm's own
/// `run` or `call`, or the experiment's script target.
pub fn check_arm(arm: &ArmSpec, spec: &ExperimentSpec) -> Vec<String> {
    let mut errors = Vec::new();
    if let Some(script) = &arm.script
        && script.run.is_none()
        && script.call.is_none()
        && spec.target.is_none()
    {
        errors.push(format!(
            "arm `{}`: [script] changes a script, but the arm names none (`run` or `call`) and \
             experiment `{}` trains the recipe `{}`",
            arm.name, spec.name, spec.recipe
        ));
    }
    errors
}

// ── the layout of a spec directory ──────────────────────────────────

/// The file of arm `arm` in the spec directory `dir`: `arms/<arm>.toml` or
/// `arms/<arm>/arm.toml`. Both at once is an error, and so is neither.
pub fn arm_path(dir: &Path, arm: &str) -> anyhow::Result<PathBuf> {
    let flat = dir.join(ARMS_DIR).join(format!("{arm}.toml"));
    let nested = dir.join(ARMS_DIR).join(arm).join(ARM_FILE);
    match (flat.is_file(), nested.is_file()) {
        (true, false) => Ok(flat),
        (false, true) => Ok(nested),
        (true, true) => bail!(
            "arm `{arm}` has two files, {} and {}; keep one",
            flat.display(),
            nested.display()
        ),
        (false, false) => bail!(
            "arm `{arm}` has no file: neither {} nor {} exists",
            flat.display(),
            nested.display()
        ),
    }
}

/// Every arm file in the spec directory `dir`, by arm name. The error names
/// every arm that has two files.
pub fn arm_paths(dir: &Path) -> anyhow::Result<BTreeMap<String, PathBuf>> {
    let arms = dir.join(ARMS_DIR);
    let entries = match std::fs::read_dir(&arms) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(error) => return Err(error).with_context(|| format!("read {}", arms.display())),
    };
    let mut found: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for entry in entries {
        let path = entry
            .with_context(|| format!("read {}", arms.display()))?
            .path();
        let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if path.is_dir() {
            let file = path.join(ARM_FILE);
            if file.is_file() {
                found.entry(file_name.to_string()).or_default().push(file);
            }
        } else if let Some(stem) = file_name.strip_suffix(".toml") {
            found
                .entry(stem.to_string())
                .or_default()
                .push(path.clone());
        }
    }
    let doubled: Vec<String> = found
        .iter()
        .filter(|(_, paths)| paths.len() > 1)
        .map(|(arm, _)| {
            format!("arm `{arm}` has two files, arms/{arm}.toml and arms/{arm}/{ARM_FILE}")
        })
        .collect();
    if !doubled.is_empty() {
        bail!("{}; keep one of each", doubled.join("; "));
    }
    Ok(found
        .into_iter()
        .filter_map(|(arm, mut paths)| paths.pop().map(|path| (arm, path)))
        .collect())
}

/// The search spaces of the spec directory `dir`: `spaces/*.yaml`, sorted.
pub fn space_paths(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let spaces = dir.join(SPACES_DIR);
    let entries = match std::fs::read_dir(&spaces) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error).with_context(|| format!("read {}", spaces.display())),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry
            .with_context(|| format!("read {}", spaces.display()))?
            .path();
        if path.is_file() && path.extension().is_some_and(|ext| ext == "yaml") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Read and parse `<dir>/experiment.toml`.
pub fn load_experiment(dir: &Path) -> Result<ExperimentSpec, SpecErrors> {
    let file = dir.join(EXPERIMENT_FILE);
    let text = std::fs::read_to_string(&file)
        .map_err(|error| SpecErrors::new(&file, vec![format!("cannot read it: {error}")]))?;
    parse_experiment(&text).map_err(|errors| errors.at(&file))
}

/// Read and parse arm `arm` of the spec directory `dir`, and check it against
/// its experiment `spec`.
pub fn load_arm(dir: &Path, arm: &str, spec: &ExperimentSpec) -> anyhow::Result<ArmSpec> {
    let file = arm_path(dir, arm)?;
    let text =
        std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
    let parsed = parse_arm(&text, arm).map_err(|errors| errors.at(&file))?;
    let errors = check_arm(&parsed, spec);
    if !errors.is_empty() {
        return Err(SpecErrors::new(&file, errors).into());
    }
    Ok(parsed)
}

// ── finding a spec directory ────────────────────────────────────────

/// Where a spec directory was found.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecSource {
    /// `--dir`.
    Flag,
    /// `$BLUT_EXP_DIR/<exp>`.
    ExpDirEnv,
    /// `experiments/<exp>`, walking up from the current directory.
    WalkUp,
    /// The directory of the experiment's last declaration.
    Ledger,
    /// `~/.config/blut/experiments/<exp>`.
    UserConfig,
}

/// The spec directory of an experiment, and how it was found.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoundSpec {
    /// The directory that holds `experiment.toml`.
    pub dir: PathBuf,
    /// Which rule found it.
    pub source: SpecSource,
}

/// Where to look for a spec directory. [`SpecSearch::from_env`] reads the
/// process; a test sets each place itself.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecSearch {
    /// `--dir`: used as it is, never searched past.
    pub dir: Option<PathBuf>,
    /// `$BLUT_EXP_DIR`.
    pub exp_dir: Option<PathBuf>,
    /// Where the walk up starts.
    pub cwd: PathBuf,
    /// The experiment ledger, for the directory of the last declaration.
    pub ledger: Option<PathBuf>,
    /// The user's configuration folder, whose `blut/experiments` is the last
    /// place looked.
    pub config_dir: Option<PathBuf>,
}

impl SpecSearch {
    /// Search from `cwd`, and nowhere else.
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            dir: None,
            exp_dir: None,
            cwd: cwd.into(),
            ledger: None,
            config_dir: None,
        }
    }

    /// The places this process uses: `dir`, `$BLUT_EXP_DIR`, the current
    /// directory, the experiment ledger and `$XDG_CONFIG_HOME`, else
    /// `~/.config`.
    pub fn from_env(dir: Option<PathBuf>) -> anyhow::Result<Self> {
        let cwd = std::env::current_dir().context("read the current directory")?;
        let exp_dir = std::env::var_os(EXP_DIR_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let config_dir = std::env::var_os("XDG_CONFIG_HOME")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .or_else(|| dirs::home_dir().map(|home| home.join(".config")));
        Ok(Self::new(cwd)
            .with_dir(dir)
            .with_exp_dir(exp_dir)
            .with_ledger(ExpLedger::default_path().ok())
            .with_config_dir(config_dir))
    }

    /// `--dir`.
    pub fn with_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.dir = dir;
        self
    }

    /// `$BLUT_EXP_DIR`.
    pub fn with_exp_dir(mut self, exp_dir: Option<PathBuf>) -> Self {
        self.exp_dir = exp_dir;
        self
    }

    /// The experiment ledger.
    pub fn with_ledger(mut self, ledger: Option<PathBuf>) -> Self {
        self.ledger = ledger;
        self
    }

    /// The user's configuration folder.
    pub fn with_config_dir(mut self, config_dir: Option<PathBuf>) -> Self {
        self.config_dir = config_dir;
        self
    }
}

/// The spec directory of experiment `exp` in `tenant`, the first of:
///
/// 1. `--dir`;
/// 2. `$BLUT_EXP_DIR/<exp>`;
/// 3. `experiments/<exp>/experiment.toml`, walking up from the current
///    directory and stopping at the git root (the first folder with a `.git`),
///    else at the root of the file system;
/// 4. the directory of the latest `experiment_declared` record of (tenant,
///    exp);
/// 5. `~/.config/blut/experiments/<exp>`.
///
/// Except for `--dir`, a place counts only when it holds `experiment.toml`.
pub fn find_spec_dir(exp: &str, tenant: &str, search: &SpecSearch) -> anyhow::Result<FoundSpec> {
    let found = |dir: PathBuf, source| Ok(FoundSpec { dir, source });
    if let Some(dir) = &search.dir {
        return found(dir.clone(), SpecSource::Flag);
    }
    let holds = |dir: &Path| dir.join(EXPERIMENT_FILE).is_file();
    let mut looked = Vec::new();
    if let Some(root) = &search.exp_dir {
        let dir = root.join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::ExpDirEnv);
        }
        looked.push(format!("${EXP_DIR_ENV}/{exp} ({})", dir.display()));
    }
    for folder in search.cwd.ancestors() {
        let dir = folder.join(EXPERIMENTS_DIR).join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::WalkUp);
        }
        if folder.join(".git").exists() {
            break;
        }
    }
    looked.push(format!(
        "{EXPERIMENTS_DIR}/{exp} from {} up to the git root",
        search.cwd.display()
    ));
    if let Some(ledger) = &search.ledger
        && let Some(declared) = latest_declared(&ExpLedger::at(ledger), &tenant_key(tenant), exp)?
    {
        let dir = PathBuf::from(&declared.spec_dir);
        if holds(&dir) {
            return found(dir, SpecSource::Ledger);
        }
        looked.push(format!(
            "{} (where it was last declared)",
            declared.spec_dir
        ));
    }
    if let Some(config) = &search.config_dir {
        let dir = config.join("blut").join(EXPERIMENTS_DIR).join(exp);
        if holds(&dir) {
            return found(dir, SpecSource::UserConfig);
        }
        looked.push(dir.display().to_string());
    }
    bail!(
        "experiment `{exp}` has no {EXPERIMENT_FILE}; looked in {}. Pass --dir, or run `blut exp \
         init {exp}`",
        looked.join(", ")
    )
}

/// `tenant` as records hold it: `default` for empty.
pub fn tenant_key(tenant: &str) -> String {
    Tenant::parse(tenant).map_or_else(|| tenant.to_string(), |tenant| tenant.to_string())
}

/// The latest `experiment_declared` record of `exp` in `tenant` (as records
/// hold it, see [`tenant_key`]).
pub fn latest_declared(
    ledger: &ExpLedger,
    tenant: &str,
    exp: &str,
) -> anyhow::Result<Option<ExperimentDeclared>> {
    let read = ledger
        .read()
        .with_context(|| format!("read {}", ledger.path().display()))?;
    Ok(read
        .records
        .into_iter()
        .rev()
        .find_map(|record| match record {
            ExpRecord::ExperimentDeclared(declared)
                if declared.experiment == exp && declared.tenant == tenant =>
            {
                Some(declared)
            }
            _ => None,
        }))
}

/// The project folder of a script target: `[target] root`, relative to the
/// spec directory `dir`, else the folder that holds `experiments/` when `dir`
/// is `<project>/experiments/<exp>`. Anywhere else, `root` must be written.
pub fn project_root(spec: &ExperimentSpec, dir: &Path) -> Result<PathBuf, String> {
    let dir = std::path::absolute(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    if let Some(root) = spec
        .target
        .as_ref()
        .and_then(|target| target.root.as_deref())
    {
        return Ok(dir.join(root));
    }
    let experiments = dir.parent();
    match experiments.and_then(Path::file_name) {
        Some(name) if name == EXPERIMENTS_DIR => Ok(experiments
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default()),
        _ => Err(format!(
            "[target] root is missing: {} is not in an `{EXPERIMENTS_DIR}/` folder, so write \
             root = \"<the project folder>\"",
            dir.display()
        )),
    }
}

// ── validation ──────────────────────────────────────────────────────

/// Check `spec`, whose `experiment.toml` is in `dir`, against this binary's
/// cookbooks. Every error is collected.
pub fn validate(spec: &ExperimentSpec, dir: &Path, reg: &Registry) -> Checked {
    let mut checked = Checked::default();
    check_names_and_seeds(spec, &mut checked.errors);
    match &spec.target {
        None => check_recipe_target(spec, reg, &mut checked),
        Some(target) => {
            for finding in validate_node(&target.decl, DeclSite::Experiment) {
                let fix = finding
                    .fix
                    .as_deref()
                    .map(|fix| format!(" ({fix})"))
                    .unwrap_or_default();
                let line = format!("[target]: {}{fix}", finding.title);
                match finding.level {
                    FindingLevel::Error => checked.errors.push(line),
                    _ => checked.warnings.push(line),
                }
            }
            if let Err(error) = project_root(spec, dir) {
                checked.errors.push(error);
            }
        }
    }
    check_metrics(spec, &mut checked.errors);
    check_suite(spec, reg, &mut checked.errors);
    check_policies(spec, &mut checked.errors);
    checked
}

fn check_names_and_seeds(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    if !is_valid_exp_name(&spec.name) {
        errors.push(format!(
            "name = \"{}\" is not valid: 1 to 64 of A-Z, a-z, 0-9, _ and -",
            spec.name
        ));
    }
    if Tenant::parse(&spec.tenant).is_none() {
        errors.push(format!(
            "tenant = \"{}\" is not valid: project[/domain], of A-Z, a-z, 0-9, _, . and -",
            spec.tenant
        ));
    }
    let model_ok = !spec.model.is_empty()
        && spec
            .model
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'));
    if !model_ok {
        errors.push(format!(
            "model = \"{}\" is not a model name: one or more of A-Z, a-z, 0-9, _, . and -",
            spec.model
        ));
    }
    errors.extend(seed_errors(&spec.seeds.list, "[seeds] list"));
    match spec.seeds.per_arm {
        Some(0) => errors.push("[seeds] per_arm is 0; it is at least 1".to_string()),
        Some(per_arm) if per_arm as usize > spec.seeds.list.len() => errors.push(format!(
            "[seeds] per_arm = {per_arm} is more than the {} listed seeds",
            spec.seeds.list.len()
        )),
        _ => {}
    }
}

/// Seeds above `i64::MAX`, and seeds listed twice.
fn seed_errors(seeds: &[u64], what: &str) -> Vec<String> {
    let mut errors = Vec::new();
    let mut seen = BTreeSet::new();
    for seed in seeds {
        if !is_valid_seed(*seed) {
            errors.push(format!("{what}: seed {seed} is above {}", i64::MAX));
        }
        if !seen.insert(*seed) {
            errors.push(format!("{what}: seed {seed} is listed twice"));
        }
    }
    errors
}

/// Compile `def` with `args`.
fn compile(def: &RecipeDef, args: Value) -> Result<CompiledPlan, String> {
    (def.compile_fn)(args).map_err(|error| error.to_string())
}

/// The stage of each node of `plan`, in order.
fn stage_names(plan: &CompiledPlan) -> Vec<&'static str> {
    plan.nodes.iter().map(|node| node.stage.name()).collect()
}

/// Compile the training recipe `def` as `exp init` and a trial start from:
/// with its default arguments, else with the cookbook's prefill.
fn compile_target(def: &RecipeDef, reg: &Registry) -> Result<CompiledPlan, String> {
    compile(def, json!({})).or_else(|_| {
        let prefill: Value =
            serde_json::from_str(&reg.prefill_args(def.name)).unwrap_or_else(|_| json!({}));
        compile(def, prefill)
    })
}

/// The stages of the training recipe `recipe`, in plan order, each once: what
/// `model_stage` may name.
pub fn recipe_stages(recipe: &str, reg: &Registry) -> anyhow::Result<Vec<String>> {
    let def = reg
        .find(recipe)
        .ok_or_else(|| anyhow!("recipe `{recipe}` is not in this binary's cookbooks"))?;
    let plan = compile_target(def, reg).map_err(|error| {
        anyhow!(
            "recipe `{recipe}` does not compile with its default arguments or its prefill: {error}"
        )
    })?;
    Ok(unique(stage_names(&plan)))
}

/// `names` without repeats, in order.
fn unique(names: Vec<&str>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    names
        .into_iter()
        .filter(|name| seen.insert(*name))
        .map(str::to_string)
        .collect()
}

/// A dotted `path` that the args schema of `recipe` says it does not have, in
/// words. `None` when the schema knows the path or leaves it open.
fn unknown_path(schema: &Value, path: &str, recipe: &str) -> Option<String> {
    match schema_path_status(schema, path) {
        PathStatus::Unknown { suggestion, .. } => {
            let hint = suggestion
                .map(|close| format!("; did you mean `{close}`?"))
                .unwrap_or_default();
            Some(format!(
                "`{path}` is not an argument of recipe `{recipe}`{hint}"
            ))
        }
        _ => None,
    }
}

fn check_recipe_target(spec: &ExperimentSpec, reg: &Registry, checked: &mut Checked) {
    let Some(def) = reg.find(&spec.recipe) else {
        checked.errors.push(format!(
            "[target] recipe `{}` is not in this binary's cookbooks",
            spec.recipe
        ));
        return;
    };
    match compile_target(def, reg) {
        Err(error) => checked.errors.push(format!(
            "[target] recipe `{}` does not compile with its default arguments or its prefill: \
             {error}",
            spec.recipe
        )),
        Ok(plan) => {
            let stages = stage_names(&plan);
            let count = stages
                .iter()
                .filter(|stage| **stage == spec.model_stage)
                .count();
            if count == 0 {
                checked.errors.push(format!(
                    "[target] model_stage = \"{}\" is not a stage of recipe `{}`; its stages are {}",
                    spec.model_stage,
                    spec.recipe,
                    unique(stages).join(", ")
                ));
            } else if count > 1 {
                checked.warnings.push(format!(
                    "[target] stage `{}` appears {count} times in recipe `{}`",
                    spec.model_stage, spec.recipe
                ));
            }
        }
    }
    let schema = (def.args_schema_fn)();
    let trial = &spec.trial;
    if trial.seed_arg.trim().is_empty() {
        checked.errors.push("[trial] seed_arg is empty".to_string());
    }
    let paths = std::iter::once(("seed_arg", trial.seed_arg.as_str()))
        .chain(trial.run_arg.as_deref().map(|run| ("run_arg", run)))
        .chain(trial.fixed.keys().map(|path| ("fixed", path.as_str())))
        .chain(trial.locked.iter().map(|path| ("locked", path.as_str())));
    for (key, path) in paths {
        if path.trim().is_empty() {
            continue;
        }
        if let Some(problem) = unknown_path(&schema, path, &spec.recipe) {
            checked.errors.push(format!("[trial] {key}: {problem}"));
        }
    }
}

fn check_metrics(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    let metrics = &spec.metrics.metrics;
    let mut names = BTreeSet::new();
    for metric in metrics {
        let name = &metric.metric;
        if name.trim().is_empty() {
            errors.push("[[metric]] has an empty name".to_string());
        } else if !names.insert(name.as_str()) {
            errors.push(format!("[[metric]] `{name}` is declared twice"));
        }
        if metric
            .source
            .as_deref()
            .is_some_and(|source| source.trim().is_empty())
        {
            errors.push(format!("[[metric]] `{name}` has an empty source"));
        }
        match metric.role {
            MetricRole::Target => {
                match metric.min_effect {
                    None => errors.push(format!(
                        "[[metric]] `{name}` is a target without min_effect, the smallest gain \
                         worth having"
                    )),
                    Some(effect) if !(effect.is_finite() && effect >= 0.0) => errors.push(format!(
                        "[[metric]] `{name}`: min_effect = {effect} is below 0"
                    )),
                    Some(_) => {}
                }
                if metric.margin.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is a target; margin is for guardrails"
                    ));
                }
            }
            MetricRole::Guardrail => {
                match metric.margin {
                    Some(margin) if margin.is_finite() && margin > 0.0 => {}
                    Some(margin) => errors.push(format!(
                        "[[metric]] `{name}`: a guardrail's margin is above 0, not {margin}"
                    )),
                    None => errors.push(format!(
                        "[[metric]] `{name}` is a guardrail without margin, how much worse is \
                         still acceptable (above 0)"
                    )),
                }
                if metric.min_effect.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is a guardrail; min_effect is for targets"
                    ));
                }
            }
            _ => {
                if metric.min_effect.is_some() || metric.margin.is_some() {
                    errors.push(format!(
                        "[[metric]] `{name}` is reported only; min_effect and margin are for \
                         targets and guardrails"
                    ));
                }
            }
        }
    }
    if !metrics
        .iter()
        .any(|metric| metric.role == MetricRole::Target)
    {
        errors.push(
            "no [[metric]] is a target: declare at least one with role = \"target\"".to_string(),
        );
    }
    let stats = &spec.metrics.stats;
    for (key, value) in [
        ("alpha", stats.alpha),
        ("guardrail_alpha", stats.guardrail_alpha),
        ("power", stats.power),
    ] {
        if !(value > 0.0 && value < 1.0) {
            errors.push(format!("[stats] {key} = {value} is not between 0 and 1"));
        }
    }
    if stats.resamples < 99 {
        errors.push(format!(
            "[stats] resamples = {} is below 99",
            stats.resamples
        ));
    }
    if stats.max_looks < 1 {
        errors.push("[stats] max_looks is 0; it is at least 1".to_string());
    }
    if stats.min_units_shifted < 10 {
        errors.push(format!(
            "[stats] min_units_shifted = {} is below 10",
            stats.min_units_shifted
        ));
    }
}

fn check_suite(spec: &ExperimentSpec, reg: &Registry, errors: &mut Vec<String>) {
    let suite = &spec.suite;
    if let Some(name) = &suite.name {
        match reg.suite(name) {
            None => {
                let offered: Vec<String> = reg
                    .eval_suites()
                    .into_iter()
                    .map(|suite| suite.name)
                    .collect();
                let offered = if offered.is_empty() {
                    "none".to_string()
                } else {
                    offered.join(", ")
                };
                errors.push(format!(
                    "[suite] name = \"{name}\" is not a suite of this binary's cookbooks; they \
                     offer: {offered}"
                ));
            }
            Some(def) => {
                if let Some(recipe) = &def.suite.recipe {
                    check_suite_recipe(recipe, &def.suite, reg, &format!("suite `{name}`"), errors);
                }
            }
        }
    }
    if let Some(recipe) = &suite.recipe {
        check_suite_recipe(recipe, suite, reg, "[suite]", errors);
    }
    for (key, entry) in [("score", &suite.score), ("loader", &suite.loader)] {
        if let Some(entry) = entry
            && !is_entry(entry)
        {
            errors.push(format!(
                "[suite] {key} = \"{entry}\" is not `file.py:function`"
            ));
        }
    }
}

fn check_suite_recipe(
    recipe: &str,
    suite: &SuiteSpec,
    reg: &Registry,
    what: &str,
    errors: &mut Vec<String>,
) {
    let Some(def) = reg.find(recipe) else {
        errors.push(format!(
            "{what}: recipe `{recipe}` is not in this binary's cookbooks"
        ));
        return;
    };
    if suite.model_arg.trim().is_empty() {
        errors.push(format!(
            "{what}: model_arg is missing, the argument of `{recipe}` that takes the model's path"
        ));
        return;
    }
    let schema = (def.args_schema_fn)();
    if let Some(problem) = unknown_path(&schema, &suite.model_arg, recipe) {
        errors.push(format!("{what}: model_arg {problem}"));
    }
    if get_dotted(&suite.args, &suite.model_arg).is_some() {
        errors.push(format!(
            "{what}: args sets `{}`, which each trial fills with the model's path",
            suite.model_arg
        ));
    }
    if let Err(error) = compile(def, suite_compile_args(suite)) {
        errors.push(format!(
            "{what}: recipe `{recipe}` does not compile with these args: {error}"
        ));
    }
}

fn check_policies(spec: &ExperimentSpec, errors: &mut Vec<String>) {
    match spec.class {
        Some(QueueClass::Interactive) => errors.push(
            "class = \"interactive\" is refused: trials are batch work, and interactive work \
             passes the limits that keep the machine usable for a person"
                .to_string(),
        ),
        Some(QueueClass::Ci) => errors.push(
            "class = \"ci\" is refused: ci work is superseded and capped by ci.slice; trials \
             are batch work"
                .to_string(),
        ),
        _ => {}
    }
    if let Some(priority) = spec.priority
        && !(PRIORITY_MIN..=PRIORITY_MAX).contains(&priority)
    {
        errors.push(format!(
            "priority = {priority} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"
        ));
    }
    if spec
        .project
        .as_deref()
        .is_some_and(|project| project.trim().is_empty())
    {
        errors.push("project is empty; leave it out to derive it from the repository".to_string());
    }
    if spec.comparability.iter().any(|key| key.trim().is_empty()) {
        errors.push("comparability holds an empty key".to_string());
    }
    if spec.max_parallel == Some(0) {
        errors.push("max_parallel is 0; it is at least 1".to_string());
    }
    if spec.arms.max_generated < 1 {
        errors.push("[arms] max_generated is 0; it is at least 1".to_string());
    }
    let budget = &spec.budget;
    if let Some(hours) = budget.gpu_hours
        && !(hours.is_finite() && hours >= 0.0)
    {
        errors.push(format!("[budget] gpu_hours = {hours} is below 0"));
    }
    if !(budget.timeout_factor.is_finite() && budget.timeout_factor >= 1.5) {
        errors.push(format!(
            "[budget] timeout_factor = {} is below 1.5",
            budget.timeout_factor
        ));
    }
    if !(10..=600).contains(&spec.preflight.run_secs) {
        errors.push(format!(
            "[preflight] run_secs = {} is outside 10..=600",
            spec.preflight.run_secs
        ));
    }
    if spec.retry.attempts < 1 {
        errors.push("[retry] attempts is 0; it is at least 1, the first included".to_string());
    }
    if let Some(stop) = &spec.early_stop {
        check_early_stop(stop, errors);
    }
}

fn check_early_stop(stop: &EarlyStopSpec, errors: &mut Vec<String>) {
    if stop.metric.trim().is_empty() {
        errors.push("[early_stop] metric is empty".to_string());
    }
    match &stop.rule {
        StopRule::Margin { margin, patience } => {
            if !(margin.is_finite() && *margin >= 0.0) {
                errors.push(format!("[early_stop] margin = {margin} is below 0"));
            }
            if *patience < 1 {
                errors.push("[early_stop] patience is 0; it is at least 1".to_string());
            }
        }
        StopRule::Percentile { p } => {
            if !(0.0..=100.0).contains(p) {
                errors.push(format!("[early_stop] p = {p} is outside 0..=100"));
            }
        }
        StopRule::Asha { min, max, eta } => {
            if min > max {
                errors.push(format!("[early_stop] min = {min} is above max = {max}"));
            }
            if *eta < 2 {
                errors.push(format!("[early_stop] eta = {eta} is below 2"));
            }
        }
        _ => {}
    }
}

// ── hashes and the declaration ──────────────────────────────────────

/// The value at dotted `path` of `args`.
fn get_dotted<'v>(args: &'v Value, path: &str) -> Option<&'v Value> {
    path.split('.')
        .try_fold(args, |value, key| value.as_object()?.get(key))
}

/// `value` as a table, replacing whatever else it held.
fn ensure_object(value: &mut Value) -> &mut Map<String, Value> {
    if !value.is_object() {
        *value = Value::Object(Map::new());
    }
    value
        .as_object_mut()
        .expect("an object since the line above")
}

/// Set dotted `path` of `args` to `value`, making tables on the way.
fn set_dotted(args: &mut Value, path: &str, value: Value) {
    let (parents, last) = match path.rsplit_once('.') {
        Some((parents, last)) => (Some(parents), last),
        None => (None, path),
    };
    let mut here = args;
    for key in parents.into_iter().flat_map(|parents| parents.split('.')) {
        here = ensure_object(here)
            .entry(key)
            .or_insert_with(|| Value::Object(Map::new()));
    }
    ensure_object(here).insert(last.to_string(), value);
}

/// The args a suite recipe is compiled with to read its stages: its own, and
/// a placeholder for the model.
fn suite_compile_args(suite: &SuiteSpec) -> Value {
    let mut args = match &suite.args {
        Value::Object(map) => Value::Object(map.clone()),
        _ => Value::Object(Map::new()),
    };
    set_dotted(&mut args, &suite.model_arg, json!(MODEL_PLACEHOLDER));
    args
}

/// `value` with every `dataset://` string replaced by `pin(uri)`.
fn replace_pins(
    value: &Value,
    pin: &mut dyn FnMut(&str) -> anyhow::Result<String>,
) -> anyhow::Result<Value> {
    Ok(match value {
        Value::String(text) if text.starts_with("dataset://") => Value::String(pin(text)?),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| replace_pins(item, pin))
                .collect::<anyhow::Result<_>>()?,
        ),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, item)| Ok((key.clone(), replace_pins(item, pin)?)))
                .collect::<anyhow::Result<_>>()?,
        ),
        other => other.clone(),
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// Gives the manifest sha256 of a `dataset://` handle.
pub type ResolveDataset<'r> = dyn FnMut(&str) -> anyhow::Result<String> + 'r;

/// The suite of `spec` as its hash covers it, and its pins for a `score`
/// suite.
fn canonical_suite(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<(Value, Option<SuitePins>)> {
    let suite = match &spec.suite.name {
        Some(name) => {
            reg.suite(name)
                .ok_or_else(|| anyhow!("suite `{name}` is not in this binary's cookbooks"))?
                .suite
        }
        None => spec.suite.clone(),
    };
    if suite.score.is_some() {
        let mut scored = spec.clone();
        scored.suite = suite;
        let pins = crate::exp::script_suite::pins(reg, &scored, dir)?;
        let canonical = serde_json::to_value(&pins).context("serialize the suite's pins")?;
        return Ok((canonical, Some(pins)));
    }
    let recipe = suite
        .recipe
        .as_deref()
        .ok_or_else(|| anyhow!("the suite names no recipe and no scoring function"))?;
    let def = reg
        .find(recipe)
        .ok_or_else(|| anyhow!("suite recipe `{recipe}` is not in this binary's cookbooks"))?;
    let plan = compile(def, suite_compile_args(&suite))
        .map_err(|error| anyhow!("suite recipe `{recipe}` does not compile: {error}"))?;
    let stages: BTreeMap<&str, u32> = plan
        .nodes
        .iter()
        .map(|node| (node.stage.name(), node.stage.schema()))
        .collect();
    let mut hashed_offline = false;
    let mut pin = |uri: &str| -> anyhow::Result<String> {
        if offline {
            hashed_offline = true;
            Ok(sha256_hex(uri.as_bytes()))
        } else {
            resolve(uri)
                .with_context(|| format!("resolve {uri} (--offline hashes the name instead)"))
        }
    };
    let args = replace_pins(&suite.args, &mut pin)?;
    let mut datasets = Vec::with_capacity(suite.datasets.len());
    for uri in &suite.datasets {
        if !uri.starts_with("dataset://") {
            bail!("[suite] datasets holds `{uri}`, which is not a dataset:// handle");
        }
        datasets.push(pin(uri)?);
    }
    let mut canonical = json!({
        "recipe": recipe,
        "model_arg": suite.model_arg,
        "args": args,
        "datasets": datasets,
        "stages": stages,
    });
    if hashed_offline {
        canonical["offline"] = Value::Bool(true);
    }
    Ok((canonical, None))
}

/// [`suite_canonical`], with `resolve` giving the manifest sha256 of each
/// `dataset://` handle.
pub fn suite_canonical_with(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<Value> {
    canonical_suite(spec, dir, reg, offline, resolve).map(|(canonical, _)| canonical)
}

/// What the suite hash of `spec` covers.
///
/// - A suite by `name` is the suite its cookbook offers.
/// - A recipe suite is the recipe, its model argument, its args, its datasets
///   and the schema version of each of its stages. Each `dataset://` handle is
///   replaced by its manifest sha256, and one that does not resolve is an
///   error. With `offline`, every handle is replaced by the sha256 of its text
///   instead, and `"offline": true` is recorded.
/// - A `score` suite is its frozen pins, and nothing about any arm.
pub fn suite_canonical(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
) -> anyhow::Result<Value> {
    let mut resolver = DatasetResolver::new(&spec.tenant);
    suite_canonical_with(spec, dir, reg, offline, &mut |uri| resolver.resolve(uri))
}

/// Resolves `dataset://` handles through the dataset registry, which it opens
/// on first use.
struct DatasetResolver {
    tenant: String,
    conn: Option<rusqlite::Connection>,
}

impl DatasetResolver {
    fn new(tenant: &str) -> Self {
        Self {
            tenant: tenant.to_string(),
            conn: None,
        }
    }

    fn resolve(&mut self, uri: &str) -> anyhow::Result<String> {
        let tenant = Tenant::parse(&self.tenant)
            .ok_or_else(|| anyhow!("tenant `{}` is not valid", self.tenant))?;
        if self.conn.is_none() {
            self.conn = Some(crate::datasets_db::open()?);
        }
        let conn = self.conn.as_ref().expect("opened above");
        let resolved = crate::dataset_registry::resolve_uri(
            conn,
            uri,
            &tenant,
            crate::config::launcher::LaunchTarget::Local,
        )?;
        Ok(resolved.manifest_sha256)
    }
}

/// The suite hash of `spec`: [`ids::suite_hash`] of [`suite_canonical`]. This
/// is the only implementation; trials and submits call it.
pub fn suite_hash(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
) -> anyhow::Result<String> {
    Ok(ids::suite_hash(&suite_canonical(spec, dir, reg, offline)?))
}

/// The policy hash of `spec`: [`ids::policy_hash`] of its metrics.
pub fn policy_hash(spec: &ExperimentSpec) -> String {
    ids::policy_hash(&spec.metrics)
}

/// The record that declares `spec`, whose `experiment.toml` is in `dir`.
/// `spec_sha256` is the sha256 of the file's bytes, `at_unix` is now and `by`
/// is the acting user.
pub fn declared(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
) -> anyhow::Result<ExperimentDeclared> {
    let mut resolver = DatasetResolver::new(&spec.tenant);
    declared_with(spec, dir, reg, offline, &mut |uri| resolver.resolve(uri))
}

/// [`declared`], with `resolve` giving the manifest sha256 of each
/// `dataset://` handle.
pub fn declared_with(
    spec: &ExperimentSpec,
    dir: &Path,
    reg: &Registry,
    offline: bool,
    resolve: &mut ResolveDataset<'_>,
) -> anyhow::Result<ExperimentDeclared> {
    let file = dir.join(EXPERIMENT_FILE);
    let bytes = std::fs::read(&file).with_context(|| format!("read {}", file.display()))?;
    let (canonical, pins) = canonical_suite(spec, dir, reg, offline, resolve)?;
    let spec_dir = std::path::absolute(dir)
        .with_context(|| format!("resolve {}", dir.display()))?
        .display()
        .to_string();
    let at_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        });
    Ok(ExperimentDeclared::new(
        tenant_key(&spec.tenant),
        &spec.name,
        at_unix,
        &spec.recipe,
        &spec.model,
        &spec.model_stage,
        spec.metrics.clone(),
    )
    .with_spec_sha256(sha256_hex(&bytes))
    .with_spec_dir(spec_dir)
    .with_suite_hash(ids::suite_hash(&canonical))
    .with_policy_hash(policy_hash(spec))
    .with_promotion(spec.promotion)
    .with_approval(spec.approval)
    .with_budget(spec.budget.clone())
    .with_comparability(spec.comparability.clone())
    .with_project(spec.project.clone())
    .with_priority(spec.priority)
    .with_suite_pins(pins)
    .with_by(crate::exp::actor::acting_user()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_count_from_one() {
        assert_eq!(line_of("a\nb\nc", 0), 1);
        assert_eq!(line_of("a\nb\nc", 2), 2);
        assert_eq!(line_of("a\nb\nc", 99), 3);
    }

    #[test]
    fn dotted_paths_read_and_write() {
        let mut args = json!({"a": {"b": 1}, "f": 0});
        assert_eq!(get_dotted(&args, "a.b"), Some(&json!(1)));
        assert_eq!(get_dotted(&args, "a.c"), None);
        set_dotted(&mut args, "a.c.d", json!(2));
        set_dotted(&mut args, "e", json!(3));
        set_dotted(&mut args, "f.g", json!(4));
        assert_eq!(
            args,
            json!({"a": {"b": 1, "c": {"d": 2}}, "e": 3, "f": {"g": 4}})
        );
    }

    #[test]
    fn placeholders_are_not_hypotheses() {
        for text in ["", "  ", "TODO", "todo", "<TODO>", "TODO: say why"] {
            assert!(is_placeholder(text), "{text:?}");
        }
        for text in ["wider is better", "Todoist-style batching helps"] {
            assert!(!is_placeholder(text), "{text:?}");
        }
    }

    #[test]
    fn durations_take_seconds_or_text() {
        let secs = |value: toml::Value| duration_secs(&value, "t");
        assert_eq!(secs(toml::Value::Integer(90)), Ok(90));
        assert_eq!(secs(toml::Value::String("1h 30m".into())), Ok(5400));
        assert!(secs(toml::Value::Integer(-1)).is_err());
        assert!(secs(toml::Value::Boolean(true)).is_err());
    }

    #[test]
    fn a_suite_entry_is_file_and_function() {
        assert!(is_entry("score.py:score"));
        assert!(!is_entry("score.py"));
        assert!(!is_entry(":score"));
        assert!(!is_entry("score.py:"));
    }

    #[test]
    fn dataset_handles_are_replaced_at_any_depth() {
        let args = json!({"a": "dataset://x@1", "b": ["dataset://y@2", "plain"], "c": {"d": 1}});
        let replaced = replace_pins(&args, &mut |uri: &str| Ok(format!("sha-of-{uri}"))).unwrap();
        assert_eq!(
            replaced,
            json!({
                "a": "sha-of-dataset://x@1",
                "b": ["sha-of-dataset://y@2", "plain"],
                "c": {"d": 1},
            })
        );
    }
}
