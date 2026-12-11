// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What a person declares: the experiment (`experiment.toml`), its suite,
//! metrics and policies, and the arms.
//!
//! The TOML parsers refuse unknown keys through mirrors of these types
//! (package EX-spec); the types themselves ignore them, like every reader of a
//! recorded line.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{ARM_SCHEMA, EVAL_CODE_KEY, EXPERIMENT_SCHEMA, RESOLVED_ARM_SCHEMA};
use crate::admission::{QueueClass, ResourceNeeds};
use crate::builder::is_default;
use crate::cookbook::{ArgDecl, DataPin, NodeDecl};

// ── metrics and statistics ──────────────────────────────────────────

/// Which way a metric is better.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// Lower is better.
    Minimize,
    /// Higher is better.
    Maximize,
}

impl Direction {
    /// Parse the `max`/`min` vocabulary the HPO manifests already use, so a
    /// multi-objective study config does not invent a second spelling of the
    /// same idea.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "max" | "maximize" => Some(Self::Maximize),
            "min" | "minimize" => Some(Self::Minimize),
            _ => None,
        }
    }
}

/// What a metric is for.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricRole {
    /// The arm is meant to improve it.
    Target,
    /// The arm must not make it worse by more than `margin`.
    Guardrail,
    /// Reported, such as time or money.
    Cost,
    /// Reported.
    Info,
}

/// How one metric counts in a verdict.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricPolicy {
    /// The metric's name in this experiment.
    pub metric: String,
    /// Its key in the scorecard, when that differs from `metric`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Which way is better.
    pub direction: Direction,
    /// What it is for.
    pub role: MetricRole,
    /// The smallest improvement worth having (targets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_effect: Option<f64>,
    /// How much worse is still acceptable (guardrails).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// The unit, for people.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// Comparability keys this metric needs equal on both sides, beyond
    /// [`ExperimentSpec::comparability`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
}

impl MetricPolicy {
    /// `metric`, better in `direction`, counted as `role`.
    pub fn new(metric: impl Into<String>, direction: Direction, role: MetricRole) -> Self {
        Self {
            metric: metric.into(),
            source: None,
            direction,
            role,
            min_effect: None,
            margin: None,
            unit: None,
            requires: Vec::new(),
        }
    }

    /// The metric's key in the scorecard.
    pub fn scorecard_key(&self) -> &str {
        self.source.as_deref().unwrap_or(&self.metric)
    }
}

builders!(MetricPolicy {
    with_source(source: Option<String>),
    with_min_effect(min_effect: Option<f64>),
    with_margin(margin: Option<f64>),
    with_unit(unit: Option<String>),
    with_requires(requires: Vec<String>),
});

/// Whether one winning target is enough.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TargetRule {
    /// At least one target must win and none may lose.
    #[default]
    Any,
    /// Every target must win.
    All,
}

/// Which seeds a checkpoint-level verdict tests.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Replication {
    /// The first declared seed, the checkpoint that can be promoted.
    #[default]
    FirstSeed,
    /// Every declared seed's checkpoint must win.
    EachSeed,
}

/// What a verdict is about (D6).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StatsLevel {
    /// Two checkpoints, compared item by item.
    #[default]
    Checkpoint,
    /// Two configs, compared over their seeds.
    Config,
    /// Config level when both sides have enough seeds for that test to reach a
    /// decision, else checkpoint level. The comparison engine settles it, so
    /// [`ExpVerdict::level`](super::ExpVerdict::level) is never this.
    Auto,
}

/// How arms made by a sweep share the error rate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArmFamily {
    /// Each arm is tested alone.
    PerArm,
    /// Every generated arm is tested at family size
    /// [`ArmRules::max_generated`], so many small sweeps cost as much as one
    /// large one.
    #[default]
    Cap,
}

/// The settings of the statistical tests.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct StatsPolicy {
    /// The chance of calling a target better when it is not.
    pub alpha: f64,
    /// The same for guardrails.
    pub guardrail_alpha: f64,
    /// The chance of finding a real effect that the sample sizes in
    /// [`Needs`](super::Needs) aim at.
    pub power: f64,
    /// Monte Carlo resamples, where a test is not exact.
    pub resamples: u32,
    /// The seed of every resampling stream.
    pub rng_seed: u64,
    /// Whether one winning target is enough.
    pub target_rule: TargetRule,
    /// Planned tests of one config against one champion. Each runs at
    /// `alpha / max_looks`.
    pub max_looks: u32,
    /// What a verdict is about.
    pub level: StatsLevel,
    /// Which seeds a checkpoint-level verdict tests.
    pub replication: Replication,
    /// How arms made by a sweep share `alpha`.
    pub generated_family: ArmFamily,
    /// The fewest units a test against a shifted null needs.
    pub min_units_shifted: u32,
}

impl Default for StatsPolicy {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            guardrail_alpha: 0.05,
            power: 0.8,
            resamples: 9999,
            rng_seed: 0x424C_5554_4558_5031, // "BLUTEXP1"
            target_rule: TargetRule::default(),
            max_looks: 1,
            level: StatsLevel::default(),
            replication: Replication::default(),
            generated_family: ArmFamily::default(),
            min_units_shifted: 30,
        }
    }
}

impl StatsPolicy {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(StatsPolicy {
    with_alpha(alpha: f64),
    with_guardrail_alpha(guardrail_alpha: f64),
    with_power(power: f64),
    with_resamples(resamples: u32),
    with_rng_seed(rng_seed: u64),
    with_target_rule(target_rule: TargetRule),
    with_max_looks(max_looks: u32),
    with_level(level: StatsLevel),
    with_replication(replication: Replication),
    with_generated_family(generated_family: ArmFamily),
    with_min_units_shifted(min_units_shifted: u32),
});

/// The metrics of an experiment and how they are tested: what
/// `policy_hash` covers.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricSet {
    /// One policy per metric.
    pub metrics: Vec<MetricPolicy>,
    /// The test settings.
    #[serde(default)]
    pub stats: StatsPolicy,
}

impl MetricSet {
    /// `metrics`, tested with the default settings.
    pub fn new(metrics: Vec<MetricPolicy>) -> Self {
        Self {
            metrics,
            stats: StatsPolicy::default(),
        }
    }
}

builders!(MetricSet {
    with_stats(stats: StatsPolicy),
});

// ── policies ────────────────────────────────────────────────────────

/// Who moves `@champion` after a promote verdict.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PromotionPolicy {
    /// The engine.
    Auto,
    /// A person, with `blut exp promote`.
    #[default]
    Approve,
}

/// What an approval covers.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalRule {
    /// Submitting a trial approves it.
    #[default]
    OnEnqueue,
    /// Each trial waits for `blut exp approve` before its first launch.
    EachLaunch,
}

/// What the experiment may spend. An absent limit means there is none.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetSpec {
    /// GPU time over all trials, in hours.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_hours: Option<f64>,
    /// Time from the first trial to the last, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_secs: Option<u64>,
    /// Money, in millionths of a US dollar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usd_micros: Option<u64>,
    /// A trial is stopped after this many times its estimate.
    #[serde(default = "default_timeout_factor")]
    pub timeout_factor: f64,
}

fn default_timeout_factor() -> f64 {
    3.0
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self {
            gpu_hours: None,
            wall_secs: None,
            usd_micros: None,
            timeout_factor: default_timeout_factor(),
        }
    }
}

impl BudgetSpec {
    /// No limits.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(BudgetSpec {
    with_gpu_hours(gpu_hours: Option<f64>),
    with_wall_secs(wall_secs: Option<u64>),
    with_usd_micros(usd_micros: Option<u64>),
    with_timeout_factor(timeout_factor: f64),
});

/// The seeds an arm is trained with, in order. The first one gives the
/// checkpoint that can be promoted.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SeedPolicy {
    /// The declared seeds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub list: Vec<u64>,
    /// How many of them an arm gets. `None` lets the submit choose: every
    /// listed seed when that is quick, else one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_arm: Option<u32>,
}

impl SeedPolicy {
    /// The declared seeds, in order.
    pub fn new(list: Vec<u64>) -> Self {
        Self {
            list,
            per_arm: None,
        }
    }
}

builders!(SeedPolicy {
    with_per_arm(per_arm: Option<u32>),
});

/// How a trial's seed and run name reach the recipe, and which of its
/// arguments an arm may not change.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrialKeys {
    /// Dotted path of the recipe argument that takes the seed.
    pub seed_arg: String,
    /// Dotted path of the argument that takes the run name, if there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_arg: Option<String>,
    /// Arguments every trial gets, by dotted path.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fixed: BTreeMap<String, Value>,
    /// Dotted paths an arm may not change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locked: Vec<String>,
}

impl TrialKeys {
    /// The seed goes to `seed_arg`.
    pub fn new(seed_arg: impl Into<String>) -> Self {
        Self {
            seed_arg: seed_arg.into(),
            ..Self::default()
        }
    }

    /// The paths that differ between trials of one config: the seed and the
    /// run name. A config fingerprint leaves them out.
    pub fn per_trial(&self) -> Vec<String> {
        std::iter::once(&self.seed_arg)
            .chain(&self.run_arg)
            .cloned()
            .collect()
    }
}

builders!(TrialKeys {
    with_run_arg(run_arg: Option<String>),
    with_fixed(fixed: BTreeMap<String, Value>),
    with_locked(locked: Vec<String>),
});

/// When the champion is scored again.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum RescoreChampion {
    /// Beside every trial. It is a cache hit when nothing changed.
    #[default]
    PerTrial,
    /// Never: its recorded scorecard is used.
    Pinned,
}

/// What every checkpoint is scored on. Exactly one of `name`, `recipe` and
/// `score` is set.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SuiteSpec {
    /// A suite a cookbook supplies ([`SuiteDef`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// An eval recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// The recipe argument that takes the model's path. Empty for a suite by
    /// `name` or `score`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model_arg: String,
    /// The recipe's or the scorer's other arguments.
    #[serde(default, skip_serializing_if = "is_empty_args")]
    pub args: Value,
    /// The `dataset://` inputs it is pinned to.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub datasets: Vec<String>,
    /// When the champion is scored again.
    #[serde(default, skip_serializing_if = "is_default")]
    pub rescore_champion: RescoreChampion,
    /// A scoring function in the project, `file.py:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<String>,
    /// Files to add to what the scorer's file imports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    /// Data files the scorer reads, pinned by hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<String>,
    /// A function that loads a checkpoint which names no loader of its own,
    /// `file.py:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
    /// The interpreter that scores a checkpoint which names none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    /// Host needs of a scoring run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
}

/// Whether `args` holds no argument: absent, or an empty object.
fn is_empty_args(args: &Value) -> bool {
    args.is_null() || args.as_object().is_some_and(serde_json::Map::is_empty)
}

impl SuiteSpec {
    /// The cookbook suite `name`.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::default()
        }
    }

    /// The eval recipe `recipe`, whose argument `model_arg` takes the model.
    pub fn from_recipe(recipe: impl Into<String>, model_arg: impl Into<String>) -> Self {
        Self {
            recipe: Some(recipe.into()),
            model_arg: model_arg.into(),
            ..Self::default()
        }
    }

    /// The scoring function `score`, `file.py:function`.
    pub fn from_score(score: impl Into<String>) -> Self {
        Self {
            score: Some(score.into()),
            ..Self::default()
        }
    }
}

builders!(SuiteSpec {
    with_args(args: Value),
    with_datasets(datasets: Vec<String>),
    with_rescore_champion(rescore_champion: RescoreChampion),
    with_files(files: Vec<String>),
    with_data(data: Vec<String>),
    with_loader(loader: Option<String>),
    with_python(python: Option<String>),
    with_needs(needs: Option<ResourceNeeds>),
});

/// A suite as it was frozen, so an edit of the scorer cannot reach a trial
/// that is already queued. The suite hash of a `score` suite covers exactly
/// this.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SuitePins {
    /// What is called: the suite's `file.py:function`.
    pub entry: String,
    /// The code snapshot that holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Import folders of that snapshot, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pythonpath: Vec<String>,
    /// The data files it reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<DataPin>,
    /// SHA-256 of the engine's scoring helper.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helper: Option<String>,
    /// The scorer's arguments.
    #[serde(default, skip_serializing_if = "is_empty_args")]
    pub args: Value,
}

impl SuitePins {
    /// Pins for `entry`.
    pub fn new(entry: impl Into<String>) -> Self {
        Self {
            entry: entry.into(),
            code: None,
            pythonpath: Vec::new(),
            data: Vec::new(),
            helper: None,
            args: Value::Null,
        }
    }
}

builders!(SuitePins {
    with_code(code: Option<String>),
    with_pythonpath(pythonpath: Vec<String>),
    with_data(data: Vec<DataPin>),
    with_helper(helper: Option<String>),
    with_args(args: Value),
});

/// Why a trial attempt ended that may be worth another.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RetryCause {
    /// The process that drove the trial died.
    DriverLost,
    /// The unit passed its own memory limit.
    Oom,
    /// The kernel killed it because the host ran out of memory.
    Preempted,
    /// The machine it ran on went away.
    HostLost,
    /// Another process still held its checkpoint slot.
    CheckpointBusy,
}

impl RetryCause {
    /// Every cause.
    pub const ALL: [RetryCause; 5] = [
        RetryCause::DriverLost,
        RetryCause::Oom,
        RetryCause::Preempted,
        RetryCause::HostLost,
        RetryCause::CheckpointBusy,
    ];
}

/// When a failed trial attempt is tried again.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct RetrySpec {
    /// Attempts in all, the first included.
    pub attempts: u32,
    /// The causes that get another attempt.
    pub on: Vec<RetryCause>,
    /// Exit codes that also do.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub exit_codes: Vec<i32>,
    /// Seconds to wait before the next attempt.
    pub backoff_secs: u64,
}

impl Default for RetrySpec {
    fn default() -> Self {
        Self {
            attempts: 3,
            on: RetryCause::ALL.to_vec(),
            exit_codes: Vec::new(),
            backoff_secs: 30,
        }
    }
}

impl RetrySpec {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(RetrySpec {
    with_attempts(attempts: u32),
    with_on(on: Vec<RetryCause>),
    with_exit_codes(exit_codes: Vec<i32>),
    with_backoff_secs(backoff_secs: u64),
});

/// When a trial that is behind the champion's curve is stopped.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StopRule {
    /// Worse than every champion seed by more than `margin`, `patience` times
    /// in a row.
    Margin {
        /// How much worse.
        margin: f64,
        /// How many observations in a row.
        patience: u32,
    },
    /// Worse than percentile `p` of the champion seeds.
    Percentile {
        /// 0 to 100.
        p: f64,
    },
    /// Successive halving against the champion seeds.
    Asha {
        /// The first budget at which a trial is judged.
        min: u64,
        /// The largest budget.
        max: u64,
        /// One in `eta` continues.
        eta: u32,
    },
}

/// Early stopping against the champion's curve.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EarlyStopSpec {
    /// The training metric that is watched.
    pub metric: String,
    /// The key of a progress line that counts the budget.
    #[serde(default = "default_budget_key")]
    pub budget_key: String,
    /// When to stop.
    pub rule: StopRule,
    /// Budget before which nothing is stopped.
    #[serde(default, skip_serializing_if = "is_default")]
    pub grace: u64,
    /// Arguments whose change makes the curves incomparable, by dotted path.
    /// An arm that changes one is never stopped early.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invariant_keys: Vec<String>,
}

fn default_budget_key() -> String {
    "epoch".to_string()
}

impl EarlyStopSpec {
    /// Watch `metric` and stop by `rule`, counting epochs.
    pub fn new(metric: impl Into<String>, rule: StopRule) -> Self {
        Self {
            metric: metric.into(),
            budget_key: default_budget_key(),
            rule,
            grace: 0,
            invariant_keys: Vec::new(),
        }
    }
}

builders!(EarlyStopSpec {
    with_budget_key(budget_key: String),
    with_grace(grace: u64),
    with_invariant_keys(invariant_keys: Vec<String>),
});

/// Where a tracker mirror files a run.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackHints {
    /// The tracker's project or experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// The group within it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// The configured sinks to mirror to. Empty follows the routes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mirror: Vec<String>,
}

impl TrackHints {
    /// No hints.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(TrackHints {
    with_project(project: Option<String>),
    with_group(group: Option<String>),
    with_tags(tags: Vec<String>),
    with_mirror(mirror: Vec<String>),
});

/// Limits on the arms of an experiment.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ArmRules {
    /// The most arms sweeps may create, at least 1. It is also the family size
    /// they are tested at ([`ArmFamily::Cap`]).
    pub max_generated: u32,
    /// Whether an arm may set an argument the recipe's schema leaves open.
    pub allow_open_paths: bool,
}

impl Default for ArmRules {
    fn default() -> Self {
        Self {
            max_generated: 16,
            allow_open_paths: true,
        }
    }
}

impl ArmRules {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(ArmRules {
    with_max_generated(max_generated: u32),
    with_allow_open_paths(allow_open_paths: bool),
});

/// What `model://<model>@arm.<arm>` may be used for.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct UsePolicy {
    /// Whether an arm's model may be used before it has a verdict.
    pub allow_unverified: bool,
}

impl Default for UsePolicy {
    fn default() -> Self {
        Self {
            allow_unverified: true,
        }
    }
}

impl UsePolicy {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(UsePolicy {
    with_allow_unverified(allow_unverified: bool),
});

/// The check of an arm before its first trial.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct PreflightSpec {
    /// Whether the driver runs one that has not run.
    pub enabled: bool,
    /// Running time of the smoke run, in seconds (10 to 600).
    pub run_secs: u32,
    /// Training steps after which the smoke run has seen enough.
    pub smoke_steps: u32,
}

impl Default for PreflightSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            run_secs: 120,
            smoke_steps: 50,
        }
    }
}

impl PreflightSpec {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(PreflightSpec {
    with_enabled(enabled: bool),
    with_run_secs(run_secs: u32),
    with_smoke_steps(smoke_steps: u32),
});

/// A script as the thing an experiment trains.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScriptTarget {
    /// How to run it: the same declaration as a cookbook node.
    pub decl: NodeDecl,
    /// The interpreter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    /// The lock file to record and compare with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lock: Option<String>,
    /// The project folder that is copied. `None` is the folder that holds
    /// `experiments/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    /// Files to copy although git ignores them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include: Vec<String>,
    /// Files to leave out of the copy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
}

impl ScriptTarget {
    /// The program `decl` declares.
    pub fn new(decl: NodeDecl) -> Self {
        Self {
            decl,
            python: None,
            lock: None,
            root: None,
            include: Vec::new(),
            exclude: Vec::new(),
        }
    }
}

builders!(ScriptTarget {
    with_python(python: Option<String>),
    with_lock(lock: Option<String>),
    with_root(root: Option<String>),
    with_include(include: Vec<String>),
    with_exclude(exclude: Vec<String>),
});

// ── the experiment ──────────────────────────────────────────────────

/// One experiment, as `experiment.toml` declares it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentSpec {
    /// Always [`EXPERIMENT_SCHEMA`].
    pub schema: String,
    /// The experiment's name ([`is_valid_exp_name`](super::is_valid_exp_name)).
    pub name: String,
    /// The owning tenant. Empty is the default one.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tenant: String,
    /// What it is about.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The recipe that trains. For a script target, `cookbook::NODE_RECIPE`.
    pub recipe: String,
    /// The model name whose `@champion` it moves.
    pub model: String,
    /// The stage whose output is the model. It is declared, so the engine
    /// never guesses it from an artifact kind. For a script target,
    /// `exp-<experiment>.train`.
    pub model_stage: String,
    /// How a trial's seed and run name reach the recipe.
    pub trial: TrialKeys,
    /// Host needs of the training node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
    /// The longest one training run may take, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// The seeds of an arm.
    #[serde(default)]
    pub seeds: SeedPolicy,
    /// What every checkpoint is scored on.
    pub suite: SuiteSpec,
    /// The metrics and how they are tested.
    pub metrics: MetricSet,
    /// Who moves `@champion`.
    #[serde(default)]
    pub promotion: PromotionPolicy,
    /// What an approval covers.
    #[serde(default)]
    pub approval: ApprovalRule,
    /// What it may spend.
    #[serde(default)]
    pub budget: BudgetSpec,
    /// The queue class of its trials. `None` is batch; interactive and ci are
    /// refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<QueueClass>,
    /// The fair-share key. `None` derives it from the repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Queue priority, [`PRIORITY_MIN`](super::PRIORITY_MIN) to
    /// [`PRIORITY_MAX`](super::PRIORITY_MAX).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i8>,
    /// Keys that must be equal on both sides of a comparison.
    #[serde(default = "default_comparability")]
    pub comparability: Vec<String>,
    /// Where a tracker mirror files its runs.
    #[serde(default, skip_serializing_if = "is_default")]
    pub track: TrackHints,
    /// Trials that may run at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallel: Option<u32>,
    /// When a failed attempt is tried again.
    #[serde(default)]
    pub retry: RetrySpec,
    /// Early stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stop: Option<EarlyStopSpec>,
    /// Limits on the arms.
    #[serde(default)]
    pub arms: ArmRules,
    /// What an arm's model may be used for.
    #[serde(default)]
    pub use_policy: UsePolicy,
    /// The script it trains. `None` for a recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<ScriptTarget>,
    /// The check before an arm's first trial.
    #[serde(default, skip_serializing_if = "is_default")]
    pub preflight: PreflightSpec,
}

fn default_comparability() -> Vec<String> {
    vec![EVAL_CODE_KEY.to_string()]
}

impl ExperimentSpec {
    /// Experiment `name`: `recipe` trains `model`, which is the output of
    /// stage `model_stage`, scored on `suite` by `metrics`.
    pub fn new(
        name: impl Into<String>,
        recipe: impl Into<String>,
        model: impl Into<String>,
        model_stage: impl Into<String>,
        trial: TrialKeys,
        suite: SuiteSpec,
        metrics: MetricSet,
    ) -> Self {
        Self {
            schema: EXPERIMENT_SCHEMA.to_string(),
            name: name.into(),
            tenant: String::new(),
            description: None,
            recipe: recipe.into(),
            model: model.into(),
            model_stage: model_stage.into(),
            trial,
            needs: None,
            timeout_secs: None,
            seeds: SeedPolicy::default(),
            suite,
            metrics,
            promotion: PromotionPolicy::default(),
            approval: ApprovalRule::default(),
            budget: BudgetSpec::default(),
            class: None,
            project: None,
            priority: None,
            comparability: default_comparability(),
            track: TrackHints::default(),
            max_parallel: None,
            retry: RetrySpec::default(),
            early_stop: None,
            arms: ArmRules::default(),
            use_policy: UsePolicy::default(),
            target: None,
            preflight: PreflightSpec::default(),
        }
    }
}

builders!(ExperimentSpec {
    with_tenant(tenant: String),
    with_description(description: Option<String>),
    with_needs(needs: Option<ResourceNeeds>),
    with_timeout_secs(timeout_secs: Option<u64>),
    with_seeds(seeds: SeedPolicy),
    with_promotion(promotion: PromotionPolicy),
    with_approval(approval: ApprovalRule),
    with_budget(budget: BudgetSpec),
    with_class(class: Option<QueueClass>),
    with_project(project: Option<String>),
    with_priority(priority: Option<i8>),
    with_comparability(comparability: Vec<String>),
    with_track(track: TrackHints),
    with_max_parallel(max_parallel: Option<u32>),
    with_retry(retry: RetrySpec),
    with_early_stop(early_stop: Option<EarlyStopSpec>),
    with_arms(arms: ArmRules),
    with_use_policy(use_policy: UsePolicy),
    with_target(target: Option<ScriptTarget>),
    with_preflight(preflight: PreflightSpec),
});

// ── what a cookbook supplies ────────────────────────────────────────

/// A suite a cookbook offers by name.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SuiteDef {
    /// The name `[suite] name` uses.
    pub name: String,
    /// What it measures.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// The suite.
    pub suite: SuiteSpec,
}

impl SuiteDef {
    /// `suite`, offered as `name`.
    pub fn new(name: impl Into<String>, suite: SuiteSpec) -> Self {
        Self {
            name: name.into(),
            description: String::new(),
            suite,
        }
    }
}

builders!(SuiteDef {
    with_description(description: String),
});

/// A metric a cookbook describes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MetricDef {
    /// The metric's name.
    pub name: String,
    /// Which way is better.
    pub direction: Direction,
    /// The unit, for people.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// What it measures.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
}

impl MetricDef {
    /// `name`, better in `direction`.
    pub fn new(name: impl Into<String>, direction: Direction) -> Self {
        Self {
            name: name.into(),
            direction,
            unit: None,
            description: String::new(),
        }
    }
}

builders!(MetricDef {
    with_unit(unit: Option<String>),
    with_description(description: String),
});

/// What a cookbook knows about using one of its recipes in an experiment.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentHints {
    /// The stage whose output is the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_stage: Option<String>,
    /// The argument that takes the seed, by dotted path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_arg: Option<String>,
    /// The argument that takes the run name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_arg: Option<String>,
    /// Arguments an arm should not change.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub locked: Vec<String>,
}

impl ExperimentHints {
    /// No hints.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(ExperimentHints {
    with_model_stage(model_stage: Option<String>),
    with_seed_arg(seed_arg: Option<String>),
    with_run_arg(run_arg: Option<String>),
    with_locked(locked: Vec<String>),
});

// ── arms ────────────────────────────────────────────────────────────

/// What kind of author made an arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AuthorKind {
    /// A person.
    User,
    /// A program acting for one.
    Agent,
}

/// Who made an arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Author {
    /// A person or an agent.
    pub kind: AuthorKind,
    /// Their name.
    pub id: String,
    /// The person an agent acted for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_behalf_of: Option<String>,
}

impl Author {
    /// Author `id` of kind `kind`.
    pub fn new(kind: AuthorKind, id: impl Into<String>) -> Self {
        Self {
            kind,
            id: id.into(),
            on_behalf_of: None,
        }
    }
}

builders!(Author {
    with_on_behalf_of(on_behalf_of: Option<String>),
});

/// What an arm starts from, and what that was when the arm was resolved.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ParentRef {
    /// As written: `@champion`, `arm:<name>`, `job:<id>` or `defaults`.
    pub reference: String,
    /// The model it meant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The job that trained that model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<String>,
    /// Its config fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    /// How many times the champion had moved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion_seq: Option<u64>,
}

impl ParentRef {
    /// The parent `reference` names.
    pub fn new(reference: impl Into<String>) -> Self {
        Self {
            reference: reference.into(),
            model: None,
            job: None,
            fingerprint: None,
            champion_seq: None,
        }
    }
}

builders!(ParentRef {
    with_model(model: Option<String>),
    with_job(job: Option<String>),
    with_fingerprint(fingerprint: Option<String>),
    with_champion_seq(champion_seq: Option<u64>),
});

/// The seeds one arm asks for.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SeedSpec {
    /// The first so many of the experiment's list.
    Count(u32),
    /// These, in order.
    List(Vec<u64>),
}

/// How a sweep made an arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GeneratorRecord {
    /// The sampler.
    pub algo: String,
    /// SHA-256 of the search space.
    pub space_sha: String,
    /// The sampler's seed.
    pub seed: u64,
    /// The arm's place in the batch.
    pub index: u32,
    /// The sweep that made it.
    pub batch_id: String,
    /// How many arms that sweep made. Informational: statistics use
    /// [`ArmRules::max_generated`].
    pub batch_size: u32,
    /// Digest of the results the sampler had seen.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub history_digest: String,
}

impl GeneratorRecord {
    /// Arm `index` of the `batch_size` that `algo`, seeded with `seed`, drew
    /// from the space `space_sha`.
    pub fn new(
        algo: impl Into<String>,
        space_sha: impl Into<String>,
        seed: u64,
        batch_id: impl Into<String>,
        index: u32,
        batch_size: u32,
    ) -> Self {
        Self {
            algo: algo.into(),
            space_sha: space_sha.into(),
            seed,
            index,
            batch_id: batch_id.into(),
            batch_size,
            history_digest: String::new(),
        }
    }
}

builders!(GeneratorRecord {
    with_history_digest(history_digest: String),
});

/// What an arm changes about the script it starts from. Scalars replace,
/// `args` merges by name, and the lists add.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmScript {
    /// The program and its arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<Vec<String>>,
    /// Or the function, `module:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call: Option<String>,
    /// Declared arguments.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, ArgDecl>,
    /// The function that rebuilds the model, `file.py:function`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
    /// Where the program saves the model, when it ignores the output folder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saves: Option<String>,
    /// The interpreter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<String>,
    /// Data files, pinned by hash.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data: Vec<String>,
    /// Files to copy although git ignores them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub include: Vec<String>,
    /// Files to leave out of the copy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
    /// Arguments that make it finish in seconds.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub smoke: BTreeMap<String, Value>,
    /// Host needs, such as `gpu=1,vram=8G`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
}

impl ArmScript {
    /// No change.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(ArmScript {
    with_run(run: Option<Vec<String>>),
    with_call(call: Option<String>),
    with_args(args: BTreeMap<String, ArgDecl>),
    with_loader(loader: Option<String>),
    with_saves(saves: Option<String>),
    with_python(python: Option<String>),
    with_data(data: Vec<String>),
    with_include(include: Vec<String>),
    with_exclude(exclude: Vec<String>),
    with_smoke(smoke: BTreeMap<String, Value>),
    with_needs(needs: Option<String>),
});

/// One arm, as its file declares it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmSpec {
    /// Always [`ARM_SCHEMA`].
    pub schema: String,
    /// The arm's name ([`is_valid_arm_name`](super::is_valid_arm_name)).
    pub name: String,
    /// Why it should be better.
    pub hypothesis: String,
    /// Who made it.
    pub author: Author,
    /// Free labels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// When, as an RFC 3339 time.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub created: String,
    /// Scored and reported, never promoted.
    #[serde(default, skip_serializing_if = "is_default")]
    pub control: bool,
    /// What it starts from.
    pub parent: ParentRef,
    /// Arguments it sets, as a nested object.
    #[serde(default, skip_serializing_if = "is_empty_args")]
    pub set: Value,
    /// Overrides that add (`+k=v`) or delete (`~k`) a key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overrides: Vec<String>,
    /// Its own seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeds: Option<SeedSpec>,
    /// The sweep that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<GeneratorRecord>,
    /// What it changes about the script.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ArmScript>,
}

impl ArmSpec {
    /// Arm `name`, made by `author` from `parent` to test `hypothesis`.
    pub fn new(
        name: impl Into<String>,
        hypothesis: impl Into<String>,
        author: Author,
        parent: ParentRef,
    ) -> Self {
        Self {
            schema: ARM_SCHEMA.to_string(),
            name: name.into(),
            hypothesis: hypothesis.into(),
            author,
            tags: Vec::new(),
            created: String::new(),
            control: false,
            parent,
            set: Value::Null,
            overrides: Vec::new(),
            seeds: None,
            generator: None,
            script: None,
        }
    }
}

builders!(ArmSpec {
    with_tags(tags: Vec<String>),
    with_created(created: String),
    with_control(control: bool),
    with_set(set: Value),
    with_overrides(overrides: Vec<String>),
    with_seeds(seeds: Option<SeedSpec>),
    with_generator(generator: Option<GeneratorRecord>),
    with_script(script: Option<ArmScript>),
});

/// Where a difference between an arm and its parent comes from.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeltaOrigin {
    /// The arm's `[set]`.
    Set,
    /// An entry of its `overrides`.
    Override,
    /// [`TrialKeys::fixed`].
    Fixed,
    /// Nobody asked for it: the parent or a default moved.
    Drift,
}

/// One argument that differs between an arm and its parent.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArgDelta {
    /// The argument, by dotted path.
    pub path: String,
    /// The parent's value. `None` when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Value>,
    /// The arm's value. `None` when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<Value>,
    /// Where the difference comes from.
    pub origin: DeltaOrigin,
}

impl ArgDelta {
    /// `path` differs because of `origin`.
    pub fn new(path: impl Into<String>, origin: DeltaOrigin) -> Self {
        Self {
            path: path.into(),
            parent: None,
            arm: None,
            origin,
        }
    }
}

builders!(ArgDelta {
    with_parent(parent: Option<Value>),
    with_arm(arm: Option<Value>),
});

/// What a script arm trains, with its code and environment pinned.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedTarget {
    /// The recipe.
    pub recipe: String,
    /// The stage or node whose output is the model.
    pub model_stage: String,
    /// How the seed and run name reach it.
    pub trial: TrialKeys,
    /// Host needs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
    /// The code snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// The environment snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub env: Option<String>,
    /// The function that rebuilds the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loader: Option<String>,
    /// The merged declaration, so a later arm can start from it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decl: Option<NodeDecl>,
    /// Whether the program uses its seed. Several seeds of one that does not
    /// would be copies.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub uses_seed: bool,
}

fn default_true() -> bool {
    true
}

fn is_true(value: &bool) -> bool {
    *value
}

impl ResolvedTarget {
    /// `recipe`, whose `model_stage` makes the model.
    pub fn new(
        recipe: impl Into<String>,
        model_stage: impl Into<String>,
        trial: TrialKeys,
    ) -> Self {
        Self {
            recipe: recipe.into(),
            model_stage: model_stage.into(),
            trial,
            needs: None,
            code: None,
            env: None,
            loader: None,
            decl: None,
            uses_seed: true,
        }
    }
}

builders!(ResolvedTarget {
    with_needs(needs: Option<ResourceNeeds>),
    with_code(code: Option<String>),
    with_env(env: Option<String>),
    with_loader(loader: Option<String>),
    with_decl(decl: Option<NodeDecl>),
    with_uses_seed(uses_seed: bool),
});

/// An arm with every argument settled.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedArm {
    /// Always [`RESOLVED_ARM_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub exp: String,
    /// The arm.
    pub arm: String,
    /// What the fingerprint is keyed on: the recipe, or `node` for a script.
    pub target_id: String,
    /// The full arguments without the trial keys. For a script arm, the
    /// [`NodeArgs`](crate::cookbook::NodeArgs) without its seed.
    pub args: Value,
    /// The config fingerprint.
    pub fingerprint: String,
    /// What it started from.
    pub parent: ParentRef,
    /// What it changes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deltas: Vec<ArgDelta>,
    /// Paths the recipe's schema could not check.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unchecked: Vec<String>,
    /// SHA-256 of the recipe's argument schema.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub recipe_schema_sha: String,
    /// What a person should know.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The arm's own target. `None` is the experiment's recipe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<ResolvedTarget>,
}

impl ResolvedArm {
    /// `arm` of `exp`: `target_id` with `args`, fingerprinted as
    /// `fingerprint`.
    pub fn new(
        exp: impl Into<String>,
        arm: impl Into<String>,
        target_id: impl Into<String>,
        args: Value,
        fingerprint: impl Into<String>,
        parent: ParentRef,
    ) -> Self {
        Self {
            schema: RESOLVED_ARM_SCHEMA.to_string(),
            exp: exp.into(),
            arm: arm.into(),
            target_id: target_id.into(),
            args,
            fingerprint: fingerprint.into(),
            parent,
            deltas: Vec::new(),
            unchecked: Vec::new(),
            recipe_schema_sha: String::new(),
            warnings: Vec::new(),
            target: None,
        }
    }
}

builders!(ResolvedArm {
    with_deltas(deltas: Vec<ArgDelta>),
    with_unchecked(unchecked: Vec<String>),
    with_recipe_schema_sha(recipe_schema_sha: String),
    with_warnings(warnings: Vec<String>),
    with_target(target: Option<ResolvedTarget>),
});

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn minimal() -> ExperimentSpec {
        ExperimentSpec::new(
            "digits",
            "train_toy",
            "digits",
            "train",
            TrialKeys::new("seed"),
            SuiteSpec::from_recipe("eval_toy", "model"),
            MetricSet::new(vec![MetricPolicy::new(
                "accuracy",
                Direction::Maximize,
                MetricRole::Target,
            )]),
        )
    }

    #[test]
    fn documented_defaults() {
        let spec = minimal();
        assert_eq!(spec.promotion, PromotionPolicy::Approve);
        assert_eq!(spec.approval, ApprovalRule::OnEnqueue);
        assert_eq!(spec.comparability, ["blut.eval_code"]);
        assert_eq!(spec.budget.gpu_hours, None);
        assert_eq!(spec.budget.timeout_factor, 3.0);
        assert_eq!(spec.arms.max_generated, 16);
        assert!(spec.arms.allow_open_paths && spec.use_policy.allow_unverified);
        assert_eq!(spec.retry.attempts, 3);
        assert_eq!(spec.retry.on, RetryCause::ALL);
        assert_eq!(spec.suite.rescore_champion, RescoreChampion::PerTrial);
        assert_eq!(
            (spec.preflight.run_secs, spec.preflight.smoke_steps),
            (120, 50)
        );

        let stats = StatsPolicy::default();
        assert_eq!(
            (stats.alpha, stats.guardrail_alpha, stats.power),
            (0.05, 0.05, 0.8)
        );
        assert_eq!((stats.resamples, stats.max_looks), (9999, 1));
        assert_eq!(stats.rng_seed.to_be_bytes(), *b"BLUTEXP1");
        assert_eq!(stats.level, StatsLevel::Checkpoint);
        assert_eq!(stats.generated_family, ArmFamily::Cap);
        assert_eq!(stats.min_units_shifted, 30);
    }

    /// The least a person can write reads back as the constructor's value.
    #[test]
    fn absent_fields_take_the_defaults() {
        let read: ExperimentSpec = serde_json::from_value(json!({
            "schema": "blut.experiment/v1", "name": "digits", "recipe": "train_toy",
            "model": "digits", "model_stage": "train", "trial": {"seed_arg": "seed"},
            "suite": {"recipe": "eval_toy", "model_arg": "model"},
            "metrics": {"metrics": [
                {"metric": "accuracy", "direction": "maximize", "role": "target"}
            ]},
        }))
        .unwrap();
        assert_eq!(read, minimal());
    }

    #[test]
    fn specs_round_trip_and_leave_out_what_is_unset() {
        let spec = minimal();
        let json = serde_json::to_value(&spec).unwrap();
        for absent in [
            "tenant",
            "description",
            "needs",
            "timeout_secs",
            "class",
            "project",
            "priority",
            "track",
            "max_parallel",
            "early_stop",
            "target",
            "preflight",
        ] {
            assert!(json.get(absent).is_none(), "{absent} is unset: {json}");
        }
        assert_eq!(
            serde_json::from_value::<ExperimentSpec>(json).unwrap(),
            spec
        );

        let full = spec
            .with_tenant("lab/dev")
            .with_timeout_secs(3600)
            .with_class(QueueClass::Batch)
            .with_priority(-8i8)
            .with_seeds(SeedPolicy::new(vec![0, 1, 2]).with_per_arm(2))
            .with_early_stop(
                EarlyStopSpec::new(
                    "loss",
                    StopRule::Margin {
                        margin: 0.1,
                        patience: 3,
                    },
                )
                .with_grace(5u64),
            )
            .with_preflight(PreflightSpec::new().with_run_secs(60u32))
            .with_target(ScriptTarget::new(NodeDecl::running(
                "train",
                vec!["python".into(), "train.py".into()],
            )));
        let text = serde_json::to_string(&full).unwrap();
        assert_eq!(serde_json::from_str::<ExperimentSpec>(&text).unwrap(), full);
    }

    #[test]
    fn records_ignore_fields_of_a_later_version() {
        let mut json = serde_json::to_value(minimal()).unwrap();
        json["from_the_future"] = json!(1);
        assert_eq!(
            serde_json::from_value::<ExperimentSpec>(json).unwrap(),
            minimal()
        );
    }

    #[test]
    fn trial_keys_name_the_per_trial_paths() {
        assert_eq!(TrialKeys::new("a.seed").per_trial(), ["a.seed"]);
        assert_eq!(
            TrialKeys::new("a.seed")
                .with_run_arg("run".to_string())
                .per_trial(),
            ["a.seed", "run"]
        );
    }

    #[test]
    fn a_metric_reads_its_own_scorecard_key() {
        let metric = MetricPolicy::new("r", Direction::Maximize, MetricRole::Target);
        assert_eq!(metric.scorecard_key(), "r");
        assert_eq!(
            metric.with_source("eval.r".to_string()).scorecard_key(),
            "eval.r"
        );
    }

    #[test]
    fn direction_keeps_its_spelling() {
        assert_eq!(
            serde_json::to_string(&Direction::Maximize).unwrap(),
            "\"maximize\""
        );
        assert_eq!(Direction::parse(" Min "), Some(Direction::Minimize));
        assert_eq!(Direction::parse("up"), None);
    }
}
