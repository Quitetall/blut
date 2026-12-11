// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The lines of `exp-ledger.jsonl` (D1): one [`ExpRecord`] per line, only
//! ever appended.
//!
//! Every payload carries the schema, the tenant and the time, and every one
//! but [`TrackerLinked`] an experiment. A reader counts a line of a kind it
//! does not know and reads on, so adding a kind is safe; changing the meaning
//! of one is not.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::EXP_LEDGER_SCHEMA;
use super::champion::{ChampionPins, ChampionRef, ChangeCause, Decider};
use super::preflight::{Finding, Measured, PreflightRecord};
use super::score::{ExpVerdict, Scorecard, VerdictAction};
use super::spec::{
    ApprovalRule, Author, BudgetSpec, GeneratorRecord, MetricSet, ParentRef, PromotionPolicy,
    ResolvedArm, SeedSpec, SuitePins,
};
use super::trial::{
    ApprovalState, StopDecision, TrialOutcome, TrialPurpose, TrialRefusal, TrialRole,
};
use crate::builder::is_default;

/// An experiment as it was declared. The newest line for a name counts.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentDeclared {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// SHA-256 of `experiment.toml`.
    pub spec_sha256: String,
    /// The directory it is in.
    pub spec_dir: String,
    /// The recipe that trains.
    pub recipe: String,
    /// The model name whose `@champion` it moves.
    pub model: String,
    /// The stage or node whose output is the model.
    pub model_stage: String,
    /// The suite.
    pub suite_hash: String,
    /// The metric policy.
    pub policy_hash: String,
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
    /// Keys that must be equal on both sides of a comparison.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comparability: Vec<String>,
    /// The fair-share key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Queue priority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i8>,
    /// Training metrics the views show as curves.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub display_curves: Vec<String>,
    /// The suite as it was frozen, for a `score` suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite_pins: Option<SuitePins>,
    /// Who.
    pub by: String,
}

impl ExperimentDeclared {
    /// `experiment`, whose `model_stage` of `recipe` makes `model`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        recipe: impl Into<String>,
        model: impl Into<String>,
        model_stage: impl Into<String>,
        metrics: MetricSet,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            spec_sha256: String::new(),
            spec_dir: String::new(),
            recipe: recipe.into(),
            model: model.into(),
            model_stage: model_stage.into(),
            suite_hash: String::new(),
            policy_hash: String::new(),
            metrics,
            promotion: PromotionPolicy::default(),
            approval: ApprovalRule::default(),
            budget: BudgetSpec::default(),
            comparability: Vec::new(),
            project: None,
            priority: None,
            display_curves: Vec::new(),
            suite_pins: None,
            by: String::new(),
        }
    }
}

builders!(ExperimentDeclared {
    with_spec_sha256(spec_sha256: String),
    with_spec_dir(spec_dir: String),
    with_suite_hash(suite_hash: String),
    with_policy_hash(policy_hash: String),
    with_promotion(promotion: PromotionPolicy),
    with_approval(approval: ApprovalRule),
    with_budget(budget: BudgetSpec),
    with_comparability(comparability: Vec<String>),
    with_project(project: Option<String>),
    with_priority(priority: Option<i8>),
    with_display_curves(display_curves: Vec<String>),
    with_suite_pins(suite_pins: Option<SuitePins>),
    with_by(by: String),
});

/// The experiment took a model name (D3).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelClaimed {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The model name.
    pub model: String,
    /// Who.
    pub by: String,
}

impl ModelClaimed {
    /// `experiment` took `model`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        model: impl Into<String>,
        by: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            model: model.into(),
            by: by.into(),
        }
    }
}

/// An arm, with everything it trains settled. The newest line for a name is
/// the arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmCreated {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The arm.
    pub arm: String,
    /// Which registration of that name this is, from 1. A name may be
    /// registered again while none of its trials has a scorecard. A trial
    /// belongs to the revision with its config fingerprint.
    #[serde(default = "first_revision", skip_serializing_if = "is_first_revision")]
    pub revision: u32,
    /// Scored and reported, never promoted.
    #[serde(default, skip_serializing_if = "is_default")]
    pub control: bool,
    /// What it started from.
    pub parent: ParentRef,
    /// Overrides that add or delete a key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overrides: Vec<String>,
    /// Arguments it sets.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub set: Value,
    /// Its config fingerprint.
    pub config_fingerprint: String,
    /// Why it should be better.
    pub hypothesis: String,
    /// Who made it.
    pub author: Author,
    /// Free labels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Its own seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeds: Option<SeedSpec>,
    /// The sweep that made it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<GeneratorRecord>,
    /// SHA-256 of its file.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub spec_sha256: String,
    /// Every argument, settled. Trials read this, never the file again.
    pub resolved: ResolvedArm,
}

fn first_revision() -> u32 {
    1
}

fn is_first_revision(revision: &u32) -> bool {
    *revision == 1
}

impl ArmCreated {
    /// The first revision of the arm `resolved` describes.
    pub fn new(
        tenant: impl Into<String>,
        at_unix: i64,
        hypothesis: impl Into<String>,
        author: Author,
        resolved: ResolvedArm,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: resolved.exp.clone(),
            at_unix,
            arm: resolved.arm.clone(),
            revision: first_revision(),
            control: false,
            parent: resolved.parent.clone(),
            overrides: Vec::new(),
            set: Value::Null,
            config_fingerprint: resolved.fingerprint.clone(),
            hypothesis: hypothesis.into(),
            author,
            tags: Vec::new(),
            seeds: None,
            generator: None,
            spec_sha256: String::new(),
            resolved,
        }
    }
}

builders!(ArmCreated {
    with_revision(revision: u32),
    with_control(control: bool),
    with_overrides(overrides: Vec<String>),
    with_set(set: Value),
    with_tags(tags: Vec<String>),
    with_seeds(seeds: Option<SeedSpec>),
    with_generator(generator: Option<GeneratorRecord>),
    with_spec_sha256(spec_sha256: String),
});

/// What was done with an arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArmState {
    /// It is not worth more trials.
    Killed,
    /// It waits.
    Parked,
    /// A verdict was against it, and a person agreed.
    Rejected,
    /// Its author took it back.
    Withdrawn,
    /// It is open again.
    Revived,
}

/// An arm was closed or opened again.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ArmDisposition {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The arm.
    pub arm: String,
    /// What was done.
    pub state: ArmState,
    /// Why.
    pub reason: String,
    /// Who.
    pub by: String,
    /// The verdict it rests on.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reference: String,
}

impl ArmDisposition {
    /// `by` made `arm` `state` because of `reason`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        arm: impl Into<String>,
        state: ArmState,
        reason: impl Into<String>,
        by: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            arm: arm.into(),
            state,
            reason: reason.into(),
            by: by.into(),
            reference: String::new(),
        }
    }
}

builders!(ArmDisposition {
    with_reference(reference: String),
});

/// A trial was queued.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrialQueued {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The arm.
    pub arm: String,
    /// The trial.
    pub trial_id: String,
    /// The seed.
    pub seed: u64,
    /// That seed's place in the arm's list.
    pub seed_index: u32,
    /// What it is for.
    pub purpose: TrialPurpose,
    /// The champion then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<ChampionRef>,
    /// Digest of that champion's pins.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pins_digest: String,
    /// The arm's config fingerprint, which names the revision it belongs to.
    pub config_fingerprint: String,
    /// What it is expected to need.
    pub projected_gpu_ms: u64,
    /// Whether it may start.
    pub approval: ApprovalState,
    /// Why a finished trial runs again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerun_reason: Option<String>,
    /// The suite it is scored with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite_hash: Option<String>,
    /// Who skipped its preflight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preflight_skipped: Option<String>,
}

impl TrialQueued {
    /// Seed `seed` (number `seed_index`) of `arm`, which may start.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        arm: impl Into<String>,
        seed: u64,
        seed_index: u32,
        purpose: TrialPurpose,
    ) -> Self {
        let (experiment, arm) = (experiment.into(), arm.into());
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            at_unix,
            trial_id: super::trial_id(&experiment, &arm, seed),
            experiment,
            arm,
            seed,
            seed_index,
            purpose,
            champion: None,
            pins_digest: String::new(),
            config_fingerprint: String::new(),
            projected_gpu_ms: 0,
            approval: ApprovalState::Granted,
            rerun_reason: None,
            suite_hash: None,
            preflight_skipped: None,
        }
    }
}

builders!(TrialQueued {
    with_champion(champion: Option<ChampionRef>),
    with_pins_digest(pins_digest: String),
    with_config_fingerprint(config_fingerprint: String),
    with_projected_gpu_ms(projected_gpu_ms: u64),
    with_approval(approval: ApprovalState),
    with_rerun_reason(rerun_reason: Option<String>),
    with_suite_hash(suite_hash: Option<String>),
    with_preflight_skipped(preflight_skipped: Option<String>),
});

/// A person approved a trial.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrialApproved {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The trial.
    pub trial_id: String,
    /// Who.
    pub by: String,
}

impl TrialApproved {
    /// `by` approved `trial_id`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        trial_id: impl Into<String>,
        by: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            trial_id: trial_id.into(),
            by: by.into(),
        }
    }
}

/// A job of a trial started. Until its [`TrialEnded`], its reservation counts
/// against the budget.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrialStarted {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The trial.
    pub trial_id: String,
    /// Which attempt of this role, from 1. Each is a new job (D12).
    pub attempt: u32,
    /// The job.
    pub job_id: String,
    /// What it does.
    pub role: TrialRole,
    /// The systemd unit that drives it. Empty in the foreground.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub unit: String,
    /// The host it runs on.
    pub host: String,
    /// What the budget holds for it.
    pub reserved_gpu_ms: u64,
    /// The running time after which it is stopped. 0 is no limit of its own.
    pub ceiling_ms: u64,
    /// Why early stopping is off, when it was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stop_disabled: Option<String>,
}

impl TrialStarted {
    /// Attempt `attempt` of `role`, as `job_id`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        trial_id: impl Into<String>,
        role: TrialRole,
        attempt: u32,
        job_id: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            trial_id: trial_id.into(),
            attempt,
            job_id: job_id.into(),
            role,
            unit: String::new(),
            host: String::new(),
            reserved_gpu_ms: 0,
            ceiling_ms: 0,
            early_stop_disabled: None,
        }
    }
}

builders!(TrialStarted {
    with_unit(unit: String),
    with_host(host: String),
    with_reserved_gpu_ms(reserved_gpu_ms: u64),
    with_ceiling_ms(ceiling_ms: u64),
    with_early_stop_disabled(early_stop_disabled: Option<String>),
});

/// A job of a trial ended.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrialEnded {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The trial.
    pub trial_id: String,
    /// Which attempt of this role.
    pub attempt: u32,
    /// The job.
    pub job_id: String,
    /// What it did.
    pub role: TrialRole,
    /// How it ended.
    pub outcome: TrialOutcome,
    /// GPU time it used.
    pub gpu_ms: u64,
    /// Running time.
    pub wall_ms: u64,
    /// Why it was stopped early.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopDecision>,
    /// For an eval job, the scorecard it recorded, or the one that was there
    /// already (D13).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorecard_id: Option<String>,
    /// What went wrong or is worth knowing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<Finding>,
    /// What it used and how fast it went.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
}

impl TrialEnded {
    /// The job `started` recorded ended as `outcome`.
    pub fn new(started: &TrialStarted, at_unix: i64, outcome: TrialOutcome) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: started.tenant.clone(),
            experiment: started.experiment.clone(),
            at_unix,
            trial_id: started.trial_id.clone(),
            attempt: started.attempt,
            job_id: started.job_id.clone(),
            role: started.role,
            outcome,
            gpu_ms: 0,
            wall_ms: 0,
            stop: None,
            scorecard_id: None,
            findings: Vec::new(),
            measured: None,
        }
    }
}

builders!(TrialEnded {
    with_gpu_ms(gpu_ms: u64),
    with_wall_ms(wall_ms: u64),
    with_stop(stop: Option<StopDecision>),
    with_scorecard_id(scorecard_id: Option<String>),
    with_findings(findings: Vec<Finding>),
    with_measured(measured: Option<Measured>),
});

/// A trial was not started.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrialRefused {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The trial.
    pub trial_id: String,
    /// Why.
    pub reason: TrialRefusal,
}

impl TrialRefused {
    /// `trial_id` was refused for `reason`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        trial_id: impl Into<String>,
        reason: TrialRefusal,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            trial_id: trial_id.into(),
            reason,
        }
    }
}

/// A checkpoint was measured.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScorecardRecorded {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The scorecard's id.
    pub scorecard_id: String,
    /// The scorecard.
    pub scorecard: Scorecard,
}

impl ScorecardRecorded {
    /// `scorecard`, whose id is `scorecard_id`.
    pub fn new(at_unix: i64, scorecard_id: impl Into<String>, scorecard: Scorecard) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: scorecard.tenant.clone(),
            experiment: scorecard.experiment.clone(),
            at_unix,
            scorecard_id: scorecard_id.into(),
            scorecard,
        }
    }
}

/// A verdict was reached.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VerdictRecorded {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The verdict's id.
    pub verdict_id: String,
    /// The verdict.
    pub verdict: ExpVerdict,
    /// What the promotion policy does with it.
    pub action: VerdictAction,
    /// Who or what computed it.
    pub by: String,
}

impl VerdictRecorded {
    /// `verdict`, whose id is `verdict_id`, with what follows from it.
    pub fn new(
        at_unix: i64,
        verdict_id: impl Into<String>,
        verdict: ExpVerdict,
        action: VerdictAction,
        by: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: verdict.tenant.clone(),
            experiment: verdict.experiment.clone(),
            at_unix,
            verdict_id: verdict_id.into(),
            verdict,
            action,
            by: by.into(),
        }
    }
}

/// `@champion` moved: the projection of one row of the model registry, which
/// is the record of truth (D2).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChampionChanged {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The model name.
    pub model: String,
    /// The alias that moved.
    pub alias: String,
    /// How it changed.
    pub cause: ChangeCause,
    /// The previous champion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<ChampionRef>,
    /// The champion now.
    pub to: ChampionRef,
    /// What it was scored with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pins: Option<ChampionPins>,
    /// The verdict behind it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_id: Option<String>,
    /// The experiment's promotion policy.
    #[serde(default)]
    pub policy: PromotionPolicy,
    /// Who or what decided. `None` for a move made outside `blut exp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decider: Option<Decider>,
    /// The registry row it projects.
    pub registry_seq: i64,
}

impl ChampionChanged {
    /// `model@champion` is `to` since registry row `registry_seq`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        model: impl Into<String>,
        cause: ChangeCause,
        to: ChampionRef,
        registry_seq: i64,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            model: model.into(),
            alias: super::CHAMPION_ALIAS.to_string(),
            cause,
            from: None,
            to,
            pins: None,
            verdict_id: None,
            policy: PromotionPolicy::default(),
            decider: None,
            registry_seq,
        }
    }
}

builders!(ChampionChanged {
    with_alias(alias: String),
    with_from(from: Option<ChampionRef>),
    with_pins(pins: Option<ChampionPins>),
    with_verdict_id(verdict_id: Option<String>),
    with_policy(policy: PromotionPolicy),
    with_decider(decider: Option<Decider>),
});

/// What a person did with an experiment or one of its arms.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StateChange {
    /// No new trial starts.
    Paused,
    /// Trials start again.
    Resumed,
    /// Its queued and running trials were cancelled.
    Cancelled,
}

/// An experiment, or one arm, was paused, resumed or cancelled.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExperimentState {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// What was done.
    pub state: StateChange,
    /// The arm. `None` is the whole experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// Who.
    pub by: String,
}

impl ExperimentState {
    /// `by` made the whole `experiment` `state`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        state: StateChange,
        by: impl Into<String>,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            state,
            arm: None,
            by: by.into(),
        }
    }
}

builders!(ExperimentState {
    with_arm(arm: Option<String>),
});

/// A run has a mirror in a tracker.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackerLinked {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment, for a run that belongs to one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<String>,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// The run.
    pub run_uid: String,
    /// Its first attempt: the job id, which a `plan resume` keeps (D12).
    pub root_run_uid: String,
    /// The configured sink.
    pub sink: String,
    /// What kind of tracker it is.
    pub sink_kind: String,
    /// The run's id there.
    pub external_id: String,
    /// Its page there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

impl TrackerLinked {
    /// `run_uid` is `external_id` in `sink`. Its own root, until
    /// [`with_root_run_uid`](Self::with_root_run_uid).
    pub fn new(
        tenant: impl Into<String>,
        at_unix: i64,
        run_uid: impl Into<String>,
        sink: impl Into<String>,
        sink_kind: impl Into<String>,
        external_id: impl Into<String>,
    ) -> Self {
        let run_uid = run_uid.into();
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: None,
            at_unix,
            root_run_uid: run_uid.clone(),
            run_uid,
            sink: sink.into(),
            sink_kind: sink_kind.into(),
            external_id: external_id.into(),
            url: None,
        }
    }
}

builders!(TrackerLinked {
    with_experiment(experiment: Option<String>),
    with_root_run_uid(root_run_uid: String),
    with_url(url: Option<String>),
});

/// An arm was checked before its first trial. It holds no score.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PreflightRecorded {
    /// Always [`EXP_LEDGER_SCHEMA`].
    pub schema: String,
    /// The owning tenant.
    pub tenant: String,
    /// The experiment.
    pub experiment: String,
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// Who asked for it.
    pub by: String,
    /// What was checked and found. Its fields are the line's own.
    #[serde(flatten)]
    pub record: PreflightRecord,
}

impl PreflightRecorded {
    /// `by` had an arm of `experiment` checked, with the result `record`.
    pub fn new(
        tenant: impl Into<String>,
        experiment: impl Into<String>,
        at_unix: i64,
        by: impl Into<String>,
        record: PreflightRecord,
    ) -> Self {
        Self {
            schema: EXP_LEDGER_SCHEMA.to_string(),
            tenant: tenant.into(),
            experiment: experiment.into(),
            at_unix,
            by: by.into(),
            record,
        }
    }
}

/// `experiment()` of a payload: most have one, a tracker link may.
trait ExperimentName {
    fn name(&self) -> Option<&str>;
}

impl ExperimentName for String {
    fn name(&self) -> Option<&str> {
        Some(self)
    }
}

impl ExperimentName for Option<String> {
    fn name(&self) -> Option<&str> {
        self.as_deref()
    }
}

/// Defines [`ExpRecord`] with one variant per payload, so a kind cannot be
/// added to one accessor and forgotten in another.
macro_rules! records {
    ($($(#[$doc:meta])* $variant:ident = $kind:literal),* $(,)?) => {
        /// One line of `exp-ledger.jsonl`, tagged by `kind`.
        #[non_exhaustive]
        #[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
        #[serde(tag = "kind")]
        // A record is read once and folded; boxing the large payloads would
        // put a pointer into every pattern of every reader.
        #[allow(clippy::large_enum_variant)]
        pub enum ExpRecord {
            $($(#[$doc])* #[serde(rename = $kind)] $variant($variant),)*
        }

        impl ExpRecord {
            /// The `kind` of every record this version can write. A line of
            /// another kind is from a later version.
            pub const KNOWN_KINDS: &'static [&'static str] = &[$($kind),*];

            /// The record's `kind`.
            pub fn kind_name(&self) -> &'static str {
                match self {
                    $(ExpRecord::$variant(_) => $kind,)*
                }
            }

            /// The experiment it belongs to. `None` for a tracker link of a
            /// run outside any experiment.
            pub fn experiment(&self) -> Option<&str> {
                match self {
                    $(ExpRecord::$variant(payload) => payload.experiment.name(),)*
                }
            }

            /// The owning tenant.
            pub fn tenant(&self) -> &str {
                match self {
                    $(ExpRecord::$variant(payload) => &payload.tenant,)*
                }
            }

            /// When it was written, in Unix seconds.
            pub fn at_unix(&self) -> i64 {
                match self {
                    $(ExpRecord::$variant(payload) => payload.at_unix,)*
                }
            }
        }

        $(
            impl From<$variant> for ExpRecord {
                fn from(payload: $variant) -> Self {
                    ExpRecord::$variant(payload)
                }
            }
        )*
    };
}

records! {
    /// An experiment was declared, or declared again.
    ExperimentDeclared = "experiment_declared",
    /// An experiment took a model name.
    ModelClaimed = "model_claimed",
    /// An arm was registered.
    ArmCreated = "arm_created",
    /// An arm was closed or opened again.
    ArmDisposition = "arm_disposition",
    /// A trial was queued.
    TrialQueued = "trial_queued",
    /// A trial was approved.
    TrialApproved = "trial_approved",
    /// A job of a trial started.
    TrialStarted = "trial_started",
    /// A job of a trial ended.
    TrialEnded = "trial_ended",
    /// A trial was not started.
    TrialRefused = "trial_refused",
    /// A checkpoint was measured.
    ScorecardRecorded = "scorecard_recorded",
    /// A verdict was reached.
    VerdictRecorded = "verdict_recorded",
    /// The champion changed.
    ChampionChanged = "champion_changed",
    /// An experiment was paused, resumed or cancelled.
    ExperimentState = "experiment_state",
    /// A run has a mirror in a tracker.
    TrackerLinked = "tracker_linked",
    /// An arm was checked before its first trial.
    PreflightRecorded = "preflight_recorded",
}
