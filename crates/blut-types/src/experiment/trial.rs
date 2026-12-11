// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A trial: one arm trained with one seed, then scored. Each step is a job.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::champion::ChampionRef;
use super::score::ScoredSubject;
use super::spec::{EarlyStopSpec, SuitePins, SuiteSpec, TrackHints, TrialKeys};
use super::{TRIAL_MARKER_SCHEMA, trial_id};
use crate::admission::{QueueClass, ResourceNeeds};
use crate::builder::is_default;

/// What a job of a trial does.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrialRole {
    /// Trains the arm.
    Train,
    /// Scores one of the arm's checkpoints.
    Eval,
    /// Scores the champion.
    ChampionEval,
}

/// What a trial is for.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrialPurpose {
    /// An arm against the champion.
    Challenger,
    /// A control arm, or another seed of the champion's config.
    Control,
    /// The first champion.
    ChampionBootstrap,
    /// The champion on a new suite.
    ChampionRescore,
    /// A checkpoint that exists already, measured again under the
    /// comparability map of the current verdict: a champion-config seed or an
    /// earlier challenger seed.
    ConfigRescore,
}

/// `<job>/trial.json`: which trial a job belongs to.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrialMarker {
    /// Always [`TRIAL_MARKER_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub exp: String,
    /// Its tenant.
    pub tenant: String,
    /// The arm.
    pub arm: String,
    /// The seed.
    pub seed: u64,
    /// That seed's place in the arm's list.
    pub seed_index: u32,
    /// The trial ([`trial_id`]).
    pub trial_id: String,
    /// Which attempt of this role, from 1. Each is a new job. It is never the
    /// attempt number of a `plan resume` (D12).
    pub trial_attempt: u32,
    /// What the job does.
    pub role: TrialRole,
    /// What the trial is for.
    pub purpose: TrialPurpose,
    /// The checkpoint an eval job scores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<ScoredSubject>,
    /// The champion when the trial was queued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<ChampionRef>,
    /// The arm's config fingerprint.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub config_fingerprint: String,
    /// The plan node whose output is the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_node: Option<u32>,
}

impl TrialMarker {
    /// The first attempt of `role` for seed `seed` (number `seed_index`) of
    /// `arm`.
    pub fn new(
        exp: impl Into<String>,
        tenant: impl Into<String>,
        arm: impl Into<String>,
        seed: u64,
        seed_index: u32,
        role: TrialRole,
        purpose: TrialPurpose,
    ) -> Self {
        let (exp, arm) = (exp.into(), arm.into());
        Self {
            schema: TRIAL_MARKER_SCHEMA.to_string(),
            trial_id: trial_id(&exp, &arm, seed),
            exp,
            tenant: tenant.into(),
            arm,
            seed,
            seed_index,
            trial_attempt: 1,
            role,
            purpose,
            subject: None,
            champion: None,
            config_fingerprint: String::new(),
            model_node: None,
        }
    }
}

builders!(TrialMarker {
    with_trial_attempt(trial_attempt: u32),
    with_subject(subject: Option<ScoredSubject>),
    with_champion(champion: Option<ChampionRef>),
    with_config_fingerprint(config_fingerprint: String),
    with_model_node(model_node: Option<u32>),
});

/// A checkpoint to score.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EvalSubject {
    /// What to call it, such as `conv.s0` or `champion`.
    pub label: String,
    /// Its lineage id.
    pub model_id: String,
    /// Where it is.
    pub location: String,
    /// On which host. `None` is this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
}

impl EvalSubject {
    /// The checkpoint `model_id` at `location`.
    pub fn new(
        label: impl Into<String>,
        model_id: impl Into<String>,
        location: impl Into<String>,
    ) -> Self {
        Self {
            label: label.into(),
            model_id: model_id.into(),
            location: location.into(),
            host: None,
        }
    }
}

builders!(EvalSubject {
    with_host(host: Option<String>),
});

/// Everything a trial's plans are built from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrialSpec {
    /// The experiment.
    pub exp: String,
    /// Its tenant.
    pub tenant: String,
    /// The arm.
    pub arm: String,
    /// The seed.
    pub seed: u64,
    /// That seed's place in the arm's list.
    pub seed_index: u32,
    /// The trial ([`trial_id`]).
    pub trial_id: String,
    /// What it is for.
    pub purpose: TrialPurpose,
    /// The recipe that trains.
    pub recipe: String,
    /// Its arguments, without the trial keys.
    pub args: Value,
    /// How the seed and run name reach it.
    pub trial_keys: TrialKeys,
    /// The arm's config fingerprint.
    pub config_fingerprint: String,
    /// The suite.
    pub suite: SuiteSpec,
    /// The suite as it was frozen, for a `score` suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite_pins: Option<SuitePins>,
    /// The stage or node whose output is the model.
    pub model_stage: String,
    /// Host needs of the training node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
    /// The longest training may take, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    /// The queue class. `None` is batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<QueueClass>,
    /// The fair-share key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Queue priority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i8>,
    /// Early stopping.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early_stop: Option<EarlyStopSpec>,
    /// Where a tracker mirror files the run.
    #[serde(default, skip_serializing_if = "is_default")]
    pub track: TrackHints,
}

impl TrialSpec {
    /// The trial `marker` names, which trains `model_stage` of `recipe` with
    /// `args` and is scored on `suite`.
    pub fn new(
        marker: &TrialMarker,
        recipe: impl Into<String>,
        args: Value,
        trial_keys: TrialKeys,
        model_stage: impl Into<String>,
        suite: SuiteSpec,
    ) -> Self {
        Self {
            exp: marker.exp.clone(),
            tenant: marker.tenant.clone(),
            arm: marker.arm.clone(),
            seed: marker.seed,
            seed_index: marker.seed_index,
            trial_id: marker.trial_id.clone(),
            purpose: marker.purpose,
            recipe: recipe.into(),
            args,
            trial_keys,
            config_fingerprint: marker.config_fingerprint.clone(),
            suite,
            suite_pins: None,
            model_stage: model_stage.into(),
            needs: None,
            timeout_secs: None,
            class: None,
            project: None,
            priority: None,
            early_stop: None,
            track: TrackHints::default(),
        }
    }
}

builders!(TrialSpec {
    with_suite_pins(suite_pins: Option<SuitePins>),
    with_needs(needs: Option<ResourceNeeds>),
    with_timeout_secs(timeout_secs: Option<u64>),
    with_class(class: Option<QueueClass>),
    with_project(project: Option<String>),
    with_priority(priority: Option<i8>),
    with_early_stop(early_stop: Option<EarlyStopSpec>),
    with_track(track: TrackHints),
});

/// How one job of a trial ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrialOutcome {
    /// It finished.
    Completed,
    /// It was behind the champion's curve.
    EarlyStopped,
    /// Its loss stopped being a number.
    Diverged,
    /// It passed its own memory limit.
    Oom,
    /// The host ran out of memory and it was killed.
    Preempted,
    /// It failed.
    Failed,
    /// A person cancelled it.
    Cancelled,
    /// Whatever ran it went away.
    Lost,
    /// It used up what the budget left for it.
    BudgetExhausted,
    /// It ran past its time limit.
    TimedOut,
    /// The host had no room in time. It never started, so it is not an
    /// attempt.
    NotAdmitted,
    /// It was refused.
    Refused,
}

/// Why a trial was not started.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrialRefusal {
    /// The budget has too little left.
    Budget {
        /// What it was expected to need.
        projected_gpu_ms: u64,
        /// What is left.
        remaining_gpu_ms: u64,
    },
    /// The experiment's time is over.
    Deadline,
    /// Nobody approved it yet.
    ApprovalPending,
    /// Every attempt failed.
    AttemptsExhausted,
    /// The champion was scored on another suite.
    NotComparable,
    /// There is no champion.
    ChampionMissing,
    /// The champion was moved outside `blut exp`.
    ChampionExternal,
    /// The arm was killed, parked, rejected or withdrawn.
    ArmClosed,
    /// The host's scheduler configuration refuses it. Not an attempt.
    HostConfig {
        /// Why.
        reason: String,
    },
    /// The arm's preflight failed.
    Preflight {
        /// The codes of its error findings.
        codes: Vec<String>,
    },
}

/// Why a trial was stopped early.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StopDecision {
    /// The training metric.
    pub metric: String,
    /// The budget at which it was judged.
    pub step: i64,
    /// Its value there.
    pub score: f64,
    /// The champion's value there.
    pub reference: f64,
    /// The rule that stopped it.
    pub rule: String,
}

impl StopDecision {
    /// `metric` was `score` at `step`, against the champion's `reference`.
    pub fn new(
        metric: impl Into<String>,
        step: i64,
        score: f64,
        reference: f64,
        rule: impl Into<String>,
    ) -> Self {
        Self {
            metric: metric.into(),
            step,
            score,
            reference,
            rule: rule.into(),
        }
    }
}

/// Whether a queued trial may start.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalState {
    /// It waits for `blut exp approve`.
    Pending,
    /// It may.
    Granted,
}

/// What `blut exp submit` did, by trial id.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SubmitReport {
    /// Queued now.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued: Vec<String>,
    /// Refused, and why.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub refused: Vec<(String, TrialRefusal)>,
    /// Queued and waiting for an approval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub awaiting_approval: Vec<String>,
    /// Left alone: done already.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_done: Vec<String>,
    /// Left alone: queued or running already.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_live: Vec<String>,
}

impl SubmitReport {
    /// Nothing done.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(SubmitReport {
    with_queued(queued: Vec<String>),
    with_refused(refused: Vec<(String, TrialRefusal)>),
    with_awaiting_approval(awaiting_approval: Vec<String>),
    with_skipped_done(skipped_done: Vec<String>),
    with_skipped_live(skipped_live: Vec<String>),
});
