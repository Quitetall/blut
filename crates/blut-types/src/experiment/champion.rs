// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The champion: which model it is, the evidence that made it champion and
//! how it changed.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::score::Decision;

/// What the champion was scored with when it became champion. A challenger is
/// compared with it only on the same suite.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChampionPins {
    /// The suite.
    pub suite_hash: String,
    /// The metric policy then. Recorded; a changed policy does not make two
    /// scorecards incomparable.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub policy_hash: String,
    /// Its scorecards, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scorecard_ids: Vec<String>,
    /// Its config fingerprint. Empty for a champion set by bare hash, whose
    /// config nobody knows.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub config_fingerprint: String,
    /// The arm it came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// The seed it was trained with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// The comparability map of its scorecards.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub comparability: BTreeMap<String, String>,
}

impl ChampionPins {
    /// Scored on `suite_hash`, with the config `config_fingerprint`.
    pub fn new(suite_hash: impl Into<String>, config_fingerprint: impl Into<String>) -> Self {
        Self {
            suite_hash: suite_hash.into(),
            policy_hash: String::new(),
            scorecard_ids: Vec::new(),
            config_fingerprint: config_fingerprint.into(),
            arm: None,
            seed: None,
            comparability: BTreeMap::new(),
        }
    }
}

builders!(ChampionPins {
    with_policy_hash(policy_hash: String),
    with_scorecard_ids(scorecard_ids: Vec<String>),
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_comparability(comparability: BTreeMap<String, String>),
});

/// One champion, named.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChampionRef {
    /// The lineage id of the checkpoint.
    pub model_id: String,
    /// The arm it came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// The seed it was trained with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

impl ChampionRef {
    /// The checkpoint `model_id`.
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            model_id: model_id.into(),
            arm: None,
            seed: None,
        }
    }
}

builders!(ChampionRef {
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
});

/// How the champion changed.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ChangeCause {
    /// The first champion.
    Set,
    /// A promote verdict.
    Promote,
    /// The previous one came back.
    Rollback,
    /// The same model, scored on a new suite.
    Repin,
    /// A person promoted an arm without a promote verdict.
    Override,
    /// The alias was moved outside `blut exp`: by an older binary or a direct
    /// promote. It has no evidence (D2).
    External,
}

/// Who or what decided a champion change. An actor is a recorded name, not an
/// authenticated one (D9).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Decider {
    /// The experiment's own policy.
    Auto {
        /// The metric policy that was in force.
        policy_hash: String,
    },
    /// A person, after a promote verdict.
    Approved {
        /// Who.
        actor: String,
        /// Why.
        reason: String,
    },
    /// A person, against or without a promote verdict.
    Override {
        /// Who.
        actor: String,
        /// Why.
        reason: String,
    },
    /// A person, setting the first champion.
    Bootstrap {
        /// Who.
        actor: String,
        /// Why.
        reason: String,
    },
    /// A person, scoring the champion on a new suite.
    Repin {
        /// Who.
        actor: String,
        /// Why.
        reason: String,
    },
    /// A person, going back.
    Rollback {
        /// Who.
        actor: String,
        /// Why.
        reason: String,
    },
}

/// One verdict on a model card.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CardVerdict {
    /// The verdict.
    pub verdict_id: String,
    /// Its conclusion.
    pub decision: Decision,
    /// The champion it was against.
    pub champion_hash: String,
}

impl CardVerdict {
    /// Verdict `verdict_id`: `decision` against `champion_hash`.
    pub fn new(
        verdict_id: impl Into<String>,
        decision: Decision,
        champion_hash: impl Into<String>,
    ) -> Self {
        Self {
            verdict_id: verdict_id.into(),
            decision,
            champion_hash: champion_hash.into(),
        }
    }
}

/// What a model card says about the experiment the model came from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CardExperiment {
    /// The experiment.
    pub experiment: String,
    /// The arm.
    pub arm: String,
    /// The seed.
    pub seed: u64,
    /// The model's scorecard.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub scorecard_id: String,
    /// The suite it was scored on.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub suite_hash: String,
    /// The verdicts on its arm.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verdicts: Vec<CardVerdict>,
}

impl CardExperiment {
    /// Seed `seed` of `arm` in `experiment`.
    pub fn new(experiment: impl Into<String>, arm: impl Into<String>, seed: u64) -> Self {
        Self {
            experiment: experiment.into(),
            arm: arm.into(),
            seed,
            scorecard_id: String::new(),
            suite_hash: String::new(),
            verdicts: Vec::new(),
        }
    }
}

builders!(CardExperiment {
    with_scorecard_id(scorecard_id: String),
    with_suite_hash(suite_hash: String),
    with_verdicts(verdicts: Vec<CardVerdict>),
});
