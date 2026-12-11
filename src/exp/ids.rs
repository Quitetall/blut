// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Content ids of experiment values: 64 lower-case hex digits,
//! `sha256(tag || 0x00 || canonical JSON)`.
//!
//! The tag keeps an id of one kind from ever equalling one of another, and
//! holds the version: what an id covers never changes under the same tag.
//! The canonical JSON is the one the cache keys use.

use std::collections::BTreeMap;

use blut_types::experiment::{ChampionPins, ExpVerdict, MetricSet, Scorecard, TrialOutcome};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::framework::cache::CacheHandle;

const SCORECARD_TAG: &str = "blut.exp.scorecard.v2";
const VERDICT_TAG: &str = "blut.exp.verdict.v1";
const EVIDENCE_TAG: &str = "blut.exp.evidence.v1";
const SUITE_TAG: &str = "blut.exp.suite.v1";
const POLICY_TAG: &str = "blut.exp.policy.v1";
const PINS_TAG: &str = "blut.exp.pins.v1";
const COMPARABILITY_TAG: &str = "blut.exp.comparability.v1";

/// `sha256(part || 0x00 || part || …)`, as hex.
pub(super) fn digest(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            hasher.update([0u8]);
        }
        hasher.update(part);
    }
    faster_hex::hex_string(&hasher.finalize())
}

fn content_id(tag: &str, value: &Value) -> String {
    digest(&[tag.as_bytes(), &CacheHandle::canonical_json_bytes(value)])
}

fn to_value(value: &impl Serialize) -> Value {
    serde_json::to_value(value).expect("experiment types have string keys and serialize")
}

/// The id of a measurement (D13): the experiment, the tenant, the checkpoint,
/// the suite, the comparability map and the metrics with their item files.
///
/// The provenance and the rest of the subject are left out, so the same
/// measurement from another eval job, or of the same checkpoint as another
/// trial's, has the same id.
pub fn scorecard_id(card: &Scorecard) -> String {
    content_id(
        SCORECARD_TAG,
        &json!({
            "experiment": card.experiment,
            "tenant": card.tenant,
            "model_id": card.subject.model_id(),
            "suite_hash": card.suite_hash,
            "comparability": card.comparability,
            "metrics": card.metrics,
        }),
    )
}

/// What a scorecard is a measurement of. The first one recorded for a key
/// counts; a different one is never stored, so a noisy judge cannot be asked
/// again until it gives a better score.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScorecardKey {
    /// The experiment.
    pub experiment: String,
    /// Its tenant.
    pub tenant: String,
    /// The suite.
    pub suite_hash: String,
    /// The checkpoint.
    pub model_id: String,
    /// [`comparability_digest`] of the scorecard's map.
    pub comparability_digest: String,
}

impl ScorecardKey {
    /// The measurement of `model_id` on `suite_hash` under
    /// `comparability_digest`.
    pub fn new(
        experiment: impl Into<String>,
        tenant: impl Into<String>,
        suite_hash: impl Into<String>,
        model_id: impl Into<String>,
        comparability_digest: impl Into<String>,
    ) -> Self {
        Self {
            experiment: experiment.into(),
            tenant: tenant.into(),
            suite_hash: suite_hash.into(),
            model_id: model_id.into(),
            comparability_digest: comparability_digest.into(),
        }
    }
}

/// The [`ScorecardKey`] of `card`.
pub fn scorecard_key(card: &Scorecard) -> ScorecardKey {
    ScorecardKey::new(
        &card.experiment,
        &card.tenant,
        &card.suite_hash,
        card.subject.model_id(),
        comparability_digest(&card.comparability),
    )
}

/// The id of a verdict, over all of it.
pub fn verdict_id(verdict: &ExpVerdict) -> String {
    content_id(VERDICT_TAG, &to_value(verdict))
}

/// The digest of what a verdict is computed from: the scorecards of both sides
/// and how each declared seed ended. The order of each list does not matter.
pub fn evidence_digest(
    champion_ids: &[String],
    challenger_ids: &[String],
    seed_outcomes: &[(u64, TrialOutcome)],
) -> String {
    let sorted = |ids: &[String]| {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids
    };
    let outcome_name = |outcome: &TrialOutcome| match to_value(outcome) {
        Value::String(name) => name,
        other => other.to_string(),
    };
    let mut seeds: Vec<(u64, String)> = seed_outcomes
        .iter()
        .map(|(seed, outcome)| (*seed, outcome_name(outcome)))
        .collect();
    seeds.sort_unstable();
    content_id(
        EVIDENCE_TAG,
        &json!({
            "champion": sorted(champion_ids),
            "challenger": sorted(challenger_ids),
            "seeds": seeds,
        }),
    )
}

/// The hash of a suite in its canonical form: dataset handles replaced by
/// digests, or the pins of a scoring function.
pub fn suite_hash(canonical: &Value) -> String {
    content_id(SUITE_TAG, canonical)
}

/// The hash of a metric policy. The version of the statistics is recorded
/// beside it, so a new version does not change the policy.
pub fn policy_hash(metrics: &MetricSet) -> String {
    content_id(POLICY_TAG, &to_value(metrics))
}

/// The digest of a champion's pins.
pub fn pins_digest(pins: &ChampionPins) -> String {
    content_id(PINS_TAG, &to_value(pins))
}

/// The digest of a comparability map.
pub fn comparability_digest(comparability: &BTreeMap<String, String>) -> String {
    content_id(COMPARABILITY_TAG, &json!(comparability))
}
