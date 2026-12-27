// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Scorecards and verdicts.
//!
//! - an eval stage writes a [`ScorecardBlock`] into its report, and beside it
//!   an items file of [`ItemLine`]s (docs/SCORECARD.md);
//! - the engine turns that into a [`Scorecard`]: a measurement of one
//!   checkpoint on one suite (D13);
//! - a comparison of scorecards gives an [`ExpVerdict`].
//!
//! Nothing here knows an evaluator: which metrics exist and what their items
//! are belongs to the cookbook that scores.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::spec::{Direction, MetricRole, StatsLevel};
use super::trial::TrialOutcome;
use super::{ITEMS_FORMAT, SCORECARD_BLOCK_SCHEMA, SCORECARD_SCHEMA, VERDICT_SCHEMA};
use crate::builder::is_default;

/// How a metric's value follows from its per-item scores.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Aggregate {
    /// Their mean.
    Mean,
    /// Their mean, weighted by [`ItemLine::weight`].
    WeightedMean,
    /// Not a mean of item scores, such as `exp(mean NLL)` or a ratio of sums.
    /// The metric has no item scores.
    Opaque,
}

/// Whether a metric has a value.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScoreStatus {
    /// It has.
    Measured,
    /// The evaluator did not report it.
    Missing,
    /// It is not a finite number.
    NonFinite {
        /// What it was: `nan`, `inf` or `-inf`.
        token: String,
    },
    /// The evaluator chose not to compute it.
    Skipped {
        /// Why.
        reason: String,
    },
}

// ── the report block ────────────────────────────────────────────────

/// One metric in a [`ScorecardBlock`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlockMetric {
    /// The value, when `status` is measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Whether it has one.
    pub status: ScoreStatus,
    /// How many items it is over.
    pub n: u64,
    /// The evaluator's own standard error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr: Option<f64>,
    /// Which way the evaluator says is better. The experiment's metric policy
    /// decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub higher_is_better: Option<bool>,
    /// The unit, for people.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// How the value follows from the item scores.
    pub aggregate: Aggregate,
}

impl BlockMetric {
    /// The measured value `value` over `n` items.
    pub fn measured(value: f64, n: u64, aggregate: Aggregate) -> Self {
        Self {
            value: Some(value),
            ..Self::without_value(ScoreStatus::Measured, n, aggregate)
        }
    }

    /// A metric with no value, for the reason in `status`.
    pub fn without_value(status: ScoreStatus, n: u64, aggregate: Aggregate) -> Self {
        Self {
            value: None,
            status,
            n,
            stderr: None,
            higher_is_better: None,
            unit: None,
            aggregate,
        }
    }
}

builders!(BlockMetric {
    with_stderr(stderr: Option<f64>),
    with_higher_is_better(higher_is_better: Option<bool>),
    with_unit(unit: Option<String>),
});

/// The items file of a report.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BlockItems {
    /// Its path, relative to the report's directory.
    pub path: String,
    /// SHA-256 of its bytes.
    pub sha256: String,
    /// Always [`ITEMS_FORMAT`].
    pub format: String,
    /// How many lines it has.
    pub n_items: u64,
    /// SHA-256 of the item ids, each followed by a newline, in file order.
    pub ids_sha256: String,
    /// What the items' clusters are, such as `document`. `None` without
    /// clusters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_field: Option<String>,
}

impl BlockItems {
    /// The file at `path` with `n_items` lines.
    pub fn new(
        path: impl Into<String>,
        sha256: impl Into<String>,
        n_items: u64,
        ids_sha256: impl Into<String>,
    ) -> Self {
        Self {
            path: path.into(),
            sha256: sha256.into(),
            format: ITEMS_FORMAT.to_string(),
            n_items,
            ids_sha256: ids_sha256.into(),
            cluster_field: None,
        }
    }
}

builders!(BlockItems {
    with_cluster_field(cluster_field: Option<String>),
});

/// What an eval stage puts under
/// [`SCORECARD_BLOCK_KEY`](super::SCORECARD_BLOCK_KEY) in its report
/// (docs/SCORECARD.md).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScorecardBlock {
    /// Always [`SCORECARD_BLOCK_SCHEMA`].
    pub schema: String,
    /// The metrics, by name.
    pub metrics: BTreeMap<String, BlockMetric>,
    /// The per-item scores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<BlockItems>,
    /// What must be equal for two reports to be comparable, such as a task
    /// version.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub comparability: BTreeMap<String, String>,
}

impl ScorecardBlock {
    /// A block with `metrics`.
    pub fn new(metrics: BTreeMap<String, BlockMetric>) -> Self {
        Self {
            schema: SCORECARD_BLOCK_SCHEMA.to_string(),
            metrics,
            items: None,
            comparability: BTreeMap::new(),
        }
    }
}

builders!(ScorecardBlock {
    with_items(items: Option<BlockItems>),
    with_comparability(comparability: BTreeMap<String, String>),
});

/// One line of an items file: the scores of one test item.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ItemLine {
    /// The item, the same for every model.
    pub id: String,
    /// The cluster it belongs to, when items are not independent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster: Option<String>,
    /// Its weight in a [`Aggregate::WeightedMean`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// Its score per metric. `None` is an item that was attempted and cannot
    /// be scored.
    pub scores: BTreeMap<String, Option<f64>>,
}

impl ItemLine {
    /// Item `id` with `scores`.
    pub fn new(id: impl Into<String>, scores: BTreeMap<String, Option<f64>>) -> Self {
        Self {
            id: id.into(),
            cluster: None,
            weight: None,
            scores,
        }
    }
}

builders!(ItemLine {
    with_cluster(cluster: Option<String>),
    with_weight(weight: Option<f64>),
});

// ── the scorecard ───────────────────────────────────────────────────

/// The stored per-item scores of one metric.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ItemScoresRef {
    /// SHA-256 of the items file, its name in the store.
    pub sha256: String,
    /// Its format, [`ITEMS_FORMAT`].
    pub format: String,
    /// How many items it has.
    pub n_items: u64,
    /// SHA-256 of the item ids. Two sides are paired only when it is equal.
    pub ids_sha256: String,
    /// What the items' clusters are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_field: Option<String>,
}

impl ItemScoresRef {
    /// The items file `sha256` with `n_items` lines.
    pub fn new(sha256: impl Into<String>, n_items: u64, ids_sha256: impl Into<String>) -> Self {
        Self {
            sha256: sha256.into(),
            format: ITEMS_FORMAT.to_string(),
            n_items,
            ids_sha256: ids_sha256.into(),
            cluster_field: None,
        }
    }
}

builders!(ItemScoresRef {
    with_cluster_field(cluster_field: Option<String>),
});

/// One metric of a [`Scorecard`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricScore {
    /// The value, when `status` is measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Whether it has one.
    pub status: ScoreStatus,
    /// How many items it is over.
    pub n: u64,
    /// The evaluator's own standard error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stderr: Option<f64>,
    /// How the value follows from the item scores.
    pub aggregate: Aggregate,
    /// The per-item scores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<ItemScoresRef>,
}

impl MetricScore {
    /// The measured value `value` over `n` items.
    pub fn measured(value: f64, n: u64, aggregate: Aggregate) -> Self {
        Self {
            value: Some(value),
            ..Self::without_value(ScoreStatus::Measured, n, aggregate)
        }
    }

    /// A metric with no value, for the reason in `status`.
    pub fn without_value(status: ScoreStatus, n: u64, aggregate: Aggregate) -> Self {
        Self {
            value: None,
            status,
            n,
            stderr: None,
            aggregate,
            items: None,
        }
    }
}

builders!(MetricScore {
    with_stderr(stderr: Option<f64>),
    with_items(items: Option<ItemScoresRef>),
});

/// The checkpoint a scorecard measures, and who asked.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScoredSubject {
    /// The champion.
    Champion {
        /// The lineage id of the checkpoint.
        model_id: String,
        /// Its config fingerprint. Empty for a champion set by bare hash, whose
        /// config nobody knows.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        config_fingerprint: String,
    },
    /// A trial's checkpoint.
    Trial {
        /// The arm.
        arm: String,
        /// The trial.
        trial_id: String,
        /// Its seed.
        seed: u64,
        /// That seed's place in the arm's list.
        seed_index: u32,
        /// The run that trained it.
        run_uid: String,
        /// The lineage id of the checkpoint.
        model_id: String,
        /// The arm's config fingerprint.
        config_fingerprint: String,
    },
}

impl ScoredSubject {
    /// The lineage id of the checkpoint.
    pub fn model_id(&self) -> &str {
        match self {
            ScoredSubject::Champion { model_id, .. } | ScoredSubject::Trial { model_id, .. } => {
                model_id
            }
        }
    }

    /// The fingerprint of the config that trained it, when that is known.
    pub fn config_fingerprint(&self) -> Option<&str> {
        let (ScoredSubject::Champion {
            config_fingerprint, ..
        }
        | ScoredSubject::Trial {
            config_fingerprint, ..
        }) = self;
        Some(config_fingerprint.as_str()).filter(|fp| !fp.is_empty())
    }
}

/// Where a scorecard was read from. It is not part of the scorecard's id.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ScoreProvenance {
    /// The eval job.
    pub eval_job_id: String,
    /// The content hashes of its reports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub eval_report_hashes: Vec<String>,
    /// Whether a value of it was drawn from a status line or track record
    /// marked restricted, or from one whose mark is not known
    /// ([`crate::trust::line_marked_restricted`]; docs/EXPORT_BOUNDARY.md
    /// §9): a scorecard of the eval job's final metric values, for a job
    /// without a scorecard block. Always written. No export shows a
    /// scorecard that is, nor one whose record has no such field, which an
    /// engine wrote before it kept the mark (fail closed); a local view
    /// does.
    #[serde(default = "not_judged")]
    pub restricted: bool,
}

/// What a scorecard record without its mark reads as: restricted.
fn not_judged() -> bool {
    true
}

impl ScoreProvenance {
    /// Read from the reports `eval_report_hashes` of `eval_job_id`. It is
    /// restricted until [`with_restricted`](Self::with_restricted) says
    /// what it was drawn from was not.
    pub fn new(eval_job_id: impl Into<String>, eval_report_hashes: Vec<String>) -> Self {
        Self {
            eval_job_id: eval_job_id.into(),
            eval_report_hashes,
            restricted: true,
        }
    }
}

builders!(ScoreProvenance {
    with_restricted(restricted: bool),
});

/// A measurement of one checkpoint on one suite (D13).
///
/// Its id covers the experiment, the tenant, the checkpoint
/// ([`ScoredSubject::model_id`]), the suite, the comparability map and the
/// metrics. It leaves out the provenance and the rest of the subject, so the
/// same measurement from another job is the same scorecard. There is no policy
/// hash: changing a metric policy never forces a checkpoint to be scored
/// again.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Scorecard {
    /// Always [`SCORECARD_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub experiment: String,
    /// Its tenant.
    pub tenant: String,
    /// What was measured.
    pub subject: ScoredSubject,
    /// The suite.
    pub suite_hash: String,
    /// What must be equal for two scorecards to be comparable.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub comparability: BTreeMap<String, String>,
    /// Every metric of the report, not only those a policy names.
    pub metrics: BTreeMap<String, MetricScore>,
    /// Where it was read from.
    pub provenance: ScoreProvenance,
}

impl Scorecard {
    /// `subject` measured on the suite `suite_hash`.
    pub fn new(
        experiment: impl Into<String>,
        tenant: impl Into<String>,
        subject: ScoredSubject,
        suite_hash: impl Into<String>,
        metrics: BTreeMap<String, MetricScore>,
        provenance: ScoreProvenance,
    ) -> Self {
        Self {
            schema: SCORECARD_SCHEMA.to_string(),
            experiment: experiment.into(),
            tenant: tenant.into(),
            subject,
            suite_hash: suite_hash.into(),
            comparability: BTreeMap::new(),
            metrics,
            provenance,
        }
    }
}

builders!(Scorecard {
    with_comparability(comparability: BTreeMap<String, String>),
});

// ── the verdict ─────────────────────────────────────────────────────

/// How a metric was tested.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// Two checkpoints, paired over the same items.
    PairedSignFlip {
        /// Every sign assignment was counted.
        exact: bool,
        /// Pairs: items, or clusters when `clustered`.
        units: u64,
        /// Items were averaged within their cluster first.
        clustered: bool,
    },
    /// Two configs, over their seeds.
    SeedPermutation {
        /// Every assignment was counted.
        exact: bool,
        /// Champion-config seeds.
        n_champion: u32,
        /// Challenger seeds.
        n_challenger: u32,
    },
    /// It was not.
    NotTested {
        /// Why.
        reason: String,
    },
}

/// Something that had to be equal on both sides and was not.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Mismatch {
    /// What: a comparability key, or a check such as `suite_hash`,
    /// `ids_sha256`, `weights_differ` or `missing:<metric>`.
    pub key: String,
    /// The champion's value. `None` when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<String>,
    /// The challenger's value. `None` when it has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenger: Option<String>,
}

impl Mismatch {
    /// `key` differs.
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            champion: None,
            challenger: None,
        }
    }
}

builders!(Mismatch {
    with_champion(champion: Option<String>),
    with_challenger(challenger: Option<String>),
});

/// What the test of one metric says.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricOutcome {
    /// A target is better, and not shown to be better by too little.
    Win,
    /// A target is worse, and not shown to be worse by too little.
    Loss,
    /// A target differs by less than `min_effect`.
    Trivial,
    /// A target is as good, within `min_effect` either way.
    Tie,
    /// A guardrail held.
    Pass,
    /// A guardrail did not hold.
    Fail,
    /// The data cannot tell.
    Indeterminate,
    /// Not tested: a cost or an information metric.
    Reported,
    /// The two values do not measure the same thing.
    NotComparable {
        /// What differs.
        reason: Mismatch,
    },
}

/// A confidence interval.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Interval {
    /// Lower end.
    pub lo: f64,
    /// Upper end.
    pub hi: f64,
    /// Its level, such as `0.95`.
    pub level: f64,
}

impl Interval {
    /// `lo` to `hi` at `level`.
    pub fn new(lo: f64, hi: f64, level: f64) -> Self {
        Self { lo, hi, level }
    }
}

/// The comparison of one metric. A number nobody computed is `None`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricVerdict {
    /// The metric.
    pub metric: String,
    /// What it is for.
    pub role: MetricRole,
    /// Which way is better.
    pub direction: Direction,
    /// The champion's value. At config level, the mean over its seeds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<f64>,
    /// The challenger's value, likewise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenger: Option<f64>,
    /// `challenger - champion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// `delta`, with the sign that makes better positive.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub improvement: Option<f64>,
    /// The confidence interval of `improvement`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci: Option<Interval>,
    /// p of "not better".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_better_raw: Option<f64>,
    /// The same, adjusted for the number of targets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_better_adj: Option<f64>,
    /// p of "not worse", adjusted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_worse_adj: Option<f64>,
    /// p of "better by `min_effect` or more".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_within_upper: Option<f64>,
    /// p of "worse by `min_effect` or more".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_within_lower: Option<f64>,
    /// p of "worse by the guardrail's margin or more".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_noninferior: Option<f64>,
    /// The smallest p this many units can give.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_achievable_p: Option<f64>,
    /// How it was tested.
    pub method: Method,
    /// How many test items each value is over.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_units: Option<u64>,
    /// What the test says.
    pub outcome: MetricOutcome,
    /// The policy's smallest improvement worth having.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_effect: Option<f64>,
    /// The policy's unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl MetricVerdict {
    /// `outcome` for `metric`, tested with `method`.
    pub fn new(
        metric: impl Into<String>,
        role: MetricRole,
        direction: Direction,
        method: Method,
        outcome: MetricOutcome,
    ) -> Self {
        Self {
            metric: metric.into(),
            role,
            direction,
            champion: None,
            challenger: None,
            delta: None,
            improvement: None,
            ci: None,
            p_better_raw: None,
            p_better_adj: None,
            p_worse_adj: None,
            p_within_upper: None,
            p_within_lower: None,
            p_noninferior: None,
            min_achievable_p: None,
            method,
            n_units: None,
            outcome,
            min_effect: None,
            unit: None,
        }
    }

    /// Set both values, their difference and the improvement.
    pub fn with_values(mut self, champion: f64, challenger: f64) -> Self {
        let delta = challenger - champion;
        self.champion = Some(champion);
        self.challenger = Some(challenger);
        self.delta = Some(delta);
        self.improvement = Some(match self.direction {
            Direction::Minimize => -delta,
            Direction::Maximize => delta,
        });
        self
    }
}

builders!(MetricVerdict {
    with_champion(champion: Option<f64>),
    with_challenger(challenger: Option<f64>),
    with_delta(delta: Option<f64>),
    with_improvement(improvement: Option<f64>),
    with_ci(ci: Option<Interval>),
    with_p_better_raw(p_better_raw: Option<f64>),
    with_p_better_adj(p_better_adj: Option<f64>),
    with_p_worse_adj(p_worse_adj: Option<f64>),
    with_p_within_upper(p_within_upper: Option<f64>),
    with_p_within_lower(p_within_lower: Option<f64>),
    with_p_noninferior(p_noninferior: Option<f64>),
    with_min_achievable_p(min_achievable_p: Option<f64>),
    with_n_units(n_units: Option<u64>),
    with_min_effect(min_effect: Option<f64>),
    with_unit(unit: Option<String>),
});

/// One declared seed of the arm, and how it ended.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SeedRow {
    /// The seed.
    pub seed: u64,
    /// Its place in the arm's list.
    pub seed_index: u32,
    /// How its trial ended.
    pub outcome: TrialOutcome,
    /// Its scorecard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorecard_id: Option<String>,
}

impl SeedRow {
    /// Seed `seed`, number `seed_index`, ended as `outcome`.
    pub fn new(seed: u64, seed_index: u32, outcome: TrialOutcome) -> Self {
        Self {
            seed,
            seed_index,
            outcome,
            scorecard_id: None,
        }
    }
}

builders!(SeedRow {
    with_scorecard_id(scorecard_id: Option<String>),
});

/// What would settle an indeterminate verdict.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Needs {
    /// Seeds of the arm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeds_per_arm: Option<u32>,
    /// Seeds of the champion's config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion_seeds: Option<u32>,
    /// Test items.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub items: Option<u64>,
    /// In words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Needs {
    /// Nothing known.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(Needs {
    with_seeds_per_arm(seeds_per_arm: Option<u32>),
    with_champion_seeds(champion_seeds: Option<u32>),
    with_items(items: Option<u64>),
    with_note(note: Option<String>),
});

/// Why an arm was rejected.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RejectReason {
    /// A target is worse.
    TargetLoss {
        /// Which.
        metric: String,
    },
    /// A guardrail did not hold.
    GuardrailFail {
        /// Which.
        metric: String,
    },
    /// Every target is as good as the champion's, or better by less than
    /// `min_effect`.
    NoMeaningfulImprovement,
    /// It is the same checkpoint, or the same config.
    IdenticalToChampion,
    /// A declared seed was stopped early.
    EarlyStopped {
        /// Which.
        seed: u64,
    },
    /// A declared seed diverged.
    Diverged {
        /// Which.
        seed: u64,
    },
}

/// What an experiment concludes about an arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// It is better.
    Promote,
    /// It is not.
    Reject {
        /// Why.
        reasons: Vec<RejectReason>,
    },
    /// The data cannot tell.
    Indeterminate {
        /// What would settle it.
        needs: Needs,
    },
    /// The two sides were not measured the same way.
    NotComparable {
        /// What differs.
        reasons: Vec<Mismatch>,
    },
    /// A control arm: no conclusion is drawn.
    Reported,
}

/// What the promotion policy does with a verdict.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerdictAction {
    /// Wait for a person.
    AwaitingApproval,
    /// Move `@champion`.
    Auto,
    /// Nothing.
    None,
}

/// The verdict on one arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExpVerdict {
    /// Always [`VERDICT_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub experiment: String,
    /// Its tenant.
    pub tenant: String,
    /// The arm.
    pub arm: String,
    /// The arm's config fingerprint.
    pub config_fingerprint: String,
    /// What it is about: never [`StatsLevel::Auto`].
    pub level: StatsLevel,
    /// The champion's checkpoint.
    pub champion_model_id: String,
    /// The champion's scorecards, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub champion_scorecards: Vec<String>,
    /// The arm's scorecards, by id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub challenger_scorecards: Vec<String>,
    /// The suite both were scored on.
    pub suite_hash: String,
    /// The metric policy.
    pub policy_hash: String,
    /// The version of the statistics that computed it
    /// (`blut_stats::ALGO`).
    pub algo: String,
    /// The seed of the resampling streams.
    pub rng_seed: u64,
    /// Monte Carlo resamples.
    pub resamples: u32,
    /// Which planned test this is, from 1.
    pub look: u32,
    /// Whether it used one up (D14): a target or guardrail was tested, or the
    /// arm was rejected for a seed that was stopped early or diverged.
    pub consumes_look: bool,
    /// Digest of the scorecards and seed outcomes it is computed from. The
    /// same evidence never uses a second look.
    pub evidence_digest: String,
    /// How many arms share the error rate.
    pub family_size: u32,
    /// The level each target was tested at.
    pub alpha_effective: f64,
    /// One entry per metric of the policy.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<MetricVerdict>,
    /// The arm's declared seeds, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seeds: Vec<SeedRow>,
    /// The conclusion.
    pub decision: Decision,
    /// Planned tests still unused after this one.
    #[serde(default, skip_serializing_if = "is_default")]
    pub looks_left: u32,
    /// Seeds a side that the next planned test should use. `None` when no test
    /// is left or more seeds cannot help.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settle_seeds: Option<u32>,
    /// Configs tested against this champion on this suite so far, this one
    /// included.
    #[serde(default, skip_serializing_if = "is_default")]
    pub arms_tried: u32,
    /// Inputs other than code and arguments that differ from the champion's:
    /// data files and package versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed: Vec<String>,
    /// Finished sentences a reader should see, such as that a test file was
    /// also used for training.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cautions: Vec<String>,
}

impl ExpVerdict {
    /// `decision` about `arm`, against the checkpoint `champion_model_id`. The
    /// first look, with nothing tested.
    pub fn new(
        experiment: impl Into<String>,
        tenant: impl Into<String>,
        arm: impl Into<String>,
        config_fingerprint: impl Into<String>,
        level: StatsLevel,
        champion_model_id: impl Into<String>,
        decision: Decision,
    ) -> Self {
        Self {
            schema: VERDICT_SCHEMA.to_string(),
            experiment: experiment.into(),
            tenant: tenant.into(),
            arm: arm.into(),
            config_fingerprint: config_fingerprint.into(),
            level,
            champion_model_id: champion_model_id.into(),
            champion_scorecards: Vec::new(),
            challenger_scorecards: Vec::new(),
            suite_hash: String::new(),
            policy_hash: String::new(),
            algo: String::new(),
            rng_seed: 0,
            resamples: 0,
            look: 1,
            consumes_look: false,
            evidence_digest: String::new(),
            family_size: 1,
            alpha_effective: 0.0,
            metrics: Vec::new(),
            seeds: Vec::new(),
            decision,
            looks_left: 0,
            settle_seeds: None,
            arms_tried: 0,
            changed: Vec::new(),
            cautions: Vec::new(),
        }
    }
}

builders!(ExpVerdict {
    with_champion_scorecards(champion_scorecards: Vec<String>),
    with_challenger_scorecards(challenger_scorecards: Vec<String>),
    with_suite_hash(suite_hash: String),
    with_policy_hash(policy_hash: String),
    with_algo(algo: String),
    with_rng_seed(rng_seed: u64),
    with_resamples(resamples: u32),
    with_look(look: u32),
    with_consumes_look(consumes_look: bool),
    with_evidence_digest(evidence_digest: String),
    with_family_size(family_size: u32),
    with_alpha_effective(alpha_effective: f64),
    with_metrics(metrics: Vec<MetricVerdict>),
    with_seeds(seeds: Vec<SeedRow>),
    with_looks_left(looks_left: u32),
    with_settle_seeds(settle_seeds: Option<u32>),
    with_arms_tried(arms_tried: u32),
    with_changed(changed: Vec<String>),
    with_cautions(cautions: Vec<String>),
});

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn variants_without_data_are_plain_strings() {
        for (value, text) in [
            (json!(Decision::Promote), "promote"),
            (json!(VerdictAction::AwaitingApproval), "awaiting_approval"),
            (json!(ScoreStatus::Measured), "measured"),
            (json!(MetricOutcome::Win), "win"),
            (
                json!(RejectReason::IdenticalToChampion),
                "identical_to_champion",
            ),
            (json!(Aggregate::WeightedMean), "weighted_mean"),
        ] {
            assert_eq!(value, json!(text));
        }
        assert_eq!(
            json!(Decision::Reject {
                reasons: vec![RejectReason::Diverged { seed: 3 }]
            }),
            json!({"reject": {"reasons": [{"diverged": {"seed": 3}}]}})
        );
        assert_eq!(
            json!(ScoreStatus::NonFinite {
                token: "nan".into()
            }),
            json!({"non_finite": {"token": "nan"}})
        );
    }

    #[test]
    fn improvement_is_positive_when_better() {
        let verdict = |direction| {
            MetricVerdict::new(
                "m",
                MetricRole::Target,
                direction,
                Method::NotTested { reason: "x".into() },
                MetricOutcome::Reported,
            )
            .with_values(0.5, 0.25)
        };
        let lower = verdict(Direction::Minimize);
        assert_eq!((lower.delta, lower.improvement), (Some(-0.25), Some(0.25)));
        assert_eq!(verdict(Direction::Maximize).improvement, Some(-0.25));
    }

    #[test]
    fn a_subject_names_its_checkpoint_and_config() {
        let champion = ScoredSubject::Champion {
            model_id: "m0".into(),
            config_fingerprint: String::new(),
        };
        assert_eq!(
            (champion.model_id(), champion.config_fingerprint()),
            ("m0", None)
        );
        let trial = ScoredSubject::Trial {
            arm: "conv".into(),
            trial_id: "digits.conv.s0".into(),
            seed: 0,
            seed_index: 0,
            run_uid: "job-1".into(),
            model_id: "m1".into(),
            config_fingerprint: "fp".into(),
        };
        assert_eq!(
            (trial.model_id(), trial.config_fingerprint()),
            ("m1", Some("fp"))
        );
    }

    /// A verdict that nothing was left out of reads back whole, and what is
    /// unset takes no space.
    #[test]
    fn verdicts_round_trip() {
        let bare = ExpVerdict::new(
            "digits",
            "default",
            "conv",
            "fp",
            StatsLevel::Config,
            "m0",
            Decision::Reported,
        );
        let text = serde_json::to_string(&bare).unwrap();
        for absent in [
            "looks_left",
            "settle_seeds",
            "arms_tried",
            "changed",
            "cautions",
            "null",
        ] {
            assert!(!text.contains(absent), "{absent}: {text}");
        }
        assert_eq!(serde_json::from_str::<ExpVerdict>(&text).unwrap(), bare);

        let full = bare
            .with_metrics(vec![
                MetricVerdict::new(
                    "accuracy",
                    MetricRole::Target,
                    Direction::Maximize,
                    Method::SeedPermutation {
                        exact: true,
                        n_champion: 5,
                        n_challenger: 5,
                    },
                    MetricOutcome::Win,
                )
                .with_values(0.5, 0.75)
                .with_ci(Interval::new(0.125, 0.375, 0.95)),
            ])
            .with_seeds(vec![
                SeedRow::new(0, 0, TrialOutcome::Completed).with_scorecard_id("s".to_string()),
            ])
            .with_looks_left(1u32)
            .with_settle_seeds(17)
            .with_arms_tried(6u32)
            .with_changed(vec!["data/train.npz".into()])
            .with_cautions(vec!["careful".into()]);
        let text = serde_json::to_string(&full).unwrap();
        assert_eq!(serde_json::from_str::<ExpVerdict>(&text).unwrap(), full);
    }
}
