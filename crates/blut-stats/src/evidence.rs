// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What a comparison is computed from: the champion's and the arm's seeds,
//! each with its scorecard and per-item scores.
//!
//! The caller (package EX-score) reads these from the experiment's records; this
//! crate only checks and compares them.

use std::collections::BTreeMap;

use blut_types::experiment::{Scorecard, TrialOutcome};

use crate::items::ItemTable;

/// How one seed's trial ended, as far as the statistics care.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeedOutcome {
    /// It has a checkpoint with a scorecard.
    Scored,
    /// It was stopped early, behind the champion's curve. That counts against
    /// the arm.
    EarlyStopped,
    /// Its loss stopped being a number. That counts against the arm.
    Diverged,
    /// There is no scorecard for it: it failed for a reason that says nothing
    /// about the arm, or it is not scored yet. It must be run or scored again.
    Missing,
}

/// One seed of one side.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SeedEvidence {
    /// The seed.
    pub seed: u64,
    /// Its place in its arm's list.
    pub seed_index: u32,
    /// The lineage id of its checkpoint. Empty when it has none.
    pub model_id: String,
    /// The fingerprint of the config that trained it. Empty when not known.
    pub config_fingerprint: String,
    /// How it ended.
    pub outcome: SeedOutcome,
    /// How its trial ended, for [`SeedRow`](blut_types::experiment::SeedRow).
    /// When `None`, it follows from `outcome` (`Missing` reads as `Failed`).
    pub trial_outcome: Option<TrialOutcome>,
    /// Its scorecard; required when `outcome` is `Scored`.
    pub scorecard: Option<Scorecard>,
    /// Its per-item scores, by the metric's name in the scorecard
    /// ([`MetricPolicy::scorecard_key`]). One table may serve several metrics.
    ///
    /// [`MetricPolicy::scorecard_key`]: blut_types::experiment::MetricPolicy::scorecard_key
    pub items: BTreeMap<String, ItemTable>,
}

impl SeedEvidence {
    /// Seed `seed`, number `seed_index`, of checkpoint `model_id` trained by
    /// config `config_fingerprint`, which ended as `outcome`.
    pub fn new(
        seed: u64,
        seed_index: u32,
        model_id: impl Into<String>,
        config_fingerprint: impl Into<String>,
        outcome: SeedOutcome,
    ) -> Self {
        Self {
            seed,
            seed_index,
            model_id: model_id.into(),
            config_fingerprint: config_fingerprint.into(),
            outcome,
            trial_outcome: None,
            scorecard: None,
            items: BTreeMap::new(),
        }
    }

    /// A scored seed. Its checkpoint and config come from the scorecard's
    /// subject.
    pub fn scored(seed: u64, seed_index: u32, scorecard: Scorecard) -> Self {
        let model_id = scorecard.subject.model_id().to_string();
        let fingerprint = scorecard
            .subject
            .config_fingerprint()
            .unwrap_or_default()
            .to_string();
        Self::new(seed, seed_index, model_id, fingerprint, SeedOutcome::Scored)
            .with_scorecard(Some(scorecard))
    }

    /// Set [`scorecard`](Self::scorecard).
    pub fn with_scorecard(mut self, scorecard: Option<Scorecard>) -> Self {
        self.scorecard = scorecard;
        self
    }

    /// Set [`trial_outcome`](Self::trial_outcome).
    pub fn with_trial_outcome(mut self, trial_outcome: Option<TrialOutcome>) -> Self {
        self.trial_outcome = trial_outcome;
        self
    }

    /// Set [`items`](Self::items).
    pub fn with_items(mut self, items: BTreeMap<String, ItemTable>) -> Self {
        self.items = items;
        self
    }

    /// Add the items of the scorecard metric `metric`.
    pub fn with_item_table(mut self, metric: impl Into<String>, table: ItemTable) -> Self {
        self.items.insert(metric.into(), table);
        self
    }

    /// Its scorecard, when it is scored.
    pub(crate) fn usable(&self) -> Option<&Scorecard> {
        match self.outcome {
            SeedOutcome::Scored => self.scorecard.as_ref(),
            _ => None,
        }
    }

    /// The [`TrialOutcome`] of its row.
    pub(crate) fn row_outcome(&self) -> TrialOutcome {
        self.trial_outcome.unwrap_or(match self.outcome {
            SeedOutcome::Scored => TrialOutcome::Completed,
            SeedOutcome::EarlyStopped => TrialOutcome::EarlyStopped,
            SeedOutcome::Diverged => TrialOutcome::Diverged,
            _ => TrialOutcome::Failed,
        })
    }
}

/// The arm being judged.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ArmEvidence {
    /// Its declared seeds, in declared order. The first is the checkpoint that
    /// can be promoted.
    pub seeds: Vec<SeedEvidence>,
    /// A control arm: reported, never promoted.
    pub control: bool,
    /// How many arms share the error rate: `[arms].max_generated` for an arm a
    /// sweep generated under `generated_family = "cap"`, else 1.
    pub family_size: u32,
}

impl ArmEvidence {
    /// An arm with `seeds`, alone in its family.
    pub fn new(seeds: Vec<SeedEvidence>) -> Self {
        Self {
            seeds,
            control: false,
            family_size: 1,
        }
    }

    /// Set [`control`](Self::control).
    pub fn with_control(mut self, control: bool) -> Self {
        self.control = control;
        self
    }

    /// Set [`family_size`](Self::family_size).
    pub fn with_family_size(mut self, family_size: u32) -> Self {
        self.family_size = family_size;
        self
    }
}

/// The champion.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ChampionEvidence {
    /// Its checkpoint, which a checkpoint-level verdict compares with.
    pub checkpoint: SeedEvidence,
    /// One seed per (config fingerprint, seed) of its config, the checkpoint
    /// itself included, which a config-level verdict compares with. A pair
    /// listed twice is refused: counting it twice would be pseudo-replication.
    pub config_seeds: Vec<SeedEvidence>,
}

impl ChampionEvidence {
    /// The champion `checkpoint`, with no other seeds of its config.
    pub fn new(checkpoint: SeedEvidence) -> Self {
        Self {
            config_seeds: vec![checkpoint.clone()],
            checkpoint,
        }
    }

    /// Set [`config_seeds`](Self::config_seeds).
    pub fn with_config_seeds(mut self, config_seeds: Vec<SeedEvidence>) -> Self {
        self.config_seeds = config_seeds;
        self
    }
}
