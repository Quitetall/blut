// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! From tested metrics to a decision.
//!
//! [`evaluate`] compares an arm with the champion under a metric policy. The
//! decision is the first of these that applies:
//!
//! 1. not comparable: the suite or tenant differs, a declared or shared
//!    comparability key differs, a side mixes comparability digests, a target
//!    or guardrail is missing or not finite, or its items cannot be paired
//!    (ids, a `null` score, clusters, weights);
//! 2. indeterminate: the look is past `max_looks`;
//! 3. reported: a control arm;
//! 4. rejected as identical: the same checkpoint (checkpoint level) or config
//!    (config level) as the champion;
//! 5. rejected: a declared seed was stopped early or diverged (at checkpoint
//!    level with `first_seed`, only seed 0 counts). Verdicts are never computed
//!    over the seeds that survived;
//! 6. indeterminate: evidence a test needs is missing;
//! 7. rejected: a target lost or a guardrail failed;
//! 8. promoted: under `any`, a target won, none lost and every guardrail
//!    passed; under `all`, every target won and every guardrail passed;
//! 9. rejected: every target is a tie or a trivial difference;
//! 10. indeterminate, with what would settle it.
//!
//! A verdict uses a look (D14) when a target or guardrail test ran or when rule
//! 5 decided; never under rules 1 to 4 and 6.

use std::collections::{BTreeMap, BTreeSet};

use blut_types::experiment::{
    Aggregate, Decision, Direction, Method, MetricOutcome, MetricPolicy, MetricRole, MetricScore,
    MetricSet, MetricVerdict, Mismatch, Needs, RejectReason, Replication, ScoreStatus, Scorecard,
    SeedRow, StatsLevel, TargetRule, is_valid_seed,
};
use serde::{Deserialize, Serialize};

use crate::bootstrap::{MIN_SEEDS_FOR_CI, paired_ci, seeds_ci};
use crate::evidence::{ArmEvidence, ChampionEvidence, SeedEvidence, SeedOutcome};
use crate::holm::{adjust, first_step_level};
use crate::needs::{self, Levels};
use crate::paired::{PairedUnits, pair, sign_flip};
use crate::rng::stream_seed;
use crate::seeds::tails;
use crate::special::sqrt;
use crate::{StatsError, Tails};

/// What [`evaluate`] concludes about an arm.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evaluation {
    /// One entry per metric of the policy, in its order.
    pub metrics: Vec<MetricVerdict>,
    /// The arm's declared seeds, in order.
    pub seeds: Vec<SeedRow>,
    /// The conclusion.
    pub decision: Decision,
    /// What it is about: checkpoint or config, never auto.
    pub level: StatsLevel,
    /// How many arms share the error rate.
    pub family_size: u32,
    /// The level each target was tested at: `alpha / max_looks /
    /// family_size`.
    pub alpha_effective: f64,
    /// The seed of the resampling streams.
    pub rng_seed: u64,
    /// Monte Carlo resamples.
    pub resamples: u32,
    /// Whether it uses a look (D14).
    pub consumes_look: bool,
    /// Sentences a reader should see, such as that two seeds gave the same
    /// model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl Evaluation {
    /// `decision` at `level`, with nothing tested.
    pub fn new(decision: Decision, level: StatsLevel) -> Self {
        Self {
            metrics: Vec::new(),
            seeds: Vec::new(),
            decision,
            level,
            family_size: 1,
            alpha_effective: 0.0,
            rng_seed: 0,
            resamples: 0,
            consumes_look: false,
            notes: Vec::new(),
        }
    }
}

/// The note of a checkpoint-level test without item scores.
pub const NO_ITEMS: &str = "no per-item scores: use level = config";
/// The note of a verdict past its last planned look.
pub const LOOKS_USED: &str = "this config has used its looks against this champion and suite";
/// The note when no number of arm seeds can settle a config-level test.
pub const REPLICATE_CHAMPION: &str = "replicate the champion";

/// Compare `challenger` with `champion` under `set`, at look `look` (from 1).
/// `declared_comparability` is the experiment's `comparability` list; each
/// metric's `requires` adds to it.
///
/// Errors only when the input cannot be compared at all: a policy no test can
/// run under, a seed or a champion config seed listed twice, no declared seed.
pub fn evaluate(
    set: &MetricSet,
    champion: &ChampionEvidence,
    challenger: &ArmEvidence,
    declared_comparability: &[String],
    look: u32,
) -> Result<Evaluation, StatsError> {
    validate(set, champion, challenger, look)?;
    let mut run = Run::new(set, champion, challenger, declared_comparability, look);
    Ok(run.evaluate())
}

fn validate(
    set: &MetricSet,
    champion: &ChampionEvidence,
    challenger: &ArmEvidence,
    look: u32,
) -> Result<(), StatsError> {
    let s = &set.stats;
    let policy = |what: String| Err(StatsError::Policy(what));
    for (name, value) in [("alpha", s.alpha), ("guardrail_alpha", s.guardrail_alpha)] {
        if !(value > 0.0 && value <= 0.5) {
            return policy(format!("{name} must be in (0, 0.5], not {value}"));
        }
    }
    if !(s.power > 0.0 && s.power < 1.0) {
        return policy(format!("power must be in (0, 1), not {}", s.power));
    }
    if s.resamples == 0 {
        return policy("resamples must be at least 1".into());
    }
    if s.max_looks == 0 {
        return policy("max_looks must be at least 1".into());
    }
    let mut names = BTreeSet::new();
    for m in &set.metrics {
        if m.metric.is_empty() || !names.insert(m.metric.as_str()) {
            return policy(format!("metric {:?} is empty or listed twice", m.metric));
        }
        for (what, value) in [("min_effect", m.min_effect), ("margin", m.margin)] {
            if let Some(v) = value
                && !(v.is_finite() && v >= 0.0)
            {
                return policy(format!("{}: {what} must be finite and >= 0", m.metric));
            }
        }
    }
    if !set.metrics.iter().any(|m| m.role == MetricRole::Target) {
        return policy("no target metric: there is nothing to win".into());
    }
    let evidence = |what: String| Err(StatsError::Evidence(what));
    if challenger.family_size == 0 {
        return evidence("family_size must be at least 1".into());
    }
    if look == 0 {
        return evidence("looks count from 1".into());
    }
    if challenger.seeds.is_empty() {
        return evidence("the arm declares no seed".into());
    }
    let mut seeds = BTreeSet::new();
    for s in &challenger.seeds {
        if !is_valid_seed(s.seed) || !seeds.insert(s.seed) {
            return evidence(format!("arm seed {} is invalid or listed twice", s.seed));
        }
    }
    let mut pairs = BTreeSet::new();
    for s in champion.config_seeds.iter().chain([&champion.checkpoint]) {
        if !is_valid_seed(s.seed) {
            return evidence(format!("champion seed {} is invalid", s.seed));
        }
    }
    for s in &champion.config_seeds {
        if !pairs.insert((s.config_fingerprint.as_str(), s.seed)) {
            return evidence(format!(
                "champion config seed ({}, {}) is listed twice: counting it twice would be \
                 pseudo-replication",
                s.config_fingerprint, s.seed
            ));
        }
    }
    Ok(())
}

/// One metric tested on one pair of sides, before the targets are adjusted
/// together and classified.
#[derive(Debug, Clone)]
struct Tested {
    verdict: MetricVerdict,
    ran: bool,
    better: Option<f64>,
    worse: Option<f64>,
    within_upper: Option<f64>,
    within_lower: Option<f64>,
    noninferior: Option<f64>,
    fail: Option<f64>,
    min_p: Option<f64>,
    shifted_ok: bool,
    /// Checkpoint level: standard deviation per unit and items per unit.
    scale: Option<(f64, f64)>,
    /// Config level: standard deviation over seeds.
    sigma: Option<f64>,
}

impl Tested {
    fn new(verdict: MetricVerdict) -> Self {
        Self {
            verdict,
            ran: false,
            better: None,
            worse: None,
            within_upper: None,
            within_lower: None,
            noninferior: None,
            fail: None,
            min_p: None,
            shifted_ok: true,
            scale: None,
            sigma: None,
        }
    }
}

/// How a metric's items pair at checkpoint level.
#[derive(Debug, Clone)]
enum Pairing {
    Units(PairedUnits),
    NoItems,
    Mismatch(Mismatch),
}

/// The sides of the comparison at its level.
enum Sides<'a> {
    Checkpoint {
        champion: &'a SeedEvidence,
        /// Seed 0, or every declared seed under `each_seed`.
        tested: Vec<&'a SeedEvidence>,
    },
    Config {
        champion: Vec<&'a SeedEvidence>,
        arm: Vec<&'a SeedEvidence>,
    },
}

struct Run<'a> {
    set: &'a MetricSet,
    champion: &'a ChampionEvidence,
    arm: &'a ArmEvidence,
    declared: BTreeSet<String>,
    look: u32,
    alpha: f64,
    alpha_c: f64,
    gamma: f64,
    level: StatsLevel,
    sides: Sides<'a>,
    notes: Vec<String>,
    /// Notes that say what would settle an indeterminate verdict.
    settle: Vec<String>,
}

impl<'a> Run<'a> {
    fn new(
        set: &'a MetricSet,
        champion: &'a ChampionEvidence,
        arm: &'a ArmEvidence,
        declared_comparability: &[String],
        look: u32,
    ) -> Self {
        let stats = &set.stats;
        let per = f64::from(stats.max_looks) * f64::from(arm.family_size);
        let alpha = stats.alpha / per;
        let gamma = stats.guardrail_alpha / per;
        let k = set
            .metrics
            .iter()
            .filter(|m| m.role == MetricRole::Target)
            .count();
        let alpha_c = first_step_level(alpha, k, stats.target_rule);
        let mut notes = Vec::new();
        let arm_scored = distinct(&arm.seeds, "the arm", &mut notes);
        let champion_scored = distinct(&champion.config_seeds, "the champion's config", &mut notes);
        let level = match stats.level {
            StatsLevel::Checkpoint => StatsLevel::Checkpoint,
            StatsLevel::Config => StatsLevel::Config,
            _ => {
                let (n, m) = (arm_scored.len(), champion_scored.len());
                if n >= 2 && m >= 2 && crate::seeds::min_exact_p(n, m) <= alpha_c {
                    StatsLevel::Config
                } else {
                    StatsLevel::Checkpoint
                }
            }
        };
        let sides = if level == StatsLevel::Config {
            Sides::Config {
                champion: champion_scored,
                arm: arm_scored,
            }
        } else {
            let tested = match stats.replication {
                Replication::EachSeed => arm.seeds.iter().collect(),
                _ => vec![&arm.seeds[0]],
            };
            Sides::Checkpoint {
                champion: &champion.checkpoint,
                tested,
            }
        };
        let mut declared: BTreeSet<String> = declared_comparability.iter().cloned().collect();
        for m in &set.metrics {
            if matches!(m.role, MetricRole::Target | MetricRole::Guardrail) {
                declared.extend(m.requires.iter().cloned());
            }
        }
        Self {
            set,
            champion,
            arm,
            declared,
            look,
            alpha,
            alpha_c,
            gamma,
            level,
            sides,
            notes,
            settle: Vec::new(),
        }
    }

    fn evaluate(&mut self) -> Evaluation {
        // 1. Not comparable.
        let (reasons, metric_mismatch, pairings) = self.comparability();
        if !reasons.is_empty() {
            let metrics = self.untested("the two sides are not comparable", &metric_mismatch);
            return self.finish(Decision::NotComparable { reasons }, metrics, false);
        }
        // 2. No look left.
        if self.look > self.set.stats.max_looks {
            let metrics = self.untested("no planned test is left", &metric_mismatch);
            let needs = Needs::new().with_note(Some(LOOKS_USED.to_string()));
            return self.finish(Decision::Indeterminate { needs }, metrics, false);
        }
        // 3. A control arm is reported: tested when its evidence is complete,
        // and never using a look.
        let control = self.arm.control;
        if !control {
            // 4. The same model.
            if self.identical() {
                let metrics = self.untested("it is the champion", &metric_mismatch);
                let reasons = vec![RejectReason::IdenticalToChampion];
                return self.finish(Decision::Reject { reasons }, metrics, false);
            }
            // 5. A seed that counts against the arm.
            let failed = self.failed_seeds();
            if !failed.is_empty() {
                let metrics = self.untested(
                    "a declared seed did not finish; verdicts are never computed over the seeds \
                     that did",
                    &metric_mismatch,
                );
                return self.finish(Decision::Reject { reasons: failed }, metrics, true);
            }
        }
        // 6. Missing evidence.
        let missing = self.missing();
        if !missing.is_empty() || (control && !self.failed_seeds().is_empty()) {
            let metrics = self.untested("evidence is missing", &metric_mismatch);
            if control {
                return self.finish(Decision::Reported, metrics, false);
            }
            let needs = Needs::new().with_note(Some(missing.join("; ")));
            return self.finish(Decision::Indeterminate { needs }, metrics, false);
        }
        let metrics = if matches!(self.sides, Sides::Config { .. }) {
            self.test_config(&metric_mismatch)
        } else {
            self.test_checkpoint(&pairings, &metric_mismatch)
        };
        let ran = metrics
            .iter()
            .any(|t| matches!(t.verdict.role, MetricRole::Target | MetricRole::Guardrail) && t.ran);
        let decision = if control {
            Decision::Reported
        } else {
            self.decide(&metrics)
        };
        let verdicts = metrics.into_iter().map(|t| t.verdict).collect();
        self.finish(decision, verdicts, ran && !control)
    }

    fn finish(
        &mut self,
        decision: Decision,
        metrics: Vec<MetricVerdict>,
        consumes_look: bool,
    ) -> Evaluation {
        let stats = &self.set.stats;
        let mut notes = std::mem::take(&mut self.notes);
        for note in std::mem::take(&mut self.settle) {
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
        Evaluation {
            metrics,
            seeds: self
                .arm
                .seeds
                .iter()
                .map(|s| SeedRow::new(s.seed, s.seed_index, s.row_outcome()))
                .collect(),
            decision,
            level: self.level,
            family_size: self.arm.family_size,
            alpha_effective: self.alpha,
            rng_seed: stats.rng_seed,
            resamples: stats.resamples,
            consumes_look,
            notes,
        }
    }

    // ── rule 1 ──────────────────────────────────────────────────────

    /// The decision's mismatches, each metric's own, and the checkpoint-level
    /// pairings (per tested seed, per metric).
    #[allow(clippy::type_complexity)]
    fn comparability(&self) -> (Vec<Mismatch>, BTreeMap<String, Mismatch>, Vec<Vec<Pairing>>) {
        let mut reasons: Vec<Mismatch> = Vec::new();
        let mut own: BTreeMap<String, Mismatch> = BTreeMap::new();
        let push = |reasons: &mut Vec<Mismatch>, m: Mismatch| {
            if !reasons.iter().any(|r| r.key == m.key) {
                reasons.push(m);
            }
        };
        let (cp, ch) = self.cards();
        let config = matches!(self.sides, Sides::Config { .. });
        for m in side_mismatches(&cp, &ch, &self.declared, config) {
            push(&mut reasons, m);
        }
        for policy in &self.set.metrics {
            let decisive = matches!(policy.role, MetricRole::Target | MetricRole::Guardrail);
            let mut found = presence(policy, &cp, &ch);
            if found.is_none() && !decisive {
                // A cost or information metric's own requirements.
                found = policy.requires.iter().find_map(|req| {
                    let rc = cp.first()?.comparability.get(req);
                    ch.iter().find_map(|h| {
                        let rh = h.comparability.get(req);
                        (rc.is_none() || rc != rh).then(|| {
                            Mismatch::new(req.clone())
                                .with_champion(rc.cloned())
                                .with_challenger(rh.cloned())
                        })
                    })
                });
            }
            if let Some(m) = found {
                if decisive {
                    push(&mut reasons, m.clone());
                }
                own.insert(policy.metric.clone(), m);
            }
        }
        let mut pairings = Vec::new();
        if let Sides::Checkpoint { champion, tested } = &self.sides {
            for seed in tested {
                let row: Vec<Pairing> = self
                    .set
                    .metrics
                    .iter()
                    .map(|p| pairing(p, champion, seed))
                    .collect();
                for (policy, p) in self.set.metrics.iter().zip(&row) {
                    if let Pairing::Mismatch(m) = p {
                        if matches!(policy.role, MetricRole::Target | MetricRole::Guardrail) {
                            push(&mut reasons, m.clone());
                        }
                        own.entry(policy.metric.clone())
                            .or_insert_with(|| m.clone());
                    }
                }
                pairings.push(row);
            }
        }
        (reasons, own, pairings)
    }

    /// The scorecards in use: the champion side's and the arm side's.
    fn cards(&self) -> (Vec<&'a Scorecard>, Vec<&'a Scorecard>) {
        match &self.sides {
            Sides::Checkpoint { champion, tested } => (
                champion.usable().into_iter().collect(),
                tested.iter().filter_map(|s| s.usable()).collect(),
            ),
            Sides::Config { champion, arm } => (
                champion.iter().filter_map(|s| s.usable()).collect(),
                arm.iter().filter_map(|s| s.usable()).collect(),
            ),
        }
    }

    // ── rules 4 to 6 ────────────────────────────────────────────────

    fn identical(&self) -> bool {
        match &self.sides {
            Sides::Checkpoint { champion, .. } => {
                let seed0 = &self.arm.seeds[0].model_id;
                !seed0.is_empty() && *seed0 == champion.model_id
            }
            Sides::Config { .. } => {
                let arm = first_fingerprint(self.arm.seeds.iter());
                let champion = first_fingerprint(
                    std::iter::once(&self.champion.checkpoint)
                        .chain(self.champion.config_seeds.iter()),
                );
                arm.is_some() && arm == champion
            }
        }
    }

    /// The declared seeds that count against the arm.
    fn failed_seeds(&self) -> Vec<RejectReason> {
        let first_only = matches!(self.sides, Sides::Checkpoint { .. })
            && !matches!(self.set.stats.replication, Replication::EachSeed);
        let seeds = if first_only {
            &self.arm.seeds[..1]
        } else {
            &self.arm.seeds[..]
        };
        seeds
            .iter()
            .filter_map(|s| match s.outcome {
                SeedOutcome::EarlyStopped => Some(RejectReason::EarlyStopped { seed: s.seed }),
                SeedOutcome::Diverged => Some(RejectReason::Diverged { seed: s.seed }),
                _ => None,
            })
            .collect()
    }

    /// What must be run or scored again before the test can run.
    fn missing(&self) -> Vec<String> {
        let lacks = |s: &SeedEvidence| {
            s.usable().is_none()
                && !matches!(s.outcome, SeedOutcome::EarlyStopped | SeedOutcome::Diverged)
        };
        let mut out = Vec::new();
        match &self.sides {
            Sides::Checkpoint { champion, tested } => {
                if champion.usable().is_none() {
                    out.push("rescore the champion".to_string());
                }
                for s in tested.iter().filter(|s| lacks(s)) {
                    out.push(format!("rerun seed {}", s.seed));
                }
            }
            Sides::Config { .. } => {
                for s in self.champion.config_seeds.iter().filter(|s| lacks(s)) {
                    out.push(format!("rescore champion seed {}", s.seed));
                }
                for s in self.arm.seeds.iter().filter(|s| lacks(s)) {
                    out.push(format!("rerun seed {}", s.seed));
                }
            }
        }
        out
    }

    /// Every metric with its values, untested for `reason`.
    fn untested(&self, reason: &str, own: &BTreeMap<String, Mismatch>) -> Vec<MetricVerdict> {
        self.set
            .metrics
            .iter()
            .map(|policy| {
                let outcome = match (own.get(&policy.metric), policy.role) {
                    (Some(m), _) => MetricOutcome::NotComparable { reason: m.clone() },
                    (None, MetricRole::Target | MetricRole::Guardrail) => {
                        MetricOutcome::Indeterminate
                    }
                    _ => MetricOutcome::Reported,
                };
                let mut v = verdict(policy, not_tested(reason), outcome);
                if let Some((c, h)) = self.values(policy) {
                    v = v.with_values(c, h);
                }
                v
            })
            .collect()
    }

    /// The champion's and the arm's value of `policy`: at config level, the
    /// means over the seeds.
    fn values(&self, policy: &MetricPolicy) -> Option<(f64, f64)> {
        let key = policy.scorecard_key();
        match &self.sides {
            Sides::Checkpoint { champion, tested } => Some((
                value(champion.usable()?, key)?,
                value(tested.first()?.usable()?, key)?,
            )),
            Sides::Config { champion, arm } => Some((
                mean(&seed_values(champion, key)?)?,
                mean(&seed_values(arm, key)?)?,
            )),
        }
    }

    // ── the tests ───────────────────────────────────────────────────

    fn stream(&self, policy: &MetricPolicy) -> u64 {
        stream_seed(self.set.stats.rng_seed, &policy.metric, self.look)
    }

    /// The level a metric's interval and tests use.
    fn level_of(&self, policy: &MetricPolicy) -> f64 {
        match policy.role {
            MetricRole::Guardrail => self.gamma,
            _ => self.alpha,
        }
    }

    fn test_checkpoint(
        &mut self,
        pairings: &[Vec<Pairing>],
        own: &BTreeMap<String, Mismatch>,
    ) -> Vec<Tested> {
        let Sides::Checkpoint { champion, tested } = &self.sides else {
            return Vec::new();
        };
        let (champion, tested) = (*champion, tested.clone());
        let cp = champion.usable();
        let mut per_seed: Vec<Vec<Tested>> = Vec::new();
        for (seed, row) in tested.iter().zip(pairings) {
            let ch = seed.usable();
            let mut metrics: Vec<Tested> = self
                .set
                .metrics
                .iter()
                .zip(row)
                .map(|(policy, pairing)| self.checkpoint_metric(policy, cp, ch, pairing, own))
                .collect();
            self.classify(&mut metrics);
            per_seed.push(metrics);
        }
        if per_seed.len() > 1 {
            for (seed, metrics) in tested.iter().zip(&per_seed).skip(1) {
                let words: Vec<String> = metrics
                    .iter()
                    .filter(|t| {
                        matches!(t.verdict.role, MetricRole::Target | MetricRole::Guardrail)
                    })
                    .map(|t| format!("{} {}", t.verdict.metric, word(&t.verdict.outcome)))
                    .collect();
                self.notes.push(format!(
                    "each_seed: seed {}: {}",
                    seed.seed,
                    words.join(", ")
                ));
            }
        }
        combine_seeds(per_seed)
    }

    fn checkpoint_metric(
        &self,
        policy: &MetricPolicy,
        cp: Option<&Scorecard>,
        ch: Option<&Scorecard>,
        pairing: &Pairing,
        own: &BTreeMap<String, Mismatch>,
    ) -> Tested {
        let key = policy.scorecard_key();
        let decisive = matches!(policy.role, MetricRole::Target | MetricRole::Guardrail);
        let base = if decisive {
            MetricOutcome::Indeterminate
        } else {
            MetricOutcome::Reported
        };
        let mut v = verdict(policy, not_tested(NO_ITEMS), base);
        if let (Some(c), Some(h)) = (
            cp.and_then(|c| value(c, key)),
            ch.and_then(|h| value(h, key)),
        ) {
            v = v.with_values(c, h);
        }
        if let Some(m) = own.get(&policy.metric) {
            // Only a cost or information metric gets here with its own
            // mismatch; a decisive one stopped the comparison under rule 1.
            v.outcome = MetricOutcome::NotComparable { reason: m.clone() };
            return Tested::new(v);
        }
        let Pairing::Units(units) = pairing else {
            if !decisive {
                v.method = not_tested("reported, not tested");
            }
            return Tested::new(v);
        };
        if units.units() == 0 {
            v.method = not_tested("no item has weight");
            return Tested::new(v);
        }
        let seed = self.stream(policy);
        let stats = &self.set.stats;
        let level = self.level_of(policy);
        v = v
            .with_ci(paired_ci(units, level, stats.resamples, seed))
            .with_n_units(Some(units.n_items()));
        if !decisive {
            v.method = not_tested("reported, not tested");
            return Tested::new(v);
        }
        let flip = |shift: f64| sign_flip(units, shift, stats.resamples, seed);
        let Some(base) = flip(0.0) else {
            return Tested::new(v);
        };
        v.method = Method::PairedSignFlip {
            exact: base.exact,
            units: units.units() as u64,
            clustered: units.clustered(),
        };
        v = v.with_min_achievable_p(Some(base.min_p));
        let mut t = Tested::new(v);
        t.ran = true;
        t.min_p = Some(base.min_p);
        t.shifted_ok = units.units() >= stats.min_units_shifted as usize;
        t.scale = Some((
            units.se() * sqrt(units.units() as f64),
            units.n_items() as f64 / units.units() as f64,
        ));
        self.shifted_tests(&mut t, policy, base, flip);
        t
    }

    fn test_config(&mut self, own: &BTreeMap<String, Mismatch>) -> Vec<Tested> {
        let Sides::Config { champion, arm } = &self.sides else {
            return Vec::new();
        };
        let (champion, arm) = (champion.clone(), arm.clone());
        let enough = champion.len() >= 2 && arm.len() >= 2;
        if !enough {
            self.settle
                .push("a config-level test needs at least 2 seeds a side".to_string());
        }
        let mut short_ci = false;
        let mut metrics: Vec<Tested> = Vec::new();
        for policy in &self.set.metrics {
            let key = policy.scorecard_key();
            let decisive = matches!(policy.role, MetricRole::Target | MetricRole::Guardrail);
            let base = if decisive {
                MetricOutcome::Indeterminate
            } else {
                MetricOutcome::Reported
            };
            let mut v = verdict(policy, not_tested("reported, not tested"), base);
            if let Some((c, h)) = self.values(policy) {
                v = v.with_values(c, h);
            }
            let n = common_n(champion.iter().chain(&arm).filter_map(|s| s.usable()), key);
            v = v.with_n_units(n);
            if let Some(m) = own.get(&policy.metric) {
                v.outcome = MetricOutcome::NotComparable { reason: m.clone() };
                metrics.push(Tested::new(v));
                continue;
            }
            let (Some(a), Some(b)) = (seed_values(&champion, key), seed_values(&arm, key)) else {
                metrics.push(Tested::new(v));
                continue;
            };
            let sign = orientation(policy.direction);
            let oa: Vec<f64> = a.iter().map(|x| sign * x).collect();
            let ob: Vec<f64> = b.iter().map(|x| sign * x).collect();
            let stats = &self.set.stats;
            let seed = self.stream(policy);
            let level = self.level_of(policy);
            let ci = seeds_ci(&oa, &ob, level, stats.resamples, seed);
            if ci.is_none() && (oa.len() < MIN_SEEDS_FOR_CI || ob.len() < MIN_SEEDS_FOR_CI) {
                short_ci = true;
            }
            v = v.with_ci(ci);
            if !decisive {
                metrics.push(Tested::new(v));
                continue;
            }
            if !enough {
                v.method = not_tested("a config-level test needs at least 2 seeds a side");
                metrics.push(Tested::new(v));
                continue;
            }
            let run = |shift: f64| {
                let shifted: Vec<f64> = ob.iter().map(|x| x + shift).collect();
                tails(&oa, &shifted, stats.resamples, seed).ok()
            };
            let Some(base_tails) = run(0.0) else {
                metrics.push(Tested::new(v));
                continue;
            };
            v.method = Method::SeedPermutation {
                exact: base_tails.exact,
                n_champion: oa.len() as u32,
                n_challenger: ob.len() as u32,
            };
            v = v.with_min_achievable_p(Some(base_tails.min_p));
            let mut t = Tested::new(v);
            t.ran = true;
            t.min_p = Some(base_tails.min_p);
            t.sigma = pooled_sd(&oa, &ob);
            self.shifted_tests(&mut t, policy, base_tails, run);
            metrics.push(t);
        }
        if short_ci {
            self.notes.push(format!(
                "no interval over fewer than {MIN_SEEDS_FOR_CI} seeds a side: a bootstrap over so \
                 few seeds is far too narrow"
            ));
        }
        self.classify(&mut metrics);
        metrics
    }

    /// The p-values of `policy` from the unshifted pass `base` and the shifted
    /// passes `run(shift)`, which tests `improvement + shift`.
    fn shifted_tests(
        &self,
        t: &mut Tested,
        policy: &MetricPolicy,
        base: Tails,
        run: impl Fn(f64) -> Option<Tails>,
    ) {
        t.better = Some(base.greater);
        t.worse = Some(base.less);
        match policy.role {
            MetricRole::Target => {
                let m = policy.min_effect.unwrap_or(0.0);
                if m == 0.0 {
                    t.within_upper = Some(base.less);
                    t.within_lower = Some(base.greater);
                } else if t.shifted_ok {
                    // H0: improvement >= m, and H0: improvement <= -m.
                    t.within_upper = run(-m).map(|x| x.less);
                    t.within_lower = run(m).map(|x| x.greater);
                }
                t.verdict = t
                    .verdict
                    .clone()
                    .with_p_better_raw(t.better)
                    .with_p_within_upper(t.within_upper)
                    .with_p_within_lower(t.within_lower);
            }
            MetricRole::Guardrail => {
                let g = policy.margin.unwrap_or(0.0);
                let shifted = if g == 0.0 {
                    Some(base)
                } else if t.shifted_ok {
                    run(g)
                } else {
                    None
                };
                // Pass: H0: improvement <= -g rejected. Fail: H0: improvement
                // >= -g rejected.
                t.noninferior = shifted.map(|x| x.greater);
                t.fail = shifted.map(|x| x.less);
                t.verdict = t
                    .verdict
                    .clone()
                    .with_p_noninferior(t.noninferior)
                    .with_p_worse_adj(t.fail);
            }
            _ => {}
        }
    }

    /// Adjust the targets together, then give each tested metric its outcome.
    fn classify(&mut self, metrics: &mut [Tested]) {
        let rule = self.set.stats.target_rule;
        let targets: Vec<usize> = (0..metrics.len())
            .filter(|&i| metrics[i].verdict.role == MetricRole::Target)
            .collect();
        let raw = |f: fn(&Tested) -> Option<f64>| -> Vec<f64> {
            targets
                .iter()
                .map(|&i| f(&metrics[i]).unwrap_or(1.0))
                .collect()
        };
        let better = adjust(&raw(|t| t.better), rule);
        let worse = adjust(&raw(|t| t.worse), rule);
        for (j, &i) in targets.iter().enumerate() {
            let t = &mut metrics[i];
            if t.ran {
                t.verdict.p_better_adj = Some(better[j]);
                t.verdict.p_worse_adj = Some(worse[j]);
            }
        }
        for t in metrics.iter_mut() {
            if !t.ran {
                let decisive = matches!(t.verdict.role, MetricRole::Target | MetricRole::Guardrail);
                if decisive && t.verdict.method == not_tested(NO_ITEMS) {
                    self.settle.push(NO_ITEMS.to_string());
                }
                continue;
            }
            let outcome = match t.verdict.role {
                MetricRole::Target => self.classify_target(t),
                MetricRole::Guardrail => self.classify_guardrail(t),
                _ => continue,
            };
            t.verdict.outcome = outcome;
        }
    }

    fn structural(&mut self, t: &Tested, level: f64) -> bool {
        let Some(min_p) = t.min_p.filter(|&p| p > level) else {
            return false;
        };
        let units = match &t.verdict.method {
            Method::PairedSignFlip { units, .. } => format!("{units} units"),
            Method::SeedPermutation {
                n_champion,
                n_challenger,
                ..
            } => format!("{n_challenger} against {n_champion} seeds"),
            _ => "this test".to_string(),
        };
        self.settle.push(format!(
            "{}: with {units} the smallest p-value is {min_p}, above the level {level}; no \
             result can be significant",
            t.verdict.metric
        ));
        true
    }

    fn unshiftable(&mut self, t: &Tested, effect: f64) -> bool {
        if effect == 0.0 || t.shifted_ok {
            return false;
        }
        let units = match t.verdict.method {
            Method::PairedSignFlip { units, .. } => units,
            _ => 0,
        };
        self.settle.push(format!(
            "{}: a test against a shifted null needs at least {} units; there are {units}",
            t.verdict.metric, self.set.stats.min_units_shifted
        ));
        true
    }

    fn classify_target(&mut self, t: &Tested) -> MetricOutcome {
        let alpha = self.alpha;
        if self.structural(t, self.alpha_c) {
            return MetricOutcome::Indeterminate;
        }
        let m = t.verdict.min_effect.unwrap_or(0.0);
        if self.unshiftable(t, m) {
            return MetricOutcome::Indeterminate;
        }
        let at = |p: Option<f64>| p.is_some_and(|p| p <= alpha);
        let better = at(t.verdict.p_better_adj);
        let worse = at(t.verdict.p_worse_adj);
        let upper = at(t.within_upper);
        let lower = at(t.within_lower);
        match (better, worse) {
            (true, _) if upper => MetricOutcome::Trivial,
            (true, _) => MetricOutcome::Win,
            (_, true) if lower => MetricOutcome::Trivial,
            (_, true) => MetricOutcome::Loss,
            _ if upper && lower => MetricOutcome::Tie,
            _ => MetricOutcome::Indeterminate,
        }
    }

    fn classify_guardrail(&mut self, t: &Tested) -> MetricOutcome {
        let gamma = self.gamma;
        if self.structural(t, gamma) {
            return MetricOutcome::Indeterminate;
        }
        let policy_margin = self
            .set
            .metrics
            .iter()
            .find(|p| p.metric == t.verdict.metric)
            .and_then(|p| p.margin)
            .unwrap_or(0.0);
        if self.unshiftable(t, policy_margin) {
            return MetricOutcome::Indeterminate;
        }
        if t.noninferior.is_some_and(|p| p <= gamma) {
            MetricOutcome::Pass
        } else if t.fail.is_some_and(|p| p <= gamma) {
            MetricOutcome::Fail
        } else {
            MetricOutcome::Indeterminate
        }
    }

    // ── rules 7 to 10 ───────────────────────────────────────────────

    fn decide(&mut self, metrics: &[Tested]) -> Decision {
        let of = |role: MetricRole| {
            metrics
                .iter()
                .map(|t| &t.verdict)
                .filter(move |v| v.role == role)
        };
        let mut reasons = Vec::new();
        for v in of(MetricRole::Target) {
            if v.outcome == MetricOutcome::Loss {
                reasons.push(RejectReason::TargetLoss {
                    metric: v.metric.clone(),
                });
            }
        }
        for v in of(MetricRole::Guardrail) {
            if v.outcome == MetricOutcome::Fail {
                reasons.push(RejectReason::GuardrailFail {
                    metric: v.metric.clone(),
                });
            }
        }
        if !reasons.is_empty() {
            return Decision::Reject { reasons };
        }
        let guardrails_pass = of(MetricRole::Guardrail).all(|v| v.outcome == MetricOutcome::Pass);
        let win = |v: &MetricVerdict| v.outcome == MetricOutcome::Win;
        let targets_win = match self.set.stats.target_rule {
            TargetRule::Any => of(MetricRole::Target).any(win),
            _ => of(MetricRole::Target).all(win),
        };
        if targets_win && guardrails_pass {
            return Decision::Promote;
        }
        if of(MetricRole::Target)
            .all(|v| matches!(v.outcome, MetricOutcome::Tie | MetricOutcome::Trivial))
        {
            return Decision::Reject {
                reasons: vec![RejectReason::NoMeaningfulImprovement],
            };
        }
        Decision::Indeterminate {
            needs: self.needs(metrics),
        }
    }

    fn needs(&mut self, metrics: &[Tested]) -> Needs {
        let set = self.set;
        let find =
            |policy: &MetricPolicy| metrics.iter().find(|t| t.verdict.metric == policy.metric);
        let mut needs = Needs::new();
        match &self.sides {
            Sides::Checkpoint { tested, .. } => {
                let seeds = Levels::tested_seeds(set.stats.replication, tested.len());
                let levels = Levels::new(set, self.arm.family_size, seeds);
                needs = needs.with_items(needs::checkpoint_items(set, &levels, |p| {
                    find(p).and_then(|t| t.scale)
                }));
            }
            Sides::Config { champion, arm } => {
                let levels = Levels::new(set, self.arm.family_size, 1);
                let m_c = champion.len() as u32;
                let found =
                    needs::config_seeds(set, &levels, m_c, |p| find(p).and_then(|t| t.sigma));
                let mut per_arm = found.per_arm;
                let mut champion_seeds = found.champion;
                if found.champion.is_some() {
                    self.settle.push(format!(
                        "{REPLICATE_CHAMPION}: against {m_c} champion seeds no number of arm \
                         seeds is enough"
                    ));
                }
                if arm.len() < 2 {
                    per_arm = Some(per_arm.unwrap_or(2).max(2));
                }
                if champion.len() < 2 {
                    champion_seeds = Some(champion_seeds.unwrap_or(2).max(2));
                }
                needs = needs
                    .with_seeds_per_arm(per_arm)
                    .with_champion_seeds(champion_seeds);
            }
        }
        let mut seen = BTreeSet::new();
        let notes: Vec<&String> = self.settle.iter().filter(|n| seen.insert(*n)).collect();
        if !notes.is_empty() {
            let joined: Vec<&str> = notes.iter().map(|s| s.as_str()).collect();
            needs = needs.with_note(Some(joined.join("; ")));
        }
        needs
    }
}

// ── helpers ─────────────────────────────────────────────────────────

fn first_fingerprint<'b>(mut seeds: impl Iterator<Item = &'b SeedEvidence>) -> Option<&'b str> {
    seeds
        .find(|s| !s.config_fingerprint.is_empty())
        .map(|s| s.config_fingerprint.as_str())
}

/// The scored seeds of one side, a checkpoint counted once: two seeds with the
/// same model mean the program ignored its seed.
fn distinct<'a>(
    seeds: &'a [SeedEvidence],
    side: &str,
    notes: &mut Vec<String>,
) -> Vec<&'a SeedEvidence> {
    let mut first: BTreeMap<&str, u64> = BTreeMap::new();
    let mut out = Vec::new();
    for s in seeds.iter().filter(|s| s.usable().is_some()) {
        if s.model_id.is_empty() {
            out.push(s);
            continue;
        }
        match first.get(s.model_id.as_str()) {
            Some(&earlier) => notes.push(format!(
                "seeds {earlier} and {} of {side} gave the same model: the program ignored its \
                 seed, so they count as one",
                s.seed
            )),
            None => {
                first.insert(s.model_id.as_str(), s.seed);
                out.push(s);
            }
        }
    }
    out
}

/// Mismatches between the sides as a whole: suite, tenant, comparability.
fn side_mismatches(
    cp: &[&Scorecard],
    ch: &[&Scorecard],
    declared: &BTreeSet<String>,
    config: bool,
) -> Vec<Mismatch> {
    let mut out: Vec<Mismatch> = Vec::new();
    let (Some(&rc), Some(&rh)) = (cp.first(), ch.first()) else {
        return out;
    };
    let push = |out: &mut Vec<Mismatch>, m: Mismatch| {
        if !out.iter().any(|o| o.key == m.key) {
            out.push(m);
        }
    };
    type Field = fn(&Scorecard) -> &str;
    let fields: [(&str, Field); 2] = [
        ("suite_hash", |s| s.suite_hash.as_str()),
        ("tenant", |s| s.tenant.as_str()),
    ];
    for (name, get) in fields {
        for c in cp {
            if get(c) != get(rh) {
                push(
                    &mut out,
                    Mismatch::new(name)
                        .with_champion(Some(get(c).to_string()))
                        .with_challenger(Some(get(rh).to_string())),
                );
            }
        }
        for h in ch {
            if get(h) != get(rc) {
                push(
                    &mut out,
                    Mismatch::new(name)
                        .with_champion(Some(get(rc).to_string()))
                        .with_challenger(Some(get(h).to_string())),
                );
            }
        }
    }
    let digests = |cards: &[&Scorecard]| {
        cards
            .iter()
            .map(|c| &c.comparability)
            .collect::<BTreeSet<_>>()
            .len()
    };
    if config {
        let (nc, nh) = (digests(cp), digests(ch));
        if nc > 1 || nh > 1 {
            push(
                &mut out,
                Mismatch::new("mixed_comparability")
                    .with_champion((nc > 1).then(|| format!("{nc} digests")))
                    .with_challenger((nh > 1).then(|| format!("{nh} digests"))),
            );
        }
    }
    let against: Vec<&Scorecard> = if config { vec![rh] } else { ch.to_vec() };
    for h in &against {
        for key in declared {
            let (a, b) = (rc.comparability.get(key), h.comparability.get(key));
            if a.is_none() || a != b {
                push(
                    &mut out,
                    Mismatch::new(key.clone())
                        .with_champion(a.cloned())
                        .with_challenger(b.cloned()),
                );
            }
        }
        for (key, a) in &rc.comparability {
            if let Some(b) = h.comparability.get(key)
                && a != b
            {
                push(
                    &mut out,
                    Mismatch::new(key.clone())
                        .with_champion(Some(a.clone()))
                        .with_challenger(Some(b.clone())),
                );
            }
        }
    }
    if config && out.is_empty() && rc.comparability != rh.comparability {
        // One side has a key the other lacks: two digests.
        let key = rc
            .comparability
            .keys()
            .chain(rh.comparability.keys())
            .find(|k| rc.comparability.get(*k) != rh.comparability.get(*k));
        if let Some(key) = key {
            push(
                &mut out,
                Mismatch::new("mixed_comparability")
                    .with_champion(rc.comparability.get(key).map(|v| format!("{key}={v}")))
                    .with_challenger(rh.comparability.get(key).map(|v| format!("{key}={v}"))),
            );
        }
    }
    out
}

/// A decisive metric that is missing or not finite on a scorecard in use.
fn presence(policy: &MetricPolicy, cp: &[&Scorecard], ch: &[&Scorecard]) -> Option<Mismatch> {
    let key = policy.scorecard_key();
    let (rc, rh) = (cp.first()?, ch.first()?);
    let bad_cp = cp.iter().find(|c| value(c, key).is_none());
    let bad_ch = ch.iter().find(|c| value(c, key).is_none());
    let (c, h) = match (bad_cp, bad_ch) {
        (None, None) => return None,
        (c, h) => (c.unwrap_or(rc), h.unwrap_or(rh)),
    };
    let (sc, sh) = (c.metrics.get(key), h.metrics.get(key));
    let non_finite = [sc, sh].into_iter().flatten().any(|m| {
        matches!(m.status, ScoreStatus::NonFinite { .. })
            || (m.status == ScoreStatus::Measured && m.value.is_some_and(|v| !v.is_finite()))
    });
    let kind = if non_finite { "non_finite" } else { "missing" };
    Some(
        Mismatch::new(format!("{kind}:{}", policy.metric))
            .with_champion(Some(describe(sc)))
            .with_challenger(Some(describe(sh))),
    )
}

fn describe(m: Option<&MetricScore>) -> String {
    let Some(m) = m else {
        return "absent".into();
    };
    match &m.status {
        ScoreStatus::Measured => match m.value {
            Some(v) if v.is_finite() => "measured".into(),
            _ => "no value".into(),
        },
        ScoreStatus::Missing => "missing".into(),
        ScoreStatus::NonFinite { token } => token.clone(),
        ScoreStatus::Skipped { reason } => format!("skipped: {reason}"),
        _ => "unknown status".into(),
    }
}

/// How `policy`'s items pair between the champion's and one arm seed's.
fn pairing(policy: &MetricPolicy, champion: &SeedEvidence, seed: &SeedEvidence) -> Pairing {
    let key = policy.scorecard_key();
    let (Some(cc), Some(hc)) = (champion.usable(), seed.usable()) else {
        return Pairing::NoItems;
    };
    let (Some(cm), Some(hm)) = (cc.metrics.get(key), hc.metrics.get(key)) else {
        return Pairing::NoItems;
    };
    let pairs = |a: Aggregate| matches!(a, Aggregate::Mean | Aggregate::WeightedMean);
    if !pairs(cm.aggregate) || !pairs(hm.aggregate) {
        return Pairing::NoItems;
    }
    if cm.aggregate != hm.aggregate {
        return Pairing::Mismatch(
            Mismatch::new(format!("aggregate:{}", policy.metric))
                .with_champion(Some(aggregate_name(cm.aggregate).into()))
                .with_challenger(Some(aggregate_name(hm.aggregate).into())),
        );
    }
    let (Some(cr), Some(hr)) = (&cm.items, &hm.items) else {
        return Pairing::NoItems;
    };
    if cr.ids_sha256 != hr.ids_sha256 {
        return Pairing::Mismatch(
            Mismatch::new("ids_sha256")
                .with_champion(Some(cr.ids_sha256.clone()))
                .with_challenger(Some(hr.ids_sha256.clone())),
        );
    }
    let (Some(ct), Some(ht)) = (champion.items.get(key), seed.items.get(key)) else {
        return Pairing::NoItems;
    };
    match pair(ct, ht, key, policy.direction, cm.aggregate) {
        Ok(units) => Pairing::Units(units),
        Err(m) => Pairing::Mismatch(m),
    }
}

fn aggregate_name(a: Aggregate) -> &'static str {
    match a {
        Aggregate::Mean => "mean",
        Aggregate::WeightedMean => "weighted_mean",
        Aggregate::Opaque => "opaque",
        _ => "unknown",
    }
}

/// A measured, finite value.
fn value(card: &Scorecard, key: &str) -> Option<f64> {
    let m = card.metrics.get(key)?;
    match (&m.status, m.value) {
        (ScoreStatus::Measured, Some(v)) if v.is_finite() => Some(v),
        _ => None,
    }
}

fn seed_values(seeds: &[&SeedEvidence], key: &str) -> Option<Vec<f64>> {
    seeds.iter().map(|s| value(s.usable()?, key)).collect()
}

fn mean(x: &[f64]) -> Option<f64> {
    if x.is_empty() {
        return None;
    }
    let mut s = 0.0;
    for v in x {
        s += v;
    }
    Some(s / x.len() as f64)
}

/// The standard deviation over seeds, each side about its own mean.
fn pooled_sd(a: &[f64], b: &[f64]) -> Option<f64> {
    let df = (a.len() + b.len()).checked_sub(2).filter(|&d| d > 0)?;
    let mut ss = 0.0;
    for side in [a, b] {
        let m = mean(side)?;
        for x in side {
            ss += (x - m) * (x - m);
        }
    }
    Some(sqrt(ss / df as f64))
}

/// The number of items every scorecard's value is over, when they agree.
fn common_n<'a>(cards: impl Iterator<Item = &'a Scorecard>, key: &str) -> Option<u64> {
    let mut n = None;
    for card in cards {
        let this = card.metrics.get(key)?.n;
        match n {
            None => n = Some(this),
            Some(prev) if prev == this => {}
            Some(_) => return None,
        }
    }
    n
}

fn orientation(direction: Direction) -> f64 {
    match direction {
        Direction::Maximize => 1.0,
        Direction::Minimize => -1.0,
    }
}

fn not_tested(reason: &str) -> Method {
    Method::NotTested {
        reason: reason.to_string(),
    }
}

fn verdict(policy: &MetricPolicy, method: Method, outcome: MetricOutcome) -> MetricVerdict {
    MetricVerdict::new(
        policy.metric.clone(),
        policy.role,
        policy.direction,
        method,
        outcome,
    )
    .with_min_effect(policy.min_effect)
    .with_unit(policy.unit.clone())
}

fn word(outcome: &MetricOutcome) -> &'static str {
    match outcome {
        MetricOutcome::Win => "win",
        MetricOutcome::Loss => "loss",
        MetricOutcome::Trivial => "trivial",
        MetricOutcome::Tie => "tie",
        MetricOutcome::Pass => "pass",
        MetricOutcome::Fail => "fail",
        MetricOutcome::Indeterminate => "indeterminate",
        MetricOutcome::Reported => "reported",
        MetricOutcome::NotComparable { .. } => "not comparable",
        _ => "unknown",
    }
}

/// Under `each_seed`, every seed's checkpoint must win: a metric wins when it
/// wins on every seed, loses or fails when it does on any, and shows the
/// largest p-value of the claims every seed must make. Seed 0's values stay.
fn combine_seeds(per_seed: Vec<Vec<Tested>>) -> Vec<Tested> {
    let mut seeds = per_seed.into_iter();
    let Some(mut first) = seeds.next() else {
        return Vec::new();
    };
    let rest: Vec<Vec<Tested>> = seeds.collect();
    if rest.is_empty() {
        return first;
    }
    for (j, t) in first.iter_mut().enumerate() {
        let all: Vec<&Tested> = std::iter::once(&*t)
            .chain(rest.iter().map(|r| &r[j]))
            .collect();
        let decisive = matches!(t.verdict.role, MetricRole::Target | MetricRole::Guardrail);
        if !decisive {
            continue;
        }
        let outcomes: Vec<&MetricOutcome> = all.iter().map(|x| &x.verdict.outcome).collect();
        let every = |o: MetricOutcome| outcomes.iter().all(|x| **x == o);
        let any = |o: MetricOutcome| outcomes.iter().any(|x| **x == o);
        let combined = if every(MetricOutcome::Win) {
            MetricOutcome::Win
        } else if any(MetricOutcome::Loss) {
            MetricOutcome::Loss
        } else if any(MetricOutcome::Fail) {
            MetricOutcome::Fail
        } else if every(MetricOutcome::Pass) {
            MetricOutcome::Pass
        } else if every(MetricOutcome::Tie) {
            MetricOutcome::Tie
        } else if outcomes
            .iter()
            .all(|o| matches!(o, MetricOutcome::Tie | MetricOutcome::Trivial))
        {
            MetricOutcome::Trivial
        } else {
            MetricOutcome::Indeterminate
        };
        let max = |f: fn(&MetricVerdict) -> Option<f64>| {
            all.iter()
                .map(|x| f(&x.verdict))
                .try_fold(0.0f64, |m, p| p.map(|p| m.max(p)))
        };
        let min = |f: fn(&MetricVerdict) -> Option<f64>| {
            all.iter()
                .map(|x| f(&x.verdict))
                .try_fold(1.0f64, |m, p| p.map(|p| m.min(p)))
        };
        let p_better_raw = max(|v| v.p_better_raw);
        let p_better_adj = max(|v| v.p_better_adj);
        let p_noninferior = max(|v| v.p_noninferior);
        let p_worse_adj = min(|v| v.p_worse_adj);
        let ran = all.iter().all(|x| x.ran);
        let scale = all
            .iter()
            .map(|x| x.scale)
            .try_fold((0.0f64, 0.0f64), |(s, i), x| {
                x.map(|(sd, per)| (s.max(sd), i.max(per)))
            });
        t.verdict.outcome = combined;
        t.verdict.p_better_raw = p_better_raw;
        t.verdict.p_better_adj = p_better_adj;
        t.verdict.p_noninferior = p_noninferior;
        t.verdict.p_worse_adj = p_worse_adj;
        t.ran = ran;
        t.scale = scale;
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holm_levels_follow_the_rule() {
        assert_eq!(first_step_level(0.05, 5, TargetRule::Any), 0.01);
        assert_eq!(first_step_level(0.05, 5, TargetRule::All), 0.05);
    }

    #[test]
    fn the_pooled_sd_centres_each_side() {
        let sd = pooled_sd(&[0.0, 2.0], &[10.0, 12.0]).unwrap();
        // ss = 2 + 2, df = 2.
        assert!((sd - sqrt(2.0)).abs() < 1e-15);
        assert_eq!(pooled_sd(&[1.0], &[2.0]), None);
    }
}
