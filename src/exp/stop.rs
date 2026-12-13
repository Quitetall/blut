// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stops a trial that is behind the champion's curve.
//! Written by package EX-stop (docs/EXPERIMENTS.md §9, "EX-stop").
//!
//! - [`ReferenceCurve`] is the champion config's training curve: one series per
//!   train job of the champion's config (the champion arm's seeds, control arms
//!   and replicate arms), read from the lineage store with
//!   [`LineageDb::metric_series_node`].
//! - [`ChampionStop`] is a [`ControlPolicy`] the trial driver installs through
//!   `LaunchOptions.control`. It watches one metric of the trial's train nodes
//!   and returns [`Control::KillBranch`] when the trial is behind the curve by
//!   the experiment's [`StopRule`]. The only thing it writes is its
//!   [`DecisionCell`], which the driver reads to tell an early stop from any
//!   other prune.
//! - [`disabled_reason`] says why early stopping is off for a trial that asked
//!   for it (`TrialStarted.early_stop_disabled`).
//!
//! The policy never decides on a NaN: compose it under the `KillOnNaN` safety
//! net (`CompositePolicy::new(vec![KillOnNaN, stop])`, what the CLI's
//! `with_nan_safety` builds), which kills a diverged trainer first.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

use blut_types::cookbook::{NODE_GPU_STAGE, NODE_STAGE};
use blut_types::experiment::{
    ArgDelta, Direction, EarlyStopSpec, StopDecision, StopRule, TrialSpec,
};
use serde_json::{Map, Value};

use crate::error::Result;
use crate::framework::control::{Control, ControlPolicy, StepMetrics};
use crate::framework::lineage::step_coordinate;
use crate::hpo::median::{MedianStop, percentile};
use crate::hpo::scheduler::{EarlyStop, dotted_f64, dotted_u64};
use crate::lineage_db::LineageDb;

/// Step keys the lineage store uses as the x axis, in the order
/// `step_coordinate` reads them. Never metrics.
const COORDINATE_KEYS: [&str; 2] = ["step", "epoch"];

/// Stages whose process reports no `StageStep` until the built-in tracker
/// (EX-track-store) reads their output lines: the command stages and the
/// node stages of a script or cookbook node.
const STEPLESS_STAGES: [&str; 4] = ["command", "command_gpu", NODE_STAGE, NODE_GPU_STAGE];

/// `StageStep` kinds that are gauges, not training updates; the lineage fold
/// skips them, so they neither count nor move the coordinate here.
const GAUGE_KINDS: [&str; 2] = ["gpu_gauge", "gpu_starved"];

// ── the reference curve ─────────────────────────────────────────────

/// One champion seed's curve: its points by budget, and how often it reports.
#[derive(Debug, Clone, PartialEq)]
struct SeedCurve {
    /// Ascending budget, one value per budget.
    points: Vec<(u64, f64)>,
    /// The median gap between consecutive budgets; 0 for a single point.
    interval: u64,
}

impl SeedCurve {
    fn new(series: impl IntoIterator<Item = (i64, f64)>) -> Option<Self> {
        let mut by_budget: BTreeMap<u64, f64> = BTreeMap::new();
        for (x, v) in series {
            if x >= 0 && v.is_finite() {
                by_budget.insert(x as u64, v);
            }
        }
        if by_budget.is_empty() {
            return None;
        }
        let points: Vec<(u64, f64)> = by_budget.into_iter().collect();
        let mut gaps: Vec<u64> = points.windows(2).map(|w| w[1].0 - w[0].0).collect();
        gaps.sort_unstable();
        let interval = if gaps.is_empty() {
            0
        } else {
            gaps[(gaps.len() - 1) / 2]
        };
        Some(Self { points, interval })
    }

    /// The value of the last point at or before `b`, when that point is no
    /// more than one reporting interval behind `b`.
    fn at(&self, b: u64) -> Option<f64> {
        let idx = self.points.partition_point(|&(x, _)| x <= b);
        let (x, v) = *self.points.get(idx.checked_sub(1)?)?;
        (b - x <= self.interval).then_some(v)
    }
}

/// The champion config's training curve of one metric: at budget `b`, each
/// seed's value is its last point at or before `b`. A seed whose last such
/// point is more than one reporting interval (the median gap between its
/// points) behind `b`, or that has no point yet, has no value there.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReferenceCurve {
    seeds: Vec<SeedCurve>,
}

impl ReferenceCurve {
    /// A curve of one series per champion seed, as `(budget, value)` points.
    /// Negative budgets (a final value) and non-finite values are dropped; a
    /// series left empty is no seed.
    pub fn from_series<S>(series: impl IntoIterator<Item = S>) -> Self
    where
        S: IntoIterator<Item = (i64, f64)>,
    {
        Self {
            seeds: series.into_iter().filter_map(SeedCurve::new).collect(),
        }
    }

    /// The curve of `metric` over the train nodes `jobs` (job id, node index)
    /// of the champion's config, by `budget_key`.
    ///
    /// The lineage store keeps a step on its `step`, else `epoch`, else
    /// counted axis. For a `budget_key` that is neither, the budget of each
    /// point is the value of `budget_key` (a metric in the store) at the same
    /// step; a node that never reports `budget_key` keeps the store's axis.
    pub fn from_jobs<J: AsRef<str>>(
        db: &LineageDb,
        jobs: &[(J, u32)],
        metric: &str,
        budget_key: &str,
    ) -> Result<Self> {
        let mut series = Vec::with_capacity(jobs.len());
        for (job, node) in jobs {
            let job = job.as_ref();
            let node = i64::from(*node);
            let points = db.metric_series_node(job, node, metric)?;
            if COORDINATE_KEYS.contains(&budget_key) {
                series.push(points);
                continue;
            }
            let budgets: BTreeMap<i64, f64> = db
                .metric_series_node(job, node, budget_key)?
                .into_iter()
                .collect();
            if budgets.is_empty() {
                series.push(points);
                continue;
            }
            series.push(
                points
                    .into_iter()
                    .filter_map(|(step, v)| {
                        let b = *budgets.get(&step)?;
                        (b.is_finite() && b >= 0.0).then_some((b as i64, v))
                    })
                    .collect(),
            );
        }
        Ok(Self::from_series(series))
    }

    /// Seeds with at least one point.
    pub fn seeds(&self) -> usize {
        self.seeds.len()
    }

    /// No seed has a point.
    pub fn is_empty(&self) -> bool {
        self.seeds.is_empty()
    }

    /// The seeds' values at budget `b`, in seed order, leaving out seeds with
    /// no value there.
    pub fn at(&self, b: u64) -> Vec<f64> {
        self.seeds.iter().filter_map(|s| s.at(b)).collect()
    }
}

// ── the decision cell ───────────────────────────────────────────────

/// Where a [`ChampionStop`] records why it stopped the trial. Clones share one
/// cell; it is set at most once, by the first stop.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct DecisionCell(Arc<OnceLock<StopDecision>>);

impl DecisionCell {
    /// An empty cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// The decision, once the policy stopped the trial.
    pub fn get(&self) -> Option<StopDecision> {
        self.0.get().cloned()
    }

    fn set(&self, decision: StopDecision) {
        let _ = self.0.set(decision);
    }
}

// ── the policy ──────────────────────────────────────────────────────

/// What the policy remembers about one train node.
#[derive(Debug, Default)]
struct NodeState {
    /// The lineage fold's counter, for updates with no coordinate.
    counter: i64,
    /// Margin: deficits in a row.
    streak: u32,
    /// Asha: the index of the first rung not yet judged.
    next_rung: usize,
    /// It was stopped.
    stopped: bool,
}

/// Stops a trial's train node when it is behind the champion's curve.
///
/// On each `StageStep` of a train node it reads the budget (`budget_key` with
/// `hpo::scheduler::dotted_u64`, else the lineage store's step coordinate) and
/// the metric, and decides nothing before `grace`, on a non-finite or missing
/// value, or where the [`ReferenceCurve`] has no value. "Worse" follows the
/// metric's [`Direction`]. Rules:
///
/// - **Margin**: worse than every champion seed at the budget by more than
///   `margin`, `patience` observations in a row (a patience of 0 counts as 1).
///   An observation with no reference neither extends nor breaks the run.
/// - **Percentile**: worse than percentile `p` of the champion seeds at the
///   budget (`hpo::median::MedianStop`). Needs three seeds with a value there.
/// - **Asha**: rungs at `min · eta^k` up to `max`. The first observation at or
///   past an unjudged rung judges it, and every rung up to that budget: the
///   trial continues when it is in the top `1/eta` of the champion seeds
///   there. `StageStep` is lossy, so a rung need not be hit exactly; an
///   observation with no reference leaves the rung for the next.
///
/// When the budget key is `epoch` and an update also carries `step`, the
/// lineage store's axis is `step`, so that update is never judged.
#[non_exhaustive]
pub struct ChampionStop {
    spec: EarlyStopSpec,
    direction: Direction,
    curve: ReferenceCurve,
    train_nodes: BTreeSet<u32>,
    rungs: Vec<u64>,
    state: Mutex<BTreeMap<u32, NodeState>>,
    cell: DecisionCell,
}

impl std::fmt::Debug for ChampionStop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChampionStop")
            .field("metric", &self.spec.metric)
            .field("rule", &self.spec.rule)
            .field("train_nodes", &self.train_nodes)
            .field("seeds", &self.curve.seeds())
            .finish()
    }
}

impl ChampionStop {
    /// Stop the train nodes `train_nodes` (topological indices) by `spec`,
    /// where `direction` says which way `spec.metric` is better.
    pub fn new(
        spec: &EarlyStopSpec,
        direction: Direction,
        curve: ReferenceCurve,
        train_nodes: impl IntoIterator<Item = u32>,
    ) -> Self {
        let rungs = match spec.rule {
            StopRule::Asha { min, max, eta } => asha_rungs(min, max, eta),
            _ => Vec::new(),
        };
        Self {
            spec: spec.clone(),
            direction,
            curve,
            train_nodes: train_nodes.into_iter().collect(),
            rungs,
            state: Mutex::new(BTreeMap::new()),
            cell: DecisionCell::new(),
        }
    }

    /// The cell the policy writes its decision to. Take a clone before
    /// handing the policy to the launch.
    pub fn decision_cell(&self) -> DecisionCell {
        self.cell.clone()
    }

    /// Higher is better after this.
    fn orient(&self, x: f64) -> f64 {
        match self.direction {
            Direction::Maximize => x,
            Direction::Minimize => -x,
        }
    }

    /// The budget of `update`, or `None` when it is on another axis than the
    /// reference curve.
    fn budget(&self, update: &Value, obj: &Map<String, Value>, counter: &mut i64) -> Option<u64> {
        let key = self.spec.budget_key.as_str();
        let coordinate = step_coordinate(obj, counter);
        if key == "epoch" && obj.get("step").and_then(Value::as_i64).is_some() {
            return None;
        }
        Some(dotted_u64(update, key).unwrap_or(coordinate.max(0) as u64))
    }

    /// The decision for `score` at budget `b`: `Some((reference, rule))` to stop.
    fn judge(&self, node: &mut NodeState, b: u64, score: f64) -> Option<(f64, &'static str)> {
        let refs: Vec<f64> = self
            .curve
            .at(b)
            .into_iter()
            .map(|x| self.orient(x))
            .collect();
        let s = self.orient(score);
        match self.spec.rule {
            StopRule::Margin { margin, patience } => {
                let worst = refs.iter().copied().reduce(f64::min)?;
                if s < worst - margin {
                    node.streak += 1;
                } else {
                    node.streak = 0;
                }
                (node.streak >= patience.max(1)).then_some((self.orient(worst), "margin"))
            }
            StopRule::Percentile { p } => {
                let median = MedianStop {
                    percentile: p,
                    min_peers: 3,
                };
                if refs.len() < 3 {
                    return None;
                }
                median
                    .should_stop(b, s, &refs)
                    .then(|| (self.orient(percentile(&refs, p)), "percentile"))
            }
            StopRule::Asha { eta, .. } => {
                let rung = *self.rungs.get(node.next_rung)?;
                if rung > b || refs.is_empty() {
                    return None;
                }
                node.next_rung = self.rungs.partition_point(|&r| r <= b);
                let keep = 1.0 / f64::from(eta.max(2));
                let cut = percentile(&refs, 100.0 * (1.0 - keep));
                (s < cut).then_some((self.orient(cut), "asha"))
            }
            // A rule this build does not know never stops anything.
            _ => None,
        }
    }
}

impl ControlPolicy for ChampionStop {
    fn on_step(&self, metrics: &StepMetrics) -> Control {
        if !self.train_nodes.contains(&metrics.node_idx) {
            return Control::Continue;
        }
        let Some(obj) = metrics.update.as_object() else {
            return Control::Continue;
        };
        if obj
            .get("kind")
            .and_then(Value::as_str)
            .is_some_and(|k| GAUGE_KINDS.contains(&k))
        {
            return Control::Continue;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let node = state.entry(metrics.node_idx).or_default();
        if node.stopped {
            return Control::KillBranch;
        }
        let Some(b) = self.budget(metrics.update, obj, &mut node.counter) else {
            return Control::Continue;
        };
        let Some(score) = dotted_f64(metrics.update, &self.spec.metric).filter(|x| x.is_finite())
        else {
            return Control::Continue;
        };
        if b < self.spec.grace {
            return Control::Continue;
        }
        let Some((reference, rule)) = self.judge(node, b, score) else {
            return Control::Continue;
        };
        node.stopped = true;
        self.cell.set(StopDecision::new(
            self.spec.metric.clone(),
            i64::try_from(b).unwrap_or(i64::MAX),
            score,
            reference,
            rule,
        ));
        Control::KillBranch
    }
}

/// The budgets `min · eta^k` that are at most `max`. A `min` of 0 is 1 and an
/// `eta` below 2 is 2.
fn asha_rungs(min: u64, max: u64, eta: u32) -> Vec<u64> {
    let eta = u64::from(eta.max(2));
    let mut rungs = Vec::new();
    let mut r = min.max(1);
    while r <= max {
        rungs.push(r);
        match r.checked_mul(eta) {
            Some(next) => r = next,
            None => break,
        }
    }
    rungs
}

// ── when it is off ──────────────────────────────────────────────────

/// Why early stopping is off for `spec`, which asked for it; `None` when it
/// may run, or when `spec` asked for none. `arm_overrides` are the arm's
/// deltas from its parent ([`ResolvedArm::deltas`]); `curve` is the
/// champion's reference curve, `None` when there is no champion.
///
/// It is off when:
/// - the champion has no curve of the metric;
/// - the arm changes an `invariant_keys` path (or a path above or below one);
/// - the model stage reports no `StageStep` (a command or node trainer, until
///   the built-in tracker reads their output lines).
///
/// [`ResolvedArm::deltas`]: blut_types::experiment::ResolvedArm::deltas
pub fn disabled_reason(
    spec: &TrialSpec,
    arm_overrides: &[ArgDelta],
    curve: Option<&ReferenceCurve>,
) -> Option<String> {
    let early = spec.early_stop.as_ref()?;
    if curve.is_none_or(ReferenceCurve::is_empty) {
        return Some(format!(
            "the champion has no `{}` curve to compare with",
            early.metric
        ));
    }
    for key in &early.invariant_keys {
        if let Some(delta) = arm_overrides.iter().find(|d| same_or_nested(&d.path, key)) {
            return Some(format!(
                "the arm changes `{}`, under the invariant key `{key}`",
                delta.path
            ));
        }
    }
    if STEPLESS_STAGES.contains(&spec.model_stage.as_str()) {
        return Some(format!(
            "the model stage `{}` reports no training steps",
            spec.model_stage
        ));
    }
    None
}

/// `a` and `b` are the same dotted path, or one is under the other.
fn same_or_nested(a: &str, b: &str) -> bool {
    let under = |long: &str, short: &str| {
        long.strip_prefix(short)
            .is_some_and(|rest| rest.starts_with('.'))
    };
    a == b || under(a, b) || under(b, a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rungs_grow_by_eta_and_stop_at_max() {
        assert_eq!(asha_rungs(1, 30, 3), vec![1, 3, 9, 27]);
        assert_eq!(asha_rungs(0, 4, 1), vec![1, 2, 4]);
        assert_eq!(asha_rungs(5, 4, 3), Vec::<u64>::new());
        assert_eq!(asha_rungs(u64::MAX, u64::MAX, 2), vec![u64::MAX]);
    }

    #[test]
    fn nested_paths_match_only_on_a_dot() {
        assert!(same_or_nested("optim.lr", "optim.lr"));
        assert!(same_or_nested("optim.lr", "optim"));
        assert!(same_or_nested("optim", "optim.lr"));
        assert!(!same_or_nested("optimizer", "optim"));
    }

    #[test]
    fn seed_interval_is_the_median_gap() {
        let s = SeedCurve::new([(0, 1.0), (10, 2.0), (20, 3.0), (60, 4.0)]).unwrap();
        assert_eq!(s.interval, 10);
        assert_eq!(s.at(25), Some(3.0));
        assert_eq!(s.at(31), None, "a hole wider than the interval");
        assert_eq!(s.at(60), Some(4.0));
    }
}
