// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads experiments, boards and curves for every front end.
//!
//! One reader, and one cell formatter in [`super::render`]: the CLI, the TUI,
//! the web pages and the SDK show what these functions return (the P145
//! pattern of the queue view). Every source is read only:
//!
//! - `exp-ledger.jsonl` ([`ExpLedger`]);
//! - the host queue ([`crate::queue::snapshot_with`] without history
//!   ingest), joined to trials by `TrialStarted.job_id`, and only when a
//!   trial has a job the ledger has not seen end;
//! - `lineage.db` ([`LineageDb::open_read_only_at`], `metric_series_node`),
//!   and a live job's `status.jsonl` ([`fold_metrics_at`]);
//! - `registry.db` ([`crate::model_registry::open_read_only`],
//!   [`crate::model_registry::resolve_pointer`]);
//! - a train job's `trial.json` and `plan.json`, for its train node.
//!
//! Nothing here reads `experiment.toml`, recomputes a statistic, creates a
//! file or reconciles a record. A value that is not known is `None`.
//!
//! Each function takes the [`Sources`] and [`ViewOptions`]. An experiment the
//! options hide (another tenant, or a restricted one in an export) reads as
//! absent: `Ok(None)`.
//!
//! Each view has an export form (`*_export`), which takes the export
//! boundary ([`ExportBoundary`], docs/EXPORT_BOUNDARY.md) and leaves out of
//! the experiment, before anything is drawn from it, a trial any of whose
//! jobs the boundary withholds (with its refusals and scorecards), a
//! scorecard whose checkpoint, eval job or training run it withholds, a
//! verdict whose champion it withholds or that is drawn from a scorecard or
//! a trial left out, and a preflight whose job it withholds (with the
//! refusals drawn from it). So no row, state, count or sum of an export
//! counts them. A scorecard diff shows no scorecard left out.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use blut_types::admission::{HoldKind, HoldReason};
use blut_types::experiment::view::{
    ArmRow, ArmStatus, BudgetView, ChampionChangeRow, ChampionView, CurvePoint, CurveSeries,
    CurveSet, CurveSide, CurveSource, DiffRow, ExpBoard, ExpList, ExpSummary, HeadlineMetric,
    PolicyRow, ScorecardDiff, TrackerLink, TrialRow, TrialState, VerdictBrief, VerdictEntry,
    VerdictHistory,
};
use blut_types::experiment::{
    ApprovalState, ArmCreated, ArmDisposition, ArmState, CHAMPION_ALIAS, ChampionChanged,
    ChangeCause, Decision, ExpRecord, ExperimentDeclared, Mismatch, PreflightRecorded, Scorecard,
    ScorecardRecorded, ScoredSubject, StateChange, TrackerLinked, TrialEnded, TrialOutcome,
    TrialQueued, TrialRefusal, TrialRefused, TrialRole, TrialStarted, VerdictRecorded, arm_alias,
    headline, parse_trial_id,
};
use blut_types::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode, QueueSnapshot};
use rusqlite::OptionalExtension as _;

use crate::error::{Result, TrainError};
use crate::exp::ledger::{ExpLedger, ExpLedgerRead};
use crate::export::{ExportBoundary, Subject};
use crate::framework::lineage::fold_metrics_at;
use crate::lineage_db::LineageDb;
use crate::queue::SnapshotOptions;
use crate::tenant::Tenant;

/// The most points a curve keeps; longer ones are downsampled ([`downsample`]).
pub const CURVE_POINTS: usize = 500;

/// The rule of the fair-share cap's hold (`HoldKind::Queue`).
const FAIR_CAP_RULE: &str = "fair.cap";

/// Where the views read.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// `exp-ledger.jsonl`.
    pub exp_ledger: PathBuf,
    /// `lineage.db`.
    pub lineage_db: PathBuf,
    /// `registry.db`.
    pub registry_db: PathBuf,
    /// The jobs directory, for `trial.json`, `plan.json` and `status.jsonl`.
    /// The host queue is always this host's ([`crate::paths::jobs_dir`]).
    pub jobs_dir: PathBuf,
}

impl Sources {
    /// These four paths.
    pub fn new(
        exp_ledger: impl Into<PathBuf>,
        lineage_db: impl Into<PathBuf>,
        registry_db: impl Into<PathBuf>,
        jobs_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            exp_ledger: exp_ledger.into(),
            lineage_db: lineage_db.into(),
            registry_db: registry_db.into(),
            jobs_dir: jobs_dir.into(),
        }
    }

    /// Where this host keeps them: [`crate::paths::exp_ledger_path`],
    /// `lineage.db` in [`crate::paths::data_dir`],
    /// [`crate::registry_db::registry_db_path`] and
    /// [`crate::paths::jobs_dir`].
    pub fn from_env() -> Result<Self> {
        Ok(Self::new(
            crate::paths::exp_ledger_path()?,
            crate::paths::data_dir()?.join("lineage.db"),
            crate::registry_db::registry_db_path()?,
            crate::paths::jobs_dir()?,
        ))
    }
}

/// What the views show.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ViewOptions {
    /// Only the experiments of this tenant.
    pub for_tenant: Option<String>,
    /// The result leaves the machine: an experiment whose tenant is
    /// restricted, or cannot be parsed, reads as absent (fail closed,
    /// [`crate::run_ledger::exportable`]).
    pub export: bool,
    /// The time elapsed times are measured to (Unix ms). `None`: now.
    pub at_unix_ms: Option<u64>,
    /// Do not read the host queue: a trial whose job runs shows `unknown`.
    pub without_queue: bool,
    /// Also show the trials of an arm's earlier revisions.
    pub all_revisions: bool,
}

impl ViewOptions {
    /// Every tenant, now, with the queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// For a result that leaves the machine (the web pages).
    pub fn export() -> Self {
        Self {
            export: true,
            ..Self::default()
        }
    }

    /// Only the experiments of `tenant`.
    pub fn for_tenant(mut self, tenant: impl Into<String>) -> Self {
        self.for_tenant = Some(tenant.into());
        self
    }

    /// Measure elapsed times to `at_unix_ms` instead of now.
    pub fn at_unix_ms(mut self, at_unix_ms: u64) -> Self {
        self.at_unix_ms = Some(at_unix_ms);
        self
    }

    /// Do not read the host queue.
    pub fn without_queue(mut self) -> Self {
        self.without_queue = true;
        self
    }

    /// Also show the trials of earlier revisions.
    pub fn with_all_revisions(mut self, all_revisions: bool) -> Self {
        self.all_revisions = all_revisions;
        self
    }
}

// ── the public views ────────────────────────────────────────────────

/// Every experiment the options let the caller see, by tenant and name.
pub fn list(src: &Sources, opts: &ViewOptions) -> Result<ExpList> {
    list_in(src, opts, None)
}

/// [`list`] for an export: [`ViewOptions::export`] whatever `opts` says, each
/// experiment drawn only from what `boundary` lets it show (module docs).
pub fn list_export(
    src: &Sources,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<ExpList> {
    list_in(src, &exported(opts), Some(boundary))
}

fn list_in(
    src: &Sources,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<ExpList> {
    let read = read_ledger(src)?;
    let mut shown = Vec::new();
    let mut withheld = 0u32;
    for declared in declarations(&read) {
        match seen(&declared.tenant, opts) {
            Seen::Shown => shown.push(declared),
            Seen::Withheld => withheld += 1,
            Seen::Other => {}
        }
    }
    let ledger = fold_judged(&read, &shown, judge)?;
    let registry = Registry::open(&src.registry_db)?;
    let experiments = ledger
        .folds
        .iter()
        .map(|f| summary(f, &registry))
        .collect::<Result<Vec<_>>>()?;
    Ok(ExpList::new(experiments)
        .with_withheld_restricted(withheld)
        .with_ledger_malformed(read.malformed as u64)
        .with_ledger_unknown(read.unknown as u64))
}

/// The board of experiment `exp`: its champion, policy, budget, arms and
/// trials. `None` when there is no such experiment the options show.
pub fn board(src: &Sources, exp: &str, opts: &ViewOptions) -> Result<Option<ExpBoard>> {
    board_in(src, exp, opts, None)
}

/// [`board`] for an export, drawn only from what `boundary` lets it show
/// (module docs): a trial it withholds has no row, and no arm's state, the
/// budget or the count of live trials counts it.
pub fn board_export(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<ExpBoard>> {
    board_in(src, exp, &exported(opts), Some(boundary))
}

fn board_in(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<ExpBoard>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_judged(&read, &[declared], judge)?;
    let f = &ledger.folds[0];
    let now_ms = opts.at_unix_ms.unwrap_or_else(now_unix_ms);
    let (queue, queue_error) = if !opts.without_queue && f.has_unended_job() {
        match crate::queue::snapshot_with(
            SnapshotOptions::new()
                .without_history_ingest()
                .at_unix_ms(now_ms),
        ) {
            Ok(snap) => (Some(snap), None),
            Err(e) => (None, Some(e.to_string())),
        }
    } else {
        (None, None)
    };
    let registry = Registry::open(&src.registry_db)?;
    let ctx = Ctx {
        f,
        queue: queue.as_ref(),
        links: &ledger.links,
        opts,
    };
    let arms = f
        .arm_order
        .iter()
        .filter_map(|name| f.arms.get(name))
        .filter(|arm| !arm.revisions.is_empty())
        .map(|arm| arm_row(&ctx, arm, &registry))
        .collect::<Result<Vec<_>>>()?;
    let policy: Vec<PolicyRow> = declared
        .metrics
        .metrics
        .iter()
        .map(|m| {
            PolicyRow::new(&m.metric, m.role, m.direction)
                .with_min_effect(m.min_effect)
                .with_margin(m.margin)
                .with_unit(m.unit.clone())
        })
        .collect();
    Ok(Some(
        ExpBoard::new(now_ms, summary(f, &registry)?, budget(f))
            .with_policy(policy)
            .with_arms(arms)
            .with_queue_error(queue_error)
            .with_ledger_malformed(read.malformed as u64)
            .with_ledger_unknown(read.unknown as u64),
    ))
}

/// The training curves of `arm` beside the champion arm's: one series per
/// trial and metric, from the train node of each trial's train job. `metric`
/// picks one metric; else the experiment's `display_curves`; else every
/// metric the node reports. `None` when the experiment or the arm is absent.
pub fn curves(
    src: &Sources,
    exp: &str,
    arm: &str,
    metric: Option<&str>,
    opts: &ViewOptions,
) -> Result<Option<CurveSet>> {
    curves_in(src, exp, arm, metric, opts, None)
}

/// [`curves`] for an export: only the trials `boundary` lets it show
/// (module docs).
pub fn curves_export(
    src: &Sources,
    exp: &str,
    arm: &str,
    metric: Option<&str>,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<CurveSet>> {
    curves_in(src, exp, arm, metric, &exported(opts), Some(boundary))
}

fn curves_in(
    src: &Sources,
    exp: &str,
    arm: &str,
    metric: Option<&str>,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<CurveSet>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_judged(&read, &[declared], judge)?;
    let f = &ledger.folds[0];
    let Some(challenger) = f.live_arm(arm) else {
        return Ok(None);
    };
    let wanted: Option<Vec<String>> = match metric {
        Some(m) => Some(vec![m.to_string()]),
        None if !declared.display_curves.is_empty() => Some(declared.display_curves.clone()),
        None => None,
    };
    let champion_arm = f
        .moves
        .last()
        .and_then(|(_, c)| c.to.arm.clone())
        .filter(|name| name != arm);
    let lineage = LineageDb::open_read_only_at(&src.lineage_db)?;
    let mut sides = Vec::new();
    if let Some(champion) = champion_arm.as_deref().and_then(|name| f.live_arm(name)) {
        sides.push((champion, CurveSide::Champion));
    }
    sides.push((challenger, CurveSide::Challenger));
    let mut series = Vec::new();
    for (arm_fold, side) in sides {
        for t in f.trials_of(arm_fold, opts.all_revisions) {
            let Some((_, start)) = t
                .starts
                .iter()
                .rev()
                .find(|(_, s)| s.role == TrialRole::Train)
            else {
                continue;
            };
            let live = t.end_of(&start.job_id).is_none();
            let job_dir = src.jobs_dir.join(&start.job_id);
            let Some(node) = train_node(&job_dir, &declared.model_stage) else {
                continue;
            };
            let (source, by_metric) = job_curves(
                lineage.as_ref(),
                &job_dir,
                &start.job_id,
                node,
                live,
                &wanted,
            )?;
            for (name, points) in by_metric {
                let total = points.len() as u64;
                series.push(
                    CurveSeries::new(
                        arm_fold.name,
                        side,
                        &t.queued.trial_id,
                        t.queued.seed,
                        &start.job_id,
                        node,
                        name,
                        source,
                        downsample(&points, CURVE_POINTS),
                    )
                    .with_live(live)
                    .with_total_points(total),
                );
            }
        }
    }
    let metrics: BTreeSet<String> = series.iter().map(|s| s.metric.clone()).collect();
    let metrics = match wanted {
        Some(wanted) => wanted,
        None => metrics.into_iter().collect(),
    };
    Ok(Some(
        CurveSet::new(&declared.experiment, arm, metrics, series).with_champion_arm(champion_arm),
    ))
}

/// The scorecard of `arm`'s checkpoint that can be promoted (its first seed)
/// beside the champion's. `None` when the experiment or the arm is absent.
pub fn scorecard_diff(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
) -> Result<Option<ScorecardDiff>> {
    scorecard_diff_in(src, exp, arm, opts, None)
}

/// [`scorecard_diff`] for an export (module docs): a side whose scorecard
/// `boundary` withholds (its checkpoint, the eval job that measured it, or
/// the run that trained it) has no scorecard, no value and no row of its
/// own, and the two are not comparable. A withheld champion is still named
/// (the export's redaction shows it withheld, as the board does); a
/// withheld challenger, or a trial `boundary` withholds, is no challenger.
pub fn scorecard_diff_export(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<ScorecardDiff>> {
    scorecard_diff_in(src, exp, arm, &exported(opts), Some(boundary))
}

fn scorecard_diff_in(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<ScorecardDiff>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_judged(&read, &[declared], judge)?;
    let f = &ledger.folds[0];
    let Some(arm_fold) = f.live_arm(arm) else {
        return Ok(None);
    };
    // An export's fold holds no scorecard of a checkpoint the boundary
    // withholds: such a side finds none.
    let challenger = f
        .trials_of(arm_fold, false)
        .into_iter()
        .find(|t| t.queued.seed_index == 0)
        .and_then(|t| f.scored(t))
        .and_then(|id| f.scorecard(id).map(|card| (id, card)));
    let champion_model = f.moves.last().map(|(_, c)| c.to.model_id.as_str());
    let champion = champion_model.and_then(|model| {
        let of_model = |r: &&&ScorecardRecorded| r.scorecard.subject.model_id() == model;
        let same_suite = challenger.and_then(|(_, card)| {
            f.scorecards
                .iter()
                .rev()
                .filter(of_model)
                .find(|r| r.scorecard.suite_hash == card.suite_hash)
        });
        same_suite
            .or_else(|| f.scorecards.iter().rev().find(of_model))
            .map(|r| (r.scorecard_id.as_str(), &r.scorecard))
    });
    let mut mismatches = Vec::new();
    if let (Some((_, a)), Some((_, b))) = (champion, challenger) {
        if a.suite_hash != b.suite_hash {
            mismatches.push(
                Mismatch::new("suite_hash")
                    .with_champion(a.suite_hash.clone())
                    .with_challenger(b.suite_hash.clone()),
            );
        }
        let keys: BTreeSet<&String> = a
            .comparability
            .keys()
            .chain(b.comparability.keys())
            .collect();
        for key in keys {
            let (x, y) = (a.comparability.get(key), b.comparability.get(key));
            if x != y {
                mismatches.push(
                    Mismatch::new(key.as_str())
                        .with_champion(x.cloned())
                        .with_challenger(y.cloned()),
                );
            }
        }
    }
    let comparable = champion.is_some() && challenger.is_some() && mismatches.is_empty();
    let value = |side: Option<(&str, &Scorecard)>, key: &str| {
        side.and_then(|(_, card)| card.metrics.get(key))
            .and_then(|m| m.value)
    };
    let mut rows = Vec::new();
    let mut named = BTreeSet::new();
    for policy in &declared.metrics.metrics {
        let key = policy.scorecard_key();
        named.insert(key.to_string());
        rows.push(
            DiffRow::new(&policy.metric, value(champion, key), value(challenger, key))
                .with_role(policy.role)
                .with_direction(policy.direction)
                .with_unit(policy.unit.clone()),
        );
    }
    let others: BTreeSet<&String> = [champion, challenger]
        .into_iter()
        .flatten()
        .flat_map(|(_, card)| card.metrics.keys())
        .filter(|key| !named.contains(key.as_str()))
        .collect();
    for key in others {
        rows.push(DiffRow::new(
            key.as_str(),
            value(champion, key),
            value(challenger, key),
        ));
    }
    Ok(Some(
        ScorecardDiff::new(&declared.experiment, arm, comparable, rows)
            .with_champion_model(champion_model.map(str::to_string))
            .with_champion_scorecard(champion.map(|(id, _)| id.to_string()))
            .with_challenger_model(challenger.map(|(_, c)| c.subject.model_id().to_string()))
            .with_challenger_scorecard(challenger.map(|(id, _)| id.to_string()))
            .with_mismatches(mismatches),
    ))
}

/// Every verdict of experiment `exp` and every move of its model's
/// `@champion`, oldest first. `None` when there is no such experiment.
pub fn verdicts(src: &Sources, exp: &str, opts: &ViewOptions) -> Result<Option<VerdictHistory>> {
    verdicts_in(src, exp, opts, None)
}

/// [`verdicts`] for an export (module docs): no verdict whose champion
/// `boundary` withholds, that is computed from a scorecard it withholds, or
/// that names a seed of a trial it withholds. Every champion move stays,
/// naming no verdict left out; the export's redaction shows a checkpoint it
/// withholds as withheld.
pub fn verdicts_export(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<VerdictHistory>> {
    verdicts_in(src, exp, &exported(opts), Some(boundary))
}

fn verdicts_in(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<VerdictHistory>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_judged(&read, &[declared], judge)?;
    let f = &ledger.folds[0];
    let entries = f
        .verdicts
        .iter()
        .map(|&(pos, v)| {
            VerdictEntry::new(
                brief(f, pos, v),
                headline(&v.verdict),
                &v.verdict.champion_model_id,
                &v.by,
            )
        })
        .collect();
    let moves = f.moves.iter().map(|(_, c)| change_row(f, c)).collect();
    Ok(Some(VerdictHistory::new(
        &declared.experiment,
        entries,
        moves,
    )))
}

// ── the cells every front end shares ────────────────────────────────

/// The name a hold is shown by: `capacity`, `pool`, `paused`,
/// `presence.cpu|ram|gpu`, `fair.cap` or `dependency`. Any other hold, a
/// kind a later version adds among them, shows its full text.
pub fn hold_name(hold: &HoldReason) -> String {
    match hold.kind {
        HoldKind::Capacity => "capacity".to_string(),
        HoldKind::Pool => "pool".to_string(),
        HoldKind::Paused => "paused".to_string(),
        HoldKind::Dependency => "dependency".to_string(),
        HoldKind::Presence if hold.rule.starts_with("presence.") => hold.rule.clone(),
        HoldKind::Presence => "presence".to_string(),
        HoldKind::Queue if hold.rule == FAIR_CAP_RULE => FAIR_CAP_RULE.to_string(),
        _ => hold.to_string(),
    }
}

/// A live trial's state from its newest job in the host queue: the job's
/// state and the state of the node that runs or waits. A running eval job
/// scores the trial.
pub fn trial_state_from_queue(
    job: JobQueueState,
    node: Option<NodeQueueState>,
    role: TrialRole,
) -> TrialState {
    let working = if role == TrialRole::Train {
        TrialState::Running
    } else {
        TrialState::Scoring
    };
    match job {
        JobQueueState::Queued | JobQueueState::Running => match node {
            Some(NodeQueueState::Held) => TrialState::Held,
            Some(NodeQueueState::Paused) => TrialState::Paused,
            Some(NodeQueueState::Queued | NodeQueueState::Pending) => TrialState::Queued,
            Some(NodeQueueState::Running) => working,
            _ if job == JobQueueState::Running => working,
            _ => TrialState::Queued,
        },
        JobQueueState::Paused => TrialState::Paused,
        // Ended, and its TrialEnded not recorded yet: scoring comes next.
        JobQueueState::Done => TrialState::Scoring,
        JobQueueState::Failed => TrialState::Failed,
        JobQueueState::Cancelled => TrialState::Cancelled,
        _ => TrialState::Unknown,
    }
}

/// An ended trial's state from its newest job's outcome. `scored`: an eval
/// job after its newest train job recorded a scorecard.
pub fn trial_state_from_outcome(
    outcome: TrialOutcome,
    role: TrialRole,
    scored: bool,
) -> TrialState {
    if scored {
        return TrialState::Scored;
    }
    match outcome {
        TrialOutcome::Completed => match role {
            // The model is trained, or the champion rescored: the arm's own
            // eval comes next.
            TrialRole::Train | TrialRole::ChampionEval => TrialState::Scoring,
            // An eval that completed without a scorecard.
            TrialRole::Eval => TrialState::Failed,
            _ => TrialState::Unknown,
        },
        TrialOutcome::EarlyStopped
        | TrialOutcome::Preempted
        | TrialOutcome::BudgetExhausted
        | TrialOutcome::NotAdmitted => TrialState::Stopped,
        TrialOutcome::Diverged
        | TrialOutcome::Oom
        | TrialOutcome::Failed
        | TrialOutcome::Lost
        | TrialOutcome::TimedOut => TrialState::Failed,
        TrialOutcome::Cancelled => TrialState::Cancelled,
        TrialOutcome::Refused => TrialState::Refused,
        _ => TrialState::Unknown,
    }
}

/// At most `max_points` of `points`: the first and the last, and the lowest
/// and the highest of each bucket between them, in step order. So every
/// extremum stays. `max_points` below 4 counts as 4.
pub fn downsample(points: &[CurvePoint], max_points: usize) -> Vec<CurvePoint> {
    let max_points = max_points.max(4);
    let n = points.len();
    if n <= max_points {
        return points.to_vec();
    }
    let interior = &points[1..n - 1];
    let buckets = (max_points - 2) / 2;
    let mut keep = vec![0];
    for b in 0..buckets {
        let (lo, hi) = (
            b * interior.len() / buckets,
            (b + 1) * interior.len() / buckets,
        );
        let Some(first) = interior.get(lo).filter(|_| lo < hi) else {
            continue;
        };
        let (mut low, mut high) = ((lo, first.value), (lo, first.value));
        for (i, p) in interior.iter().enumerate().take(hi).skip(lo) {
            if p.value < low.1 {
                low = (i, p.value);
            }
            if p.value > high.1 {
                high = (i, p.value);
            }
        }
        // In step order; the interior starts at point 1.
        let (earlier, later) = (low.0.min(high.0), low.0.max(high.0));
        keep.push(earlier + 1);
        if later != earlier {
            keep.push(later + 1);
        }
    }
    keep.push(n - 1);
    keep.into_iter().map(|i| points[i]).collect()
}

// ── reading the ledger ──────────────────────────────────────────────

fn read_ledger(src: &Sources) -> Result<ExpLedgerRead> {
    ExpLedger::at(&src.exp_ledger).read()
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// The newest declaration of each (tenant, experiment), by tenant and name.
fn declarations(read: &ExpLedgerRead) -> Vec<&ExperimentDeclared> {
    let mut newest: BTreeMap<(&str, &str), &ExperimentDeclared> = BTreeMap::new();
    for record in &read.records {
        if let ExpRecord::ExperimentDeclared(d) = record {
            newest.insert((d.tenant.as_str(), d.experiment.as_str()), d);
        }
    }
    newest.into_values().collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    Shown,
    /// Left out of an export.
    Withheld,
    /// Another tenant than the one asked for.
    Other,
}

fn tenant_key(tenant: &str) -> String {
    Tenant::parse(tenant)
        .map(|t| t.to_string())
        .unwrap_or_else(|| tenant.trim().to_string())
}

fn seen(tenant: &str, opts: &ViewOptions) -> Seen {
    if let Some(want) = &opts.for_tenant
        && tenant_key(want) != tenant_key(tenant)
    {
        return Seen::Other;
    }
    if opts.export && !crate::run_ledger::exportable(tenant) {
        return Seen::Withheld;
    }
    Seen::Shown
}

/// The declaration of `exp` the options show. A name declared in several
/// shown tenants is an error that names them.
fn find<'a>(
    read: &'a ExpLedgerRead,
    exp: &str,
    opts: &ViewOptions,
) -> Result<Option<&'a ExperimentDeclared>> {
    let found: Vec<&ExperimentDeclared> = declarations(read)
        .into_iter()
        .filter(|d| d.experiment == exp && seen(&d.tenant, opts) == Seen::Shown)
        .collect();
    match found.as_slice() {
        [] => Ok(None),
        [one] => Ok(Some(one)),
        many => {
            let tenants: Vec<&str> = many.iter().map(|d| d.tenant.as_str()).collect();
            Err(TrainError::other(format!(
                "experiment '{exp}' exists in tenants {}; name one with --tenant",
                tenants.join(", ")
            )))
        }
    }
}

/// One experiment's records, in ledger order (`pos` is the record's place
/// in the ledger).
struct Fold<'a> {
    declared: &'a ExperimentDeclared,
    arm_order: Vec<&'a str>,
    arms: HashMap<&'a str, ArmFold<'a>>,
    trials: Vec<TrialFold<'a>>,
    scorecards: Vec<&'a ScorecardRecorded>,
    verdicts: Vec<(usize, &'a VerdictRecorded)>,
    /// The moves of the model's `@champion`, whichever experiment wrote them.
    moves: Vec<(usize, &'a ChampionChanged)>,
    refusals: Vec<(usize, &'a TrialRefused)>,
    paused: bool,
    /// The trial fold each trial id's records go to now.
    current: HashMap<&'a str, usize>,
    /// The scorecards an export leaves out ([`withhold`]).
    cards_out: BTreeSet<&'a str>,
    /// The verdicts an export leaves out ([`withhold`]).
    verdicts_out: BTreeSet<&'a str>,
    /// Of those, the scorecards and verdicts left out for a job they were
    /// drawn from, not only for a checkpoint ([`withheld_for_jobs`]).
    cards_job_out: BTreeSet<&'a str>,
    verdicts_job_out: BTreeSet<&'a str>,
}

#[derive(Default)]
struct ArmFold<'a> {
    name: &'a str,
    revisions: Vec<&'a ArmCreated>,
    disposition: Option<&'a ArmDisposition>,
    preflights: Vec<(usize, &'a PreflightRecorded)>,
}

/// One trial of one revision: its newest `TrialQueued` and what followed.
struct TrialFold<'a> {
    queued: &'a TrialQueued,
    queued_pos: usize,
    approved_pos: Option<usize>,
    starts: Vec<(usize, &'a TrialStarted)>,
    ends: Vec<(usize, &'a TrialEnded)>,
    /// Every refusal of this trial, oldest first.
    refusals: Vec<(usize, &'a TrialRefused)>,
}

/// Tracker links by (tenant, root run).
type Links<'a> = HashMap<(&'a str, &'a str), Vec<&'a TrackerLinked>>;

struct Folded<'a> {
    folds: Vec<Fold<'a>>,
    links: Links<'a>,
}

/// The records of each of `wanted`, in one pass over the ledger.
fn fold_experiments<'a>(read: &'a ExpLedgerRead, wanted: &[&'a ExperimentDeclared]) -> Folded<'a> {
    let mut folds: Vec<Fold<'a>> = wanted
        .iter()
        .map(|declared| Fold {
            declared,
            arm_order: Vec::new(),
            arms: HashMap::new(),
            trials: Vec::new(),
            scorecards: Vec::new(),
            verdicts: Vec::new(),
            moves: Vec::new(),
            refusals: Vec::new(),
            paused: false,
            current: HashMap::new(),
            cards_out: BTreeSet::new(),
            verdicts_out: BTreeSet::new(),
            cards_job_out: BTreeSet::new(),
            verdicts_job_out: BTreeSet::new(),
        })
        .collect();
    let by_exp: HashMap<(&str, &str), usize> = wanted
        .iter()
        .enumerate()
        .map(|(i, d)| ((d.tenant.as_str(), d.experiment.as_str()), i))
        .collect();
    let mut by_model: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    for (i, d) in wanted.iter().enumerate() {
        by_model
            .entry((d.tenant.as_str(), d.model.as_str()))
            .or_default()
            .push(i);
    }
    let mut links: Links<'a> = HashMap::new();
    for (pos, record) in read.records.iter().enumerate() {
        match record {
            ExpRecord::ChampionChanged(c) => {
                for &i in by_model
                    .get(&(c.tenant.as_str(), c.model.as_str()))
                    .into_iter()
                    .flatten()
                {
                    folds[i].moves.push((pos, c));
                }
            }
            ExpRecord::TrackerLinked(l) => {
                links
                    .entry((l.tenant.as_str(), l.root_run_uid.as_str()))
                    .or_default()
                    .push(l);
            }
            _ => {
                let key = record.experiment().map(|exp| (record.tenant(), exp));
                if let Some(&i) = key.and_then(|key| by_exp.get(&key)) {
                    folds[i].add(pos, record);
                }
            }
        }
    }
    Folded { folds, links }
}

/// `opts` for an export.
fn exported(opts: &ViewOptions) -> ViewOptions {
    let mut opts = opts.clone();
    opts.export = true;
    opts
}

/// [`fold_experiments`], then, for an export (`judge`), [`withhold`] from
/// each experiment what the boundary withholds.
fn fold_judged<'a>(
    read: &'a ExpLedgerRead,
    wanted: &[&'a ExperimentDeclared],
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Folded<'a>> {
    let mut ledger = fold_experiments(read, wanted);
    if let Some(boundary) = judge {
        for f in &mut ledger.folds {
            withhold(f, boundary)?;
        }
    }
    Ok(ledger)
}

/// Leave out of `f` what an export may not show, before anything is drawn
/// from it (docs/EXPORT_BOUNDARY.md), so no row, state, count or sum counts
/// it:
///
/// - a trial any of whose jobs the boundary withholds: its row would show
///   the job's phase, holds, host, times, outcome and score. A trial is one
///   revision's, judged by its own jobs: another revision's trial of the
///   same id is not it. Its refusals and the scorecards of the checkpoints
///   its jobs trained go with it;
/// - a scorecard the boundary withholds a part of: its checkpoint, the eval
///   job that measured it, or the run that trained a trial's checkpoint. A
///   trial it scored still reads as scored, without it;
/// - a verdict whose champion the boundary withholds, that is computed from
///   a scorecard that went, or that names a seed of a trial that went (one
///   that rejects an arm for a seed that diverged or stopped early lists no
///   scorecard of it): its sentence is drawn from them;
/// - a preflight any of whose jobs the boundary withholds, and a refusal
///   for a failed preflight that may be drawn from it: the refusal names the
///   codes of the newest preflight of the trial's config on a suite and a
///   host before it, and which host is not recorded, so any.
fn withhold<'a>(f: &mut Fold<'a>, boundary: &ExportBoundary<'_>) -> Result<()> {
    let job_shown = |job: &str| boundary.allows(Subject::Job(job));
    // Preflights first: a refusal may be drawn from one.
    let mut preflights: Vec<(usize, &'a PreflightRecorded, bool)> = Vec::new();
    for arm in f.arms.values_mut() {
        let mut kept = Vec::with_capacity(arm.preflights.len());
        for (pos, p) in std::mem::take(&mut arm.preflights) {
            let mut shown = true;
            for job in &p.record.job_ids {
                if !job_shown(job.as_str())? {
                    shown = false;
                    break;
                }
            }
            preflights.push((pos, p, shown));
            if shown {
                kept.push((pos, p));
            }
        }
        arm.preflights = kept;
    }
    // Whether a refusal at `pos` of a trial of config `fp` (of arm `arm`,
    // when the config is not known) for a failed preflight may be drawn
    // from a preflight that went.
    let from_preflight_out = |pos: usize, fp: Option<&str>, arm: &str| {
        let mut newest: BTreeMap<(&str, &str), (usize, bool)> = BTreeMap::new();
        for &(at, p, shown) in &preflights {
            let r = &p.record;
            let of_config = fp.map_or(r.arm == arm, |fp| r.config_fingerprint == fp);
            if at < pos && of_config {
                let slot = newest
                    .entry((r.suite_hash.as_str(), r.host.as_str()))
                    .or_insert((at, shown));
                if at > slot.0 {
                    *slot = (at, shown);
                }
            }
        }
        newest.values().any(|&(_, shown)| !shown)
    };
    let preflight_refusal = |r: &TrialRefused| matches!(r.reason, TrialRefusal::Preflight { .. });

    let mut trials = Vec::with_capacity(f.trials.len());
    // The jobs of the trials that go, and each such trial by arm, config
    // and seed, with where its first job started.
    let mut jobs_out: BTreeSet<&'a str> = BTreeSet::new();
    let mut seeds_out: Vec<(&'a str, &'a str, u64, usize)> = Vec::new();
    let mut refusals_out: BTreeSet<usize> = BTreeSet::new();
    for mut t in std::mem::take(&mut f.trials) {
        let mut shown = true;
        for &(_, start) in &t.starts {
            if !job_shown(start.job_id.as_str())? {
                shown = false;
                break;
            }
        }
        let q = t.queued;
        if !shown {
            jobs_out.extend(t.starts.iter().map(|&(_, s)| s.job_id.as_str()));
            let first = t.starts.first().map_or(t.queued_pos, |&(pos, _)| pos);
            seeds_out.push((q.arm.as_str(), q.config_fingerprint.as_str(), q.seed, first));
            refusals_out.extend(t.refusals.iter().map(|&(pos, _)| pos));
            continue;
        }
        t.refusals.retain(|&(pos, r)| {
            let out = preflight_refusal(r)
                && from_preflight_out(pos, Some(q.config_fingerprint.as_str()), q.arm.as_str());
            if out {
                refusals_out.insert(pos);
            }
            !out
        });
        trials.push(t);
    }
    f.trials = trials;
    // Folding is over: the index of each trial's fold is not used again.
    f.current.clear();
    let of_trials: BTreeSet<usize> = f
        .trials
        .iter()
        .flat_map(|t| t.refusals.iter().map(|&(pos, _)| pos))
        .collect();
    f.refusals.retain(|&(pos, r)| {
        if of_trials.contains(&pos) {
            return true;
        }
        if refusals_out.contains(&pos) {
            return false;
        }
        // A refusal of no trial the ledger queued: its config is not known.
        !preflight_refusal(r)
            || parse_trial_id(&r.trial_id)
                .is_some_and(|(_, arm, _)| !from_preflight_out(pos, None, arm))
    });

    let mut cards = Vec::with_capacity(f.scorecards.len());
    for r in std::mem::take(&mut f.scorecards) {
        let card = &r.scorecard;
        let trained_out = match &card.subject {
            ScoredSubject::Trial { run_uid, .. } => {
                jobs_out.contains(run_uid.as_str()) || !job_shown(run_uid.as_str())?
            }
            _ => false,
        };
        let job_out = trained_out || !job_shown(card.provenance.eval_job_id.as_str())?;
        if !job_out && boundary.allows(Subject::Hash(card.subject.model_id()))? {
            cards.push(r);
        } else {
            f.cards_out.insert(r.scorecard_id.as_str());
            if job_out {
                f.cards_job_out.insert(r.scorecard_id.as_str());
            }
        }
    }
    // The same measurement recorded by another job is the same scorecard:
    // one record the boundary allows shows it.
    for r in &cards {
        f.cards_out.remove(r.scorecard_id.as_str());
        f.cards_job_out.remove(r.scorecard_id.as_str());
    }
    f.scorecards = cards;

    let mut verdicts = Vec::with_capacity(f.verdicts.len());
    for (pos, v) in std::mem::take(&mut f.verdicts) {
        let verdict = &v.verdict;
        let cards = || {
            verdict
                .champion_scorecards
                .iter()
                .chain(&verdict.challenger_scorecards)
                .chain(verdict.seeds.iter().filter_map(|s| s.scorecard_id.as_ref()))
        };
        let from_cards_out = cards().any(|id| f.cards_out.contains(id.as_str()));
        let from_job_out = cards().any(|id| f.cards_job_out.contains(id.as_str()));
        let from_trials_out = verdict.seeds.iter().any(|s| {
            seeds_out.iter().any(|&(arm, fp, seed, first)| {
                arm == verdict.arm
                    && fp == verdict.config_fingerprint
                    && seed == s.seed
                    && first < pos
            })
        });
        if !from_cards_out
            && !from_trials_out
            && boundary.allows(Subject::Hash(&verdict.champion_model_id))?
        {
            verdicts.push((pos, v));
        } else {
            f.verdicts_out.insert(v.verdict_id.as_str());
            if from_trials_out || from_job_out {
                f.verdicts_job_out.insert(v.verdict_id.as_str());
            }
        }
    }
    f.verdicts = verdicts;
    Ok(())
}

/// What an export of experiment `declared` leaves out ([`withhold`]) for a
/// job it was drawn from: the scorecards measured by an eval job, or of a
/// checkpoint trained by a run, the boundary withholds (or of a trial it
/// withholds), and the verdicts computed from them or naming a seed of a
/// trial it withholds. The model card (`exp card`) leaves them out too; a
/// verdict whose champion (or a scorecard whose checkpoint) alone the
/// boundary withholds it keeps, that checkpoint redacted.
pub(crate) struct WithheldForJobs {
    /// Scorecard ids.
    pub(crate) cards: BTreeSet<String>,
    /// Verdict ids.
    pub(crate) verdicts: BTreeSet<String>,
}

/// [`WithheldForJobs`] of `declared`, as `boundary` judges it.
pub(crate) fn withheld_for_jobs(
    read: &ExpLedgerRead,
    declared: &ExperimentDeclared,
    boundary: &ExportBoundary<'_>,
) -> Result<WithheldForJobs> {
    let mut ledger = fold_experiments(read, &[declared]);
    let f = &mut ledger.folds[0];
    withhold(f, boundary)?;
    Ok(WithheldForJobs {
        cards: f.cards_job_out.iter().map(|id| id.to_string()).collect(),
        verdicts: f.verdicts_job_out.iter().map(|id| id.to_string()).collect(),
    })
}

impl<'a> Fold<'a> {
    fn arm_mut(&mut self, name: &'a str) -> &mut ArmFold<'a> {
        if !self.arms.contains_key(name) {
            self.arm_order.push(name);
        }
        self.arms.entry(name).or_insert_with(|| ArmFold {
            name,
            ..ArmFold::default()
        })
    }

    fn add(&mut self, pos: usize, record: &'a ExpRecord) {
        match record {
            ExpRecord::ArmCreated(a) => self.arm_mut(&a.arm).revisions.push(a),
            ExpRecord::ArmDisposition(d) => self.arm_mut(&d.arm).disposition = Some(d),
            ExpRecord::PreflightRecorded(p) => {
                self.arm_mut(&p.record.arm).preflights.push((pos, p));
            }
            ExpRecord::TrialQueued(q) => {
                let same =
                    self.current.get(q.trial_id.as_str()).copied().filter(|&i| {
                        self.trials[i].queued.config_fingerprint == q.config_fingerprint
                    });
                match same {
                    // A rerun of the same revision: its jobs carry on.
                    Some(i) => {
                        self.trials[i].queued = q;
                        self.trials[i].queued_pos = pos;
                    }
                    None => {
                        self.current.insert(&q.trial_id, self.trials.len());
                        self.trials.push(TrialFold {
                            queued: q,
                            queued_pos: pos,
                            approved_pos: None,
                            starts: Vec::new(),
                            ends: Vec::new(),
                            refusals: Vec::new(),
                        });
                    }
                }
            }
            ExpRecord::TrialApproved(a) => {
                if let Some(t) = self.trial_mut(&a.trial_id) {
                    t.approved_pos = Some(pos);
                }
            }
            ExpRecord::TrialStarted(s) => {
                if let Some(t) = self.trial_mut(&s.trial_id) {
                    t.starts.push((pos, s));
                }
            }
            ExpRecord::TrialEnded(e) => {
                if let Some(t) = self.trial_mut(&e.trial_id) {
                    t.ends.push((pos, e));
                }
            }
            ExpRecord::TrialRefused(r) => {
                self.refusals.push((pos, r));
                if let Some(t) = self.trial_mut(&r.trial_id) {
                    t.refusals.push((pos, r));
                }
            }
            ExpRecord::ScorecardRecorded(s) => self.scorecards.push(s),
            ExpRecord::VerdictRecorded(v) => self.verdicts.push((pos, v)),
            ExpRecord::ExperimentState(s) if s.arm.is_none() => {
                self.paused = match s.state {
                    StateChange::Paused => true,
                    StateChange::Resumed | StateChange::Cancelled => false,
                    _ => self.paused,
                };
            }
            _ => {}
        }
    }

    fn trial_mut(&mut self, trial_id: &str) -> Option<&mut TrialFold<'a>> {
        let i = *self.current.get(trial_id)?;
        self.trials.get_mut(i)
    }

    /// An arm that has a revision.
    fn live_arm(&self, name: &str) -> Option<&ArmFold<'a>> {
        self.arms.get(name).filter(|arm| !arm.revisions.is_empty())
    }

    /// The trials of `arm`'s current revision (of every revision when
    /// `all`), by seed index, then revision.
    fn trials_of(&self, arm: &ArmFold<'a>, all: bool) -> Vec<&TrialFold<'a>> {
        let current = arm.revisions.last().map(|r| r.config_fingerprint.as_str());
        let mut out: Vec<&TrialFold<'a>> = self
            .trials
            .iter()
            .filter(|t| t.queued.arm == arm.name)
            .filter(|t| all || Some(t.queued.config_fingerprint.as_str()) == current)
            .collect();
        out.sort_by_key(|t| (t.queued.seed_index, t.queued.seed, t.queued_pos));
        out
    }

    /// Whether any trial has a job the ledger has not seen end.
    fn has_unended_job(&self) -> bool {
        self.trials.iter().any(|t| {
            t.starts
                .last()
                .is_some_and(|(_, s)| t.end_of(&s.job_id).is_none())
        })
    }

    /// The scorecard of the trial's newest checkpoint: recorded on the
    /// `TrialEnded` of an eval job started after its newest train job, else
    /// a scorecard whose subject is that train run.
    fn scored(&self, t: &TrialFold<'a>) -> Option<&'a str> {
        let (train_pos, train) = t
            .starts
            .iter()
            .rev()
            .find(|(_, s)| s.role == TrialRole::Train)?;
        let from_eval = t
            .starts
            .iter()
            .rev()
            .filter(|(pos, s)| pos > train_pos && s.role == TrialRole::Eval)
            .find_map(|(_, s)| t.end_of(&s.job_id)?.scorecard_id.as_deref());
        from_eval.or_else(|| {
            self.scorecards
                .iter()
                .rev()
                .find_map(|r| match &r.scorecard.subject {
                    ScoredSubject::Trial {
                        trial_id, run_uid, ..
                    } if *trial_id == t.queued.trial_id && *run_uid == train.job_id => {
                        Some(r.scorecard_id.as_str())
                    }
                    _ => None,
                })
        })
    }

    fn scorecard(&self, id: &str) -> Option<&'a Scorecard> {
        self.scorecards
            .iter()
            .find(|r| r.scorecard_id == id)
            .map(|r| &r.scorecard)
    }
}

impl<'a> TrialFold<'a> {
    fn end_of(&self, job_id: &str) -> Option<&'a TrialEnded> {
        self.ends
            .iter()
            .rev()
            .find(|(_, e)| e.job_id == job_id)
            .map(|(_, e)| *e)
    }

    /// The refusal, when nothing was queued, started or ended after it.
    fn refusal(&self) -> Option<&'a TrialRefused> {
        let &(pos, r) = self.refusals.last()?;
        let last = [
            Some(self.queued_pos),
            self.starts.last().map(|(p, _)| *p),
            self.ends.last().map(|(p, _)| *p),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);
        (pos > last).then_some(r)
    }

    /// Where the trial is by the ledger alone: a job it has not seen end is
    /// `Unknown`.
    fn ledger_state(&self, scored: bool) -> TrialState {
        if self.refusal().is_some() {
            return TrialState::Refused;
        }
        let Some((_, start)) = self.starts.last() else {
            let approved = self.approved_pos.is_some_and(|p| p > self.queued_pos);
            return if self.queued.approval == ApprovalState::Pending && !approved {
                TrialState::AwaitingApproval
            } else {
                TrialState::Queued
            };
        };
        match self.end_of(&start.job_id) {
            Some(end) => trial_state_from_outcome(end.outcome, start.role, scored),
            None => TrialState::Unknown,
        }
    }
}

/// Whether a trial in `state` will do nothing more by itself.
fn is_final(state: TrialState) -> bool {
    matches!(
        state,
        TrialState::Scored
            | TrialState::Stopped
            | TrialState::Failed
            | TrialState::Cancelled
            | TrialState::Refused
    )
}

// ── the registry ────────────────────────────────────────────────────

/// `registry.db`, opened read only, or nothing when there is none.
struct Registry {
    conn: Option<rusqlite::Connection>,
}

impl Registry {
    fn open(path: &Path) -> Result<Self> {
        let conn = crate::model_registry::open_read_only(path)?;
        // A registry only the plan registry has used has no model tables.
        let conn = match conn {
            Some(conn) if has_table(&conn, "model_pointers")? => Some(conn),
            _ => None,
        };
        Ok(Self { conn })
    }

    fn pointer(&self, tenant: &str, model: &str, alias: &str) -> Result<Option<String>> {
        match &self.conn {
            Some(conn) => crate::model_registry::resolve_pointer(conn, tenant, model, alias),
            None => Ok(None),
        }
    }
}

fn has_table(conn: &rusqlite::Connection, name: &str) -> Result<bool> {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |_| Ok(()),
    )
    .optional()
    .map(|found| found.is_some())
    .map_err(|e| TrainError::other(format!("read registry tables: {e}")))
}

// ── building the rows ───────────────────────────────────────────────

struct Ctx<'c, 'a> {
    f: &'c Fold<'a>,
    queue: Option<&'c QueueSnapshot>,
    links: &'c Links<'a>,
    opts: &'c ViewOptions,
}

fn summary(f: &Fold<'_>, registry: &Registry) -> Result<ExpSummary> {
    let d = f.declared;
    let pointer = registry.pointer(&d.tenant, &d.model, CHAMPION_ALIAS)?;
    let arms = f
        .arms
        .values()
        .filter(|arm| !arm.revisions.is_empty())
        .count();
    let live = f
        .trials
        .iter()
        .filter(|t| !is_final(t.ledger_state(f.scored(t).is_some())))
        .count();
    Ok(
        ExpSummary::new(&d.experiment, &d.tenant, &d.model, &d.recipe, d.at_unix)
            .with_promotion(d.promotion)
            .with_level(d.metrics.stats.level)
            .with_arms(u32::try_from(arms).unwrap_or(u32::MAX))
            .with_live(u32::try_from(live).unwrap_or(u32::MAX))
            .with_paused(f.paused)
            .with_champion(champion_view(f, pointer))
            .with_last_verdict(f.verdicts.last().map(|&(pos, v)| brief(f, pos, v))),
    )
}

/// The champion by the newest `ChampionChanged`, checked against the
/// registry's pointer. Only a pointer, with no recorded move, is
/// inconsistent too.
fn champion_view(f: &Fold<'_>, pointer: Option<String>) -> Option<ChampionView> {
    let Some((_, c)) = f.moves.last() else {
        return pointer.map(|p| ChampionView::new(false).with_pointer(p));
    };
    let consistent = pointer.as_deref() == Some(c.to.model_id.as_str());
    let suite = c
        .pins
        .as_ref()
        .map(|p| p.suite_hash.clone())
        .filter(|s| !s.is_empty());
    Some(
        ChampionView::new(consistent)
            .with_pointer(pointer)
            .with_model_hash(c.to.model_id.clone())
            .with_arm(c.to.arm.clone())
            .with_seed(c.to.seed)
            .with_since_unix(c.at_unix)
            .with_suite_hash(suite)
            .with_cause(c.cause)
            .with_external(c.cause == ChangeCause::External),
    )
}

/// A verdict in brief. It is stale once the champion moved after it, unless
/// that move rests on this verdict.
fn brief(f: &Fold<'_>, pos: usize, v: &VerdictRecorded) -> VerdictBrief {
    let h = headline(&v.verdict);
    let label = h
        .line
        .split_once("  ")
        .map(|(label, _)| label)
        .unwrap_or(h.word.as_str());
    let needed = v.verdict.settle_seeds.or(match &v.verdict.decision {
        Decision::Indeterminate { needs } => needs.seeds_per_arm,
        _ => None,
    });
    let stale = f
        .moves
        .iter()
        .any(|(at, c)| *at > pos && c.verdict_id.as_deref() != Some(v.verdict_id.as_str()));
    VerdictBrief::new(
        &v.verdict_id,
        &v.verdict.arm,
        v.at_unix,
        v.verdict.level,
        v.verdict.decision.clone(),
        v.action,
        v.verdict.look,
        h.word,
        label,
    )
    .with_seeds_needed(needed)
    .with_stale(stale)
}

/// A move of the champion. One that rests on a verdict an export leaves
/// out ([`withhold`]) names no verdict.
fn change_row(f: &Fold<'_>, c: &ChampionChanged) -> ChampionChangeRow {
    let verdict_id = c
        .verdict_id
        .clone()
        .filter(|id| !f.verdicts_out.contains(id.as_str()));
    ChampionChangeRow::new(c.at_unix, c.cause, &c.to.model_id)
        .with_from(c.from.as_ref().map(|r| r.model_id.clone()))
        .with_arm(c.to.arm.clone())
        .with_verdict_id(verdict_id)
}

fn budget(f: &Fold<'_>) -> BudgetView {
    let (mut gpu, mut wall, mut reserved) = (0u64, 0u64, 0u64);
    for t in &f.trials {
        for (_, end) in &t.ends {
            gpu = gpu.saturating_add(end.gpu_ms);
            wall = wall.saturating_add(end.wall_ms);
        }
        for (_, start) in &t.starts {
            if t.end_of(&start.job_id).is_none() {
                reserved = reserved.saturating_add(start.reserved_gpu_ms);
            }
        }
    }
    let spec = &f.declared.budget;
    let hours_ms = |h: f64| (h.is_finite() && h >= 0.0).then(|| (h * 3_600_000.0).round() as u64);
    BudgetView::new()
        .with_gpu_ms_limit(spec.gpu_hours.and_then(hours_ms))
        .with_gpu_ms_spent(gpu)
        .with_gpu_ms_reserved(reserved)
        .with_wall_ms_limit(spec.wall_secs.map(|s| s.saturating_mul(1000)))
        .with_wall_ms_spent(wall)
        .with_usd_micros_limit(spec.usd_micros)
}

/// The state of an arm. The first that holds wins: promoted; rejected,
/// killed, parked or withdrawn; scored; scoring; running; queued; awaiting
/// approval; draft when nothing was queued, else ended.
fn arm_status(
    promoted: bool,
    closed: Option<ArmStatus>,
    has_verdict: bool,
    trials: &[TrialState],
) -> ArmStatus {
    let any = |states: &[TrialState]| trials.iter().any(|t| states.contains(t));
    if promoted {
        ArmStatus::Promoted
    } else if let Some(closed) = closed {
        closed
    } else if has_verdict {
        ArmStatus::Scored
    } else if any(&[TrialState::Scoring, TrialState::Scored]) {
        ArmStatus::Scoring
    } else if any(&[TrialState::Running, TrialState::Unknown]) {
        ArmStatus::Running
    } else if any(&[TrialState::Queued, TrialState::Held, TrialState::Paused]) {
        ArmStatus::Queued
    } else if any(&[TrialState::AwaitingApproval]) {
        ArmStatus::AwaitingApproval
    } else if trials.is_empty() {
        ArmStatus::Draft
    } else {
        ArmStatus::Ended
    }
}

/// What a disposition makes an arm; `None` once it is open again.
fn closed_status(state: ArmState) -> Option<ArmStatus> {
    match state {
        ArmState::Rejected => Some(ArmStatus::Rejected),
        ArmState::Killed => Some(ArmStatus::Killed),
        ArmState::Parked => Some(ArmStatus::Parked),
        ArmState::Withdrawn => Some(ArmStatus::Withdrawn),
        _ => None,
    }
}

fn arm_row(ctx: &Ctx<'_, '_>, arm: &ArmFold<'_>, registry: &Registry) -> Result<ArmRow> {
    let f = ctx.f;
    let current = arm
        .revisions
        .last()
        .expect("only arms with a revision have a row");
    let fp = current.config_fingerprint.as_str();
    let all = f.trials_of(arm, true);
    let mine: Vec<&TrialFold<'_>> = all
        .iter()
        .copied()
        .filter(|t| t.queued.config_fingerprint == fp)
        .collect();
    let shown = if ctx.opts.all_revisions { &all } else { &mine };
    let trials: Vec<TrialRow> = shown.iter().map(|t| trial_row(ctx, arm, t)).collect();
    let states: Vec<TrialState> = trials
        .iter()
        .zip(shown.iter())
        .filter(|(_, t)| t.queued.config_fingerprint == fp)
        .map(|(row, _)| row.state)
        .collect();
    let verdict = f
        .verdicts
        .iter()
        .rev()
        .find(|(_, v)| v.verdict.arm == arm.name && v.verdict.config_fingerprint == fp);
    let promoted = f
        .moves
        .last()
        .is_some_and(|(_, c)| c.to.arm.as_deref() == Some(arm.name));
    let closed = arm.disposition.and_then(|d| closed_status(d.state));
    let status = arm_status(promoted, closed, verdict.is_some(), &states);
    let reason = match (closed, arm.disposition) {
        (Some(_), Some(d)) => Some(d.reason.clone()),
        _ => refusal_reason(f, arm.name, &all),
    };
    let alias = registry.pointer(&f.declared.tenant, &f.declared.model, &arm_alias(arm.name))?;
    let preflight = arm
        .preflights
        .iter()
        .rev()
        .find(|(_, p)| p.record.config_fingerprint == fp)
        .map(|(_, p)| p.record.outcome.clone());
    let code = current
        .resolved
        .target
        .as_ref()
        .and_then(|t| t.code.as_deref())
        .map(short_id);
    Ok(ArmRow::new(
        arm.name,
        current.revision,
        &current.hypothesis,
        &current.parent.reference,
        fp,
        status,
    )
    .with_control(current.control)
    .with_alias(alias)
    .with_hidden_trials(u32::try_from(all.len() - shown.len()).unwrap_or(u32::MAX))
    .with_trials(trials)
    .with_verdict(verdict.map(|&(pos, v)| brief(f, pos, v)))
    .with_headline(verdict.map(|(_, v)| headline(&v.verdict)))
    .with_preflight(preflight)
    .with_code(code)
    .with_deltas(current.resolved.deltas.clone())
    .with_reason(reason))
}

/// Why the arm's newest refusal refused, when no trial of it started since.
fn refusal_reason(f: &Fold<'_>, arm: &str, trials: &[&TrialFold<'_>]) -> Option<String> {
    let last_start = trials
        .iter()
        .flat_map(|t| t.starts.last().map(|(pos, _)| *pos))
        .max();
    let (pos, refused) = f
        .refusals
        .iter()
        .rev()
        .find(|(_, r)| parse_trial_id(&r.trial_id).is_some_and(|(_, a, _)| a == arm))?;
    (Some(*pos) > last_start).then(|| refusal_text(&refused.reason))
}

/// A refusal in words.
fn refusal_text(reason: &TrialRefusal) -> String {
    use crate::queue::render::elapsed;
    match reason {
        TrialRefusal::Budget {
            projected_gpu_ms,
            remaining_gpu_ms,
        } => format!(
            "refused: needs {} of GPU time, {} left in the budget",
            elapsed(*projected_gpu_ms),
            elapsed(*remaining_gpu_ms)
        ),
        TrialRefusal::Deadline => "refused: past the deadline".to_string(),
        TrialRefusal::ApprovalPending => "refused: waits for approval".to_string(),
        TrialRefusal::AttemptsExhausted => "refused: no attempts left".to_string(),
        TrialRefusal::NotComparable => "refused: not comparable with the champion".to_string(),
        TrialRefusal::ChampionMissing => "refused: there is no champion".to_string(),
        TrialRefusal::ChampionExternal => {
            "refused: the champion moved outside blut exp; rescore or roll it back".to_string()
        }
        TrialRefusal::ArmClosed => "refused: the arm is closed".to_string(),
        TrialRefusal::HostConfig { reason } => format!("refused by the host: {reason}"),
        TrialRefusal::Preflight { codes } => {
            format!("refused: the preflight failed ({})", codes.join(", "))
        }
        other => format!(
            "refused: {}",
            serde_json::to_string(other).unwrap_or_default()
        ),
    }
}

/// The first 12 hex digits of a content id.
fn short_id(id: &str) -> String {
    id.strip_prefix("sha256:")
        .unwrap_or(id)
        .chars()
        .take(12)
        .collect()
}

/// The node of `job` that runs or waits: running, else held, paused,
/// queued, pending.
fn active_node(job: &QueueJob) -> Option<&QueueNode> {
    [
        NodeQueueState::Running,
        NodeQueueState::Held,
        NodeQueueState::Paused,
        NodeQueueState::Queued,
        NodeQueueState::Pending,
    ]
    .into_iter()
    .find_map(|state| job.nodes.iter().find(|n| n.state == state))
}

fn trial_row(ctx: &Ctx<'_, '_>, arm: &ArmFold<'_>, t: &TrialFold<'_>) -> TrialRow {
    let f = ctx.f;
    let q = t.queued;
    let scored = f.scored(t);
    // A trial an export scored with a scorecard it leaves out ([`withhold`])
    // still reads as scored, but names no scorecard and no score.
    let card = scored.filter(|id| !f.cards_out.contains(id));
    let revision = arm
        .revisions
        .iter()
        .rev()
        .find(|r| r.config_fingerprint == q.config_fingerprint)
        .map(|r| r.revision);
    let mut row = TrialRow::new(
        &q.trial_id,
        q.seed,
        q.seed_index,
        t.ledger_state(scored.is_some()),
    )
    .with_revision(revision)
    .with_scored(card.map(str::to_string))
    .with_headline(card.and_then(|id| headline_metric(f, id)))
    .with_tracker_links(tracker_links(ctx, t));
    let Some((_, start)) = t.starts.last() else {
        return row;
    };
    row = row
        .with_role(start.role)
        .with_job_id(start.job_id.clone())
        .with_attempt(start.attempt);
    if row.state == TrialState::Refused {
        return row;
    }
    if let Some(end) = t.end_of(&start.job_id) {
        return row
            .with_outcome(end.outcome)
            .with_elapsed_ms(Some(end.wall_ms).filter(|ms| *ms > 0))
            .with_host(Some(start.host.clone()).filter(|h| !h.is_empty()));
    }
    let Some(job) = ctx
        .queue
        .and_then(|snap| snap.jobs.iter().find(|j| j.job_id == start.job_id))
    else {
        // No queue, or the job is not live: the ledger says no more.
        return row.with_host(Some(start.host.clone()).filter(|h| !h.is_empty()));
    };
    let node = active_node(job);
    row.state = trial_state_from_queue(job.state, node.map(|n| n.state), start.role);
    let Some(node) = node else {
        return row;
    };
    let meta = node.meta.as_ref();
    row.with_phase(node.label.clone().unwrap_or_else(|| node.stage.clone()))
        .with_held_by(node.held_by.iter().map(hold_name).collect::<Vec<_>>())
        .with_priority(meta.map(|m| m.priority))
        .with_project(meta.and_then(|m| m.project.clone()))
        .with_queue_position(node.queue_position)
        .with_elapsed_ms(node.elapsed_ms)
        .with_estimate(node.estimate.clone())
        .with_host(
            node.host
                .clone()
                .or_else(|| Some(start.host.clone()).filter(|h| !h.is_empty())),
        )
}

/// The trial's value of the experiment's first target metric (else its
/// first metric) in scorecard `id`.
fn headline_metric(f: &Fold<'_>, id: &str) -> Option<HeadlineMetric> {
    let metrics = &f.declared.metrics.metrics;
    let policy = metrics
        .iter()
        .find(|m| m.role == blut_types::experiment::MetricRole::Target)
        .or_else(|| metrics.first())?;
    let card = f.scorecard(id)?;
    let value = card
        .metrics
        .get(policy.scorecard_key())
        .and_then(|m| m.value);
    Some(HeadlineMetric::new(&policy.metric, value).with_unit(policy.unit.clone()))
}

fn tracker_links(ctx: &Ctx<'_, '_>, t: &TrialFold<'_>) -> Vec<TrackerLink> {
    let tenant = ctx.f.declared.tenant.as_str();
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for (_, start) in &t.starts {
        let Some(links) = ctx.links.get(&(tenant, start.job_id.as_str())) else {
            continue;
        };
        for l in links {
            if seen.insert((l.sink.as_str(), l.external_id.as_str())) {
                out.push(
                    TrackerLink::new(&l.sink, &l.sink_kind, &l.external_id).with_url(l.url.clone()),
                );
            }
        }
    }
    out
}

// ── curves ──────────────────────────────────────────────────────────

/// The node of a train job whose output is the model: `trial.json`'s
/// `model_node`, else the plan node whose stage or label is the
/// experiment's `model_stage`, else a plan's only node.
fn train_node(job_dir: &Path, model_stage: &str) -> Option<u32> {
    let marker = crate::exp::marker::read_trial_marker(job_dir)
        .ok()
        .flatten();
    if let Some(node) = marker.and_then(|m| m.model_node) {
        return Some(node);
    }
    let plan = crate::framework::graph::PlanGraph::read_from(job_dir)?;
    let found = plan
        .nodes
        .iter()
        .find(|n| n.stage_name == model_stage || n.label.as_deref() == Some(model_stage))
        .map(|n| n.idx)
        .or_else(|| (plan.nodes.len() == 1).then_some(0))?;
    u32::try_from(found).ok()
}

/// The finite points of each metric of `node` of a job, by step, one per
/// step (the last, as the lineage index keeps it). An ended job is read
/// from the index; a live one, or one the index lacks, from its log.
fn job_curves(
    lineage: Option<&LineageDb>,
    job_dir: &Path,
    job_id: &str,
    node: u32,
    live: bool,
    wanted: &Option<Vec<String>>,
) -> Result<(CurveSource, BTreeMap<String, Vec<CurvePoint>>)> {
    if let (Some(db), false) = (lineage, live) {
        let names = match wanted {
            Some(names) => names.clone(),
            None => db
                .final_metrics_for_nodes(job_id, &[node])?
                .into_iter()
                .map(|(name, _)| name)
                .collect(),
        };
        let mut out = BTreeMap::new();
        for name in names {
            let points: Vec<CurvePoint> = db
                .metric_series_node(job_id, i64::from(node), &name)?
                .into_iter()
                .filter(|(_, v)| v.is_finite())
                .map(|(step, value)| CurvePoint::new(step, value))
                .collect();
            if !points.is_empty() {
                out.insert(name, points);
            }
        }
        if !out.is_empty() {
            return Ok((CurveSource::Lineage, out));
        }
    }
    let mut by_metric: BTreeMap<String, BTreeMap<i64, f64>> = BTreeMap::new();
    for row in fold_metrics_at(job_dir)? {
        let keep = wanted
            .as_ref()
            .is_none_or(|names| names.contains(&row.metric));
        if row.node_idx == i64::from(node) && row.step >= 0 && row.value.is_finite() && keep {
            by_metric
                .entry(row.metric)
                .or_default()
                .insert(row.step, row.value);
        }
    }
    let out = by_metric
        .into_iter()
        .map(|(name, points)| {
            let points = points
                .into_iter()
                .map(|(step, value)| CurvePoint::new(step, value))
                .collect();
            (name, points)
        })
        .collect();
    Ok((CurveSource::StatusLog, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The jobs of the engine's experiment fixture: its trial jobs and the
    /// champion's eval job.
    const FIXTURE_JOBS: &[&str] = &[
        "20261201-100100-000000001",
        "20261201-101100-000000002",
        "20261201-100200-000000003",
        "20261201-101200-000000004",
        "20261201-100300-000000005",
        "20261201-100400-000000006",
        "20261201-103000-000000007",
        CHAMPION_EVAL_JOB,
    ];
    /// `ctrl`'s seed 0 eval job, whose scorecard `ctrl`'s verdict uses.
    const CTRL_EVAL_JOB: &str = "20261201-101200-000000004";
    /// The eval job of the first champion's scorecard, which every verdict
    /// of the fixture lists.
    const CHAMPION_EVAL_JOB: &str = "20261201-100900-000000008";
    /// `conv`'s seed 0 eval job, and `wide`'s seed 0 train job.
    const CONV_EVAL_JOB: &str = "20261201-101100-000000002";
    const WIDE_TRAIN_JOB: &str = "20261201-100300-000000005";
    /// The champion every verdict of the fixture compares against, and the
    /// champion now (conv's checkpoint), and ctrl's checkpoint.
    const FIRST_CHAMPION: &str = "c0";
    const CHAMPION: &str = "a0";
    const CTRL: &str = "b0";

    fn hash(pair: &str) -> String {
        pair.repeat(32)
    }

    /// The engine's experiment fixture in a data directory laid out as
    /// `$BLUT_TRAIN_DATA_DIR` lays it out: every trial job indexed with an
    /// Open custody record in `default`, except `clinical_jobs`, which ran
    /// in a clinical tenant, and every checkpoint produced by an open run,
    /// except each of `clinical_models`, produced by a clinical run, so the
    /// boundary withholds it.
    struct ExportFixture {
        dir: tempfile::TempDir,
        src: Sources,
    }

    impl ExportFixture {
        fn new(clinical_jobs: &[&str], clinical_models: &[&str]) -> Self {
            Self::with_ledger(clinical_jobs, clinical_models, |ledger| ledger)
        }

        /// [`ExportFixture::new`], with the fixture's ledger edited by `edit`.
        fn with_ledger(
            clinical_jobs: &[&str],
            clinical_models: &[&str],
            edit: impl FnOnce(String) -> String,
        ) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let ledger = std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp/exp-ledger.jsonl"),
            )
            .unwrap();
            std::fs::write(root.join("exp-ledger.jsonl"), edit(ledger)).unwrap();
            // The trial jobs that kept their directories (their curves).
            let fixture_jobs =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp/jobs");
            for job in std::fs::read_dir(&fixture_jobs).unwrap() {
                let job = job.unwrap();
                let dir = root.join("train-jobs").join(job.file_name());
                std::fs::create_dir_all(&dir).unwrap();
                for file in std::fs::read_dir(job.path()).unwrap() {
                    let file = file.unwrap();
                    std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
                }
            }
            let db = LineageDb::open_at(root.join("lineage.db")).unwrap();
            let run = |job: &str, tenant: &str| {
                db.record_run(&crate::lineage_db::RunRow {
                    job_id: job.into(),
                    recipe: "train_digits".into(),
                    tenant: tenant.into(),
                    ..Default::default()
                })
                .unwrap();
                // An Open v2 custody record: in the job directory when the
                // job kept one, else in the index alone.
                let dir = root.join("train-jobs").join(job);
                if dir.is_dir() {
                    db.record_open_custody(&dir).unwrap();
                } else {
                    db.mirror_open_custody(job).unwrap();
                }
            };
            for job in FIXTURE_JOBS {
                let tenant = if clinical_jobs.contains(job) {
                    "clinical/icu"
                } else {
                    "default"
                };
                run(job, tenant);
                // A job that kept its directory carries the tenant marker
                // every launch writes (the index says so).
                let dir = root.join("train-jobs").join(job);
                if dir.is_dir() {
                    std::fs::write(dir.join("tenant"), tenant).unwrap();
                }
            }
            // Every checkpoint is produced by an indexed run whose file list
            // is known (the allowlist withholds a hash it cannot trace): the
            // clinical ones by a clinical run, the rest by an open one.
            let clinical = "20261130-000000-000000900";
            let open = "20261130-000000-000000901";
            run(clinical, "clinical/icu");
            run(open, "default");
            // `b1`: the checkpoint of a later revision's trial some tests add.
            for (i, model) in [FIRST_CHAMPION, CHAMPION, CTRL, "b1"].iter().enumerate() {
                let producer = if clinical_models.contains(model) {
                    clinical
                } else {
                    open
                };
                db.record_artifact(&crate::lineage_db::ArtifactRow {
                    job_id: producer.into(),
                    stage_idx: i as i64,
                    stage_name: "train".into(),
                    content_hash: hash(model),
                    kind: "ckpt".into(),
                    schema_ver: 1,
                    sidecar_path: None,
                    produced_unix: Some(1),
                })
                .unwrap();
                db.record_artifact_digests(&hash(model), &[]).unwrap();
            }
            drop(db);
            let src = Sources::new(
                root.join("exp-ledger.jsonl"),
                root.join("lineage.db"),
                root.join("registry.db"),
                root.join("train-jobs"),
            );
            Self { dir, src }
        }

        /// Index `jobs`, each run in its tenant, as the fixture's own are.
        fn index(&self, jobs: &[(&str, &str)]) {
            let db = LineageDb::open_at(self.dir.path().join("lineage.db")).unwrap();
            for (job, tenant) in jobs {
                db.record_run(&crate::lineage_db::RunRow {
                    job_id: (*job).into(),
                    recipe: "train_digits".into(),
                    tenant: (*tenant).into(),
                    ..Default::default()
                })
                .unwrap();
                db.mirror_open_custody(job).unwrap();
            }
        }

        /// `view` with the export boundary over this fixture's stores.
        fn exported<T>(&self, view: impl FnOnce(&Sources, &ExportBoundary<'_>) -> Result<T>) -> T {
            let stores = crate::export::Stores::under(self.dir.path());
            let db = stores.open_lineage().unwrap().unwrap();
            let boundary = ExportBoundary::open(&db, &stores).unwrap();
            view(&self.src, &boundary).unwrap()
        }
    }

    /// Read at a fixed time, without the host queue.
    fn opts() -> ViewOptions {
        ViewOptions::new()
            .without_queue()
            .at_unix_ms(1_796_200_000_000)
    }

    fn arm<'b>(board: &'b ExpBoard, name: &str) -> &'b ArmRow {
        board.arms.iter().find(|a| a.arm == name).unwrap()
    }

    /// The content id `sha256:` and 32 repetitions of `pair`.
    fn id(pair: &str) -> String {
        format!("sha256:{}", hash(pair))
    }

    fn verdict_ids(history: &VerdictHistory) -> Vec<&str> {
        history
            .verdicts
            .iter()
            .map(|v| v.verdict.verdict_id.as_str())
            .collect()
    }

    /// A `verdict_recorded` line of experiment `digits`: verdict `d` of
    /// `arm` at config `f` against the champion `c`, listing the champion's
    /// scorecards `champion` and the arm's `challenger`, its `seeds` (JSON)
    /// and its `decision` (JSON).
    #[allow(clippy::too_many_arguments)]
    fn verdict_line(
        d: &str,
        arm: &str,
        f: &str,
        c: &str,
        champion: &[&str],
        challenger: &[&str],
        seeds: &str,
        decision: &str,
    ) -> String {
        let ids = |cards: &[&str]| {
            serde_json::to_string(&cards.iter().map(|e| id(e)).collect::<Vec<_>>()).unwrap()
        };
        format!(
            concat!(
                "{{\"kind\":\"verdict_recorded\",\"schema\":\"blut.exp-ledger/v1\",",
                "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122100,",
                "\"verdict_id\":\"{d}\",\"verdict\":{{\"schema\":\"blut.exp-verdict/v1\",",
                "\"experiment\":\"digits\",\"tenant\":\"default\",\"arm\":\"{arm}\",",
                "\"config_fingerprint\":\"{f}\",\"level\":\"checkpoint\",",
                "\"champion_model_id\":\"{c}\",\"champion_scorecards\":{champion},",
                "\"challenger_scorecards\":{challenger},\"suite_hash\":\"{s}\",",
                "\"policy_hash\":\"\",\"algo\":\"\",\"rng_seed\":0,\"resamples\":0,",
                "\"look\":1,\"consumes_look\":true,\"evidence_digest\":\"\",",
                "\"family_size\":1,\"alpha_effective\":0.0,\"seeds\":{seeds},",
                "\"decision\":{decision}}},\"action\":\"none\",\"by\":\"blut\"}}\n"
            ),
            d = id(d),
            arm = arm,
            f = id(f),
            c = id(c),
            champion = ids(champion),
            challenger = ids(challenger),
            s = id("5a"),
            seeds = seeds,
            decision = decision,
        )
    }

    /// E8: a trial one of whose jobs the boundary withholds has no row in an
    /// export, and nothing drawn from it (its arm's state and verdict, the
    /// budget, the verdicts and the scorecard diff) counts it. What the
    /// boundary allows is shown as the local view shows it.
    #[test]
    fn an_export_leaves_out_a_trial_whose_job_the_boundary_withholds() {
        let fx = ExportFixture::new(&[CTRL_EVAL_JOB], &[]);
        let local = board(&fx.src, "digits", &opts()).unwrap().unwrap();
        let exported = fx.exported(|src, b| board_export(src, "digits", &opts(), b));
        let exported = exported.unwrap();
        // The local view shows the trial, its job and its verdict.
        let ctrl = arm(&local, "ctrl");
        assert_eq!(ctrl.trials.len(), 1);
        assert_eq!(ctrl.trials[0].job_id.as_deref(), Some(CTRL_EVAL_JOB));
        assert!(ctrl.verdict.is_some());
        // The export shows none of it.
        let ctrl = arm(&exported, "ctrl");
        assert!(ctrl.trials.is_empty(), "{:?}", ctrl.trials);
        assert!(ctrl.verdict.is_none() && ctrl.headline.is_none());
        assert_eq!(ctrl.state, ArmStatus::Draft, "drawn from what is shown");
        assert_eq!(ctrl.hidden_trials, 0, "no count of what is withheld");
        let text = serde_json::to_string(&exported).unwrap();
        for withheld in [
            CTRL_EVAL_JOB,
            "20261201-100200-000000003",
            "digits.ctrl.s0",
            "e2e2e2e2",
        ] {
            assert!(!text.contains(withheld), "{withheld} in {text}");
        }
        // The budget does not count its jobs (ctrl's train and eval).
        assert_eq!(
            exported.budget.gpu_ms_spent,
            local.budget.gpu_ms_spent - 600_000 - 60_000
        );
        // Every other arm is the local view's.
        for name in ["conv", "wide"] {
            assert_eq!(arm(&exported, name), arm(&local, name), "{name}");
        }
        // Nor does any other export view name it.
        let verdicts = fx
            .exported(|src, b| verdicts_export(src, "digits", &opts(), b))
            .unwrap();
        let ids: Vec<&str> = verdicts
            .verdicts
            .iter()
            .map(|v| v.verdict.verdict_id.as_str())
            .collect();
        assert_eq!(
            ids,
            [format!("sha256:{}", hash("d1"))],
            "ctrl's verdict used its scorecard"
        );
        let diff = fx
            .exported(|src, b| scorecard_diff_export(src, "digits", "ctrl", &opts(), b))
            .unwrap();
        assert!(diff.challenger_model.is_none() && diff.challenger_scorecard.is_none());
        assert!(diff.rows.iter().all(|r| r.challenger.is_none()));
        let local_curves = curves(&fx.src, "digits", "ctrl", None, &opts())
            .unwrap()
            .unwrap();
        assert!(local_curves.series.iter().any(|s| s.arm == "ctrl"));
        let exported_curves = fx
            .exported(|src, b| curves_export(src, "digits", "ctrl", None, &opts(), b))
            .unwrap();
        assert!(
            exported_curves.series.iter().all(|s| s.arm != "ctrl"),
            "{:?}",
            exported_curves.series
        );
        let list = fx.exported(|src, b| list_export(src, &opts(), b));
        let digits = list
            .experiments
            .iter()
            .find(|e| e.experiment == "digits")
            .unwrap();
        assert_eq!(
            digits.last_verdict.as_ref().map(|v| v.verdict_id.as_str()),
            Some(ids[0])
        );
    }

    /// Over-withholding is a bug too: with nothing withheld, every export
    /// view is the local view.
    #[test]
    fn an_export_of_open_data_is_the_local_view() {
        let fx = ExportFixture::new(&[], &[]);
        let export_opts = ViewOptions::export()
            .without_queue()
            .at_unix_ms(1_796_200_000_000);
        assert_eq!(
            fx.exported(|src, b| board_export(src, "digits", &opts(), b)),
            board(&fx.src, "digits", &export_opts).unwrap()
        );
        assert_eq!(
            fx.exported(|src, b| verdicts_export(src, "digits", &opts(), b)),
            verdicts(&fx.src, "digits", &export_opts).unwrap()
        );
        for arm in ["conv", "ctrl", "wide"] {
            assert_eq!(
                fx.exported(|src, b| scorecard_diff_export(src, "digits", arm, &opts(), b)),
                scorecard_diff(&fx.src, "digits", arm, &export_opts).unwrap(),
                "{arm}"
            );
            assert_eq!(
                fx.exported(|src, b| curves_export(src, "digits", arm, None, &opts(), b)),
                curves(&fx.src, "digits", arm, None, &export_opts).unwrap(),
                "{arm}"
            );
        }
        assert_eq!(
            fx.exported(|src, b| list_export(src, &opts(), b)),
            list(&fx.src, &export_opts).unwrap()
        );
        // The open board has verdicts and trials to lose.
        let open = board(&fx.src, "digits", &export_opts).unwrap().unwrap();
        assert!(arm(&open, "ctrl").verdict.is_some() && !arm(&open, "ctrl").trials.is_empty());
    }

    /// E4: no verdict whose champion the boundary withholds is exported, in
    /// the verdict history, on an arm or as the newest; every champion move
    /// stays (the export's redaction names its checkpoint as withheld).
    #[test]
    fn an_export_shows_no_verdict_against_a_withheld_champion() {
        // The verdicts list none of the champion's scorecards: their
        // champion alone withholds them.
        let fx = ExportFixture::with_ledger(&[], &[FIRST_CHAMPION], |ledger| {
            let field = format!("\"champion_scorecards\":[\"sha256:{}\"],", hash("e0"));
            assert_eq!(ledger.matches(&field).count(), 2);
            ledger.replace(&field, "")
        });
        let local = verdicts(&fx.src, "digits", &opts()).unwrap().unwrap();
        assert_eq!(local.verdicts.len(), 2);
        let exported = fx
            .exported(|src, b| verdicts_export(src, "digits", &opts(), b))
            .unwrap();
        assert!(exported.verdicts.is_empty(), "{:?}", exported.verdicts);
        // Every move stays; the promotion names no verdict left out.
        let promoted: Vec<_> = local
            .champion_changes
            .iter()
            .map(|c| {
                let mut c = c.clone();
                c.verdict_id = None;
                c
            })
            .collect();
        assert!(
            local
                .champion_changes
                .iter()
                .any(|c| c.verdict_id.is_some())
        );
        assert_eq!(exported.champion_changes, promoted);
        let board = fx
            .exported(|src, b| board_export(src, "digits", &opts(), b))
            .unwrap();
        assert!(board.experiment.last_verdict.is_none());
        for arm in &board.arms {
            assert!(
                arm.verdict.is_none() && arm.headline.is_none(),
                "{}",
                arm.arm
            );
        }
        // The trials stay: their jobs are open.
        assert_eq!(arm(&board, "conv").trials.len(), 3);
    }

    /// E7: a scorecard diff shows no scorecard, value or row of a side whose
    /// checkpoint the boundary withholds; it keeps the model for the export's
    /// redaction, and the sides are not comparable. The other side is shown.
    #[test]
    fn a_scorecard_diff_export_clears_a_withheld_side() {
        for (withheld, champion_side) in [(CHAMPION, true), (CTRL, false)] {
            let fx = ExportFixture::new(&[], &[withheld]);
            let local = scorecard_diff(&fx.src, "digits", "ctrl", &opts())
                .unwrap()
                .unwrap();
            assert!(local.champion_scorecard.is_some() && local.challenger_scorecard.is_some());
            assert!(local.rows.iter().any(|r| r.champion.is_some()));
            assert!(local.rows.iter().any(|r| r.challenger.is_some()));
            let diff = fx
                .exported(|src, b| scorecard_diff_export(src, "digits", "ctrl", &opts(), b))
                .unwrap();
            assert!(!diff.comparable && diff.mismatches.is_empty(), "{diff:?}");
            assert!(diff.rows.iter().all(|r| r.delta.is_none()), "{diff:?}");
            let model = format!("sha256:{}", hash(withheld));
            if champion_side {
                // Named, for the redaction to show as withheld.
                assert_eq!(diff.champion_model.as_deref(), Some(model.as_str()));
                assert!(diff.champion_scorecard.is_none());
                assert!(diff.rows.iter().all(|r| r.champion.is_none()), "{diff:?}");
                assert_eq!(diff.challenger_model, local.challenger_model);
                assert_eq!(diff.challenger_scorecard, local.challenger_scorecard);
                assert!(diff.rows.iter().any(|r| r.challenger.is_some()));
            } else {
                // No challenger at all.
                assert!(diff.challenger_model.is_none() && diff.challenger_scorecard.is_none());
                assert!(diff.rows.iter().all(|r| r.challenger.is_none()), "{diff:?}");
                assert_eq!(diff.champion_scorecard, local.champion_scorecard);
                assert!(diff.rows.iter().any(|r| r.champion.is_some()));
                // The board's trial still reads as scored, with no scorecard.
                let board = fx
                    .exported(|src, b| board_export(src, "digits", &opts(), b))
                    .unwrap();
                let trial = &arm(&board, "ctrl").trials[0];
                assert_eq!(trial.state, TrialState::Scored);
                assert!(
                    trial.scored.is_none() && trial.headline.is_none(),
                    "{trial:?}"
                );
                let text = serde_json::to_string(&board).unwrap();
                assert!(!text.contains("e2e2e2e2"), "{text}");
            }
            // A row only the withheld side has is gone.
            assert!(diff.rows.len() <= local.rows.len());
            let text = serde_json::to_string(&diff).unwrap();
            assert!(!text.contains(if champion_side {
                "e1e1e1e1"
            } else {
                "e2e2e2e2"
            }));
        }
    }

    /// A scorecard whose eval job the boundary withholds is left out though
    /// its checkpoint is open, with every verdict that lists it: the
    /// champion's, which the champion's eval job measured, and a trial's,
    /// which another trial's eval job measured (a config rescore). With
    /// that job open, both are shown.
    #[test]
    fn an_export_leaves_out_a_scorecard_whose_eval_job_the_boundary_withholds() {
        // No promotion: the champion is c0, which e0 scores.
        let unpromoted = |ledger: String| -> String {
            ledger
                .lines()
                .filter(|l| !l.contains("\"cause\":\"promote\""))
                .map(|l| format!("{l}\n"))
                .collect()
        };
        let open = ExportFixture::with_ledger(&[], &[], unpromoted);
        let fx = ExportFixture::with_ledger(&[CHAMPION_EVAL_JOB], &[], unpromoted);
        assert!(!fx.exported(|_, b| b.allows(Subject::Job(CHAMPION_EVAL_JOB))));
        let diff_of = |fx: &ExportFixture| {
            fx.exported(|src, b| scorecard_diff_export(src, "digits", "ctrl", &opts(), b))
                .unwrap()
        };
        let verdicts_of = |fx: &ExportFixture| {
            fx.exported(|src, b| verdicts_export(src, "digits", &opts(), b))
                .unwrap()
        };
        let shown = diff_of(&open);
        assert_eq!(shown.champion_scorecard, Some(id("e0")));
        assert!(shown.comparable && shown.rows.iter().any(|r| r.champion.is_some()));
        assert_eq!(verdict_ids(&verdicts_of(&open)), [id("d2"), id("d1")]);
        let diff = diff_of(&fx);
        assert_eq!(diff.champion_model, Some(id(FIRST_CHAMPION)), "named");
        assert!(
            diff.champion_scorecard.is_none() && !diff.comparable,
            "{diff:?}"
        );
        assert!(diff.rows.iter().all(|r| r.champion.is_none()), "{diff:?}");
        assert_eq!(diff.challenger_scorecard, shown.challenger_scorecard);
        let verdicts = verdicts_of(&fx);
        assert!(verdicts.verdicts.is_empty(), "{:?}", verdicts.verdicts);
        let board = fx
            .exported(|src, b| board_export(src, "digits", &opts(), b))
            .unwrap();
        assert!(board.experiment.last_verdict.is_none());
        assert!(board.arms.iter().all(|a| a.verdict.is_none()));
        let text = [
            serde_json::to_string(&diff).unwrap(),
            serde_json::to_string(&verdicts).unwrap(),
            serde_json::to_string(&board).unwrap(),
        ]
        .concat();
        for withheld in ["e0e0e0e0", "d1d1d1d1", "d2d2d2d2", "0.875", "12.0"] {
            assert!(!text.contains(withheld), "{withheld} in {text}");
        }

        // `conv`'s scorecard, recorded by a rescore's eval job.
        let rescore = "20261201-104000-000000009";
        let rescored = |ledger: String| {
            let from = format!("\"provenance\":{{\"eval_job_id\":\"{CONV_EVAL_JOB}\"}}");
            assert_eq!(ledger.matches(&from).count(), 1);
            ledger.replace(
                &from,
                &format!("\"provenance\":{{\"eval_job_id\":\"{rescore}\"}}"),
            )
        };
        let conv_of = |tenant: &str| {
            let fx = ExportFixture::with_ledger(&[], &[], rescored);
            fx.index(&[(rescore, tenant)]);
            let board = fx
                .exported(|src, b| board_export(src, "digits", &opts(), b))
                .unwrap();
            (arm(&board, "conv").trials[0].clone(), verdicts_of(&fx))
        };
        let (trial, verdicts) = conv_of("default");
        assert_eq!(trial.scored, Some(id("e1")));
        assert_eq!(verdict_ids(&verdicts), [id("d2"), id("d1")]);
        let (trial, verdicts) = conv_of("clinical/icu");
        assert_eq!(trial.state, TrialState::Scored, "its own jobs are open");
        assert!(
            trial.scored.is_none() && trial.headline.is_none(),
            "{trial:?}"
        );
        assert_eq!(verdict_ids(&verdicts), [id("d2")], "d1 lists e1");

        // The same measurement recorded again by the withheld job is the
        // same scorecard: its open record shows it.
        let twice = |ledger: String| {
            let line = ledger
                .lines()
                .find(|l| l.contains("\"kind\":\"scorecard_recorded\"") && l.contains(&id("e1")))
                .unwrap()
                .replace(CONV_EVAL_JOB, rescore);
            ledger + &line + "\n"
        };
        let fx = ExportFixture::with_ledger(&[], &[], twice);
        fx.index(&[(rescore, "clinical/icu")]);
        let board = fx
            .exported(|src, b| board_export(src, "digits", &opts(), b))
            .unwrap();
        assert_eq!(arm(&board, "conv").trials[0].scored, Some(id("e1")));
        assert_eq!(verdict_ids(&verdicts_of(&fx)), [id("d2"), id("d1")]);
    }

    /// A verdict that names a seed of a trial the boundary withholds is left
    /// out, though it lists no scorecard of it: one that rejects an arm for
    /// a seed that diverged.
    #[test]
    fn an_export_leaves_out_a_verdict_drawn_from_a_withheld_trial() {
        let diverged = verdict_line(
            "d3",
            "wide",
            "f3",
            FIRST_CHAMPION,
            &["e0"],
            &[],
            r#"[{"seed":0,"seed_index":0,"outcome":"diverged"}]"#,
            r#"{"reject":{"reasons":[{"diverged":{"seed":0}}]}}"#,
        );
        let fixture = |clinical: &[&str]| {
            let line = diverged.clone();
            ExportFixture::with_ledger(clinical, &[], move |ledger| ledger + &line)
        };
        let local = fixture(&[]);
        let local = verdicts(&local.src, "digits", &opts()).unwrap().unwrap();
        assert!(verdict_ids(&local).contains(&id("d3").as_str()), "parsed");
        let open = fixture(&[]);
        let shown = open
            .exported(|src, b| verdicts_export(src, "digits", &opts(), b))
            .unwrap();
        assert_eq!(verdict_ids(&shown), [id("d2"), id("d1"), id("d3")]);
        let board = open
            .exported(|src, b| board_export(src, "digits", &opts(), b))
            .unwrap();
        assert_eq!(
            arm(&board, "wide")
                .verdict
                .as_ref()
                .map(|v| v.verdict_id.as_str()),
            Some(id("d3").as_str())
        );

        let fx = fixture(&[WIDE_TRAIN_JOB]);
        let board = fx
            .exported(|src, b| board_export(src, "digits", &opts(), b))
            .unwrap();
        let wide = arm(&board, "wide");
        assert!(wide.trials.iter().all(|t| t.trial_id != "digits.wide.s0"));
        assert!(
            wide.verdict.is_none() && wide.headline.is_none(),
            "{wide:?}"
        );
        assert_ne!(
            board
                .experiment
                .last_verdict
                .as_ref()
                .map(|v| v.verdict_id.as_str()),
            Some(id("d3").as_str())
        );
        let verdicts = fx
            .exported(|src, b| verdicts_export(src, "digits", &opts(), b))
            .unwrap();
        assert_eq!(verdict_ids(&verdicts), [id("d2"), id("d1")]);
        let text = serde_json::to_string(&board).unwrap();
        assert!(!text.contains("d3d3d3d3"), "{text}");
    }

    /// A trial is judged by its own jobs. A new revision's trial, which
    /// reuses the id of an old revision's trial whose job the boundary
    /// withholds, is shown with its scorecard and its verdict; the old one
    /// and its verdict are not.
    #[test]
    fn an_export_judges_a_trial_by_its_own_revision() {
        let train = "20261202-100000-000000010";
        let eval = "20261202-100000-000000011";
        let mut extra = format!(
            concat!(
                "{{\"kind\":\"arm_created\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122001,\"arm\":\"ctrl\",\"revision\":2,\"control\":true,\"parent\":{{\"reference\":\"@champion\"}},\"config_fingerprint\":\"{f4}\",\"hypothesis\":\"again\",\"author\":{{\"kind\":\"user\",\"id\":\"ana\"}},\"resolved\":{{\"schema\":\"blut.arm-resolved/v1\",\"exp\":\"digits\",\"arm\":\"ctrl\",\"target_id\":\"recipe:train_digits\",\"args\":{{}},\"fingerprint\":\"{f4}\",\"parent\":{{\"reference\":\"@champion\"}},\"target\":{{\"recipe\":\"train_digits\",\"model_stage\":\"train\",\"trial\":{{\"seed_arg\":\"seed\"}}}}}}}}\n",
                "{{\"kind\":\"trial_queued\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122002,\"arm\":\"ctrl\",\"trial_id\":\"digits.ctrl.s0\",\"seed\":0,\"seed_index\":0,\"purpose\":\"challenger\",\"config_fingerprint\":\"{f4}\",\"projected_gpu_ms\":600000,\"approval\":\"granted\",\"suite_hash\":\"{s}\"}}\n",
                "{{\"kind\":\"trial_started\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122003,\"trial_id\":\"digits.ctrl.s0\",\"attempt\":1,\"job_id\":\"{train}\",\"role\":\"train\",\"host\":\"gpu-1\",\"reserved_gpu_ms\":3600000,\"ceiling_ms\":0}}\n",
                "{{\"kind\":\"trial_ended\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122004,\"trial_id\":\"digits.ctrl.s0\",\"attempt\":1,\"job_id\":\"{train}\",\"role\":\"train\",\"outcome\":\"completed\",\"gpu_ms\":1000,\"wall_ms\":1000}}\n",
                "{{\"kind\":\"trial_started\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122005,\"trial_id\":\"digits.ctrl.s0\",\"attempt\":1,\"job_id\":\"{eval}\",\"role\":\"eval\",\"host\":\"gpu-1\",\"reserved_gpu_ms\":3600000,\"ceiling_ms\":0}}\n",
                "{{\"kind\":\"scorecard_recorded\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122006,\"scorecard_id\":\"{e3}\",\"scorecard\":{{\"schema\":\"blut.scorecard/v2\",\"experiment\":\"digits\",\"tenant\":\"default\",\"subject\":{{\"trial\":{{\"arm\":\"ctrl\",\"trial_id\":\"digits.ctrl.s0\",\"seed\":0,\"seed_index\":0,\"run_uid\":\"{train}\",\"model_id\":\"{b1}\",\"config_fingerprint\":\"{f4}\"}}}},\"suite_hash\":\"{s}\",\"metrics\":{{\"accuracy\":{{\"value\":0.5,\"status\":\"measured\",\"n\":1000,\"aggregate\":\"mean\"}}}},\"provenance\":{{\"eval_job_id\":\"{eval}\"}}}}}}\n",
                "{{\"kind\":\"trial_ended\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122007,\"trial_id\":\"digits.ctrl.s0\",\"attempt\":1,\"job_id\":\"{eval}\",\"role\":\"eval\",\"outcome\":\"completed\",\"gpu_ms\":1000,\"wall_ms\":1000,\"scorecard_id\":\"{e3}\"}}\n",
            ),
            f4 = id("f4"),
            s = id("5a"),
            e3 = id("e3"),
            b1 = id("b1"),
            train = train,
            eval = eval,
        );
        extra.push_str(&verdict_line(
            "d4",
            "ctrl",
            "f4",
            CHAMPION,
            &[],
            &["e3"],
            &format!(
                r#"[{{"seed":0,"seed_index":0,"outcome":"completed","scorecard_id":"{}"}}]"#,
                id("e3")
            ),
            r#""reported""#,
        ));
        let fixture = |clinical: &[&str]| {
            let extra = extra.clone();
            let fx = ExportFixture::with_ledger(clinical, &[], move |ledger| ledger + &extra);
            fx.index(&[(train, "default"), (eval, "default")]);
            fx
        };
        let board_of = |fx: &ExportFixture, opts: &ViewOptions| {
            fx.exported(|src, b| board_export(src, "digits", opts, b))
                .unwrap()
        };
        let open = fixture(&[]);
        let shown = board_of(&open, &opts());
        let trials = &arm(&shown, "ctrl").trials;
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0].scored, Some(id("e3")));
        assert!(trials[0].headline.is_some());

        // The OLD revision's eval job withheld.
        let fx = fixture(&[CTRL_EVAL_JOB]);
        assert!(
            fx.exported(|_, b| Ok(b.allows(Subject::Job(train))? && b.allows(Subject::Job(eval))?))
        );
        let board = board_of(&fx, &opts());
        let ctrl = arm(&board, "ctrl");
        assert_eq!(
            ctrl.trials, *trials,
            "the new revision's trial is unrelated"
        );
        assert_eq!(
            ctrl.verdict.as_ref().map(|v| v.verdict_id.as_str()),
            Some(id("d4").as_str())
        );
        // Every revision: the old revision's trial is not shown.
        let every = board_of(&fx, &opts().with_all_revisions(true));
        assert_eq!(arm(&every, "ctrl").trials, *trials);
        assert_eq!(
            arm(&board_of(&open, &opts().with_all_revisions(true)), "ctrl")
                .trials
                .len(),
            2
        );
        let verdicts = fx
            .exported(|src, b| verdicts_export(src, "digits", &opts(), b))
            .unwrap();
        assert_eq!(verdict_ids(&verdicts), [id("d1"), id("d4")], "d2 lists e2");
    }

    /// A preflight any of whose jobs the boundary withholds is left out of
    /// an export: its outcome on the arm, and the refusal of a trial for its
    /// failure, whose text names its codes. A refusal drawn from a newer
    /// preflight the boundary allows is shown.
    #[test]
    fn an_export_leaves_out_a_preflight_whose_job_the_boundary_withholds() {
        let old = "20261201-100050-000000020";
        let new = "20261201-100060-000000021";
        let preflight = |job: &str, at: u32| {
            format!(
                concat!(
                    "{{\"kind\":\"preflight_recorded\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":{at},",
                    "\"by\":\"ana\",\"arm\":\"conv\",\"config_fingerprint\":\"{f1}\",",
                    "\"suite_hash\":\"{s}\",\"outcome\":\"failed\",\"job_ids\":[\"{job}\"],",
                    "\"host\":\"gpu-1\",\"gpu_ms\":0}}\n"
                ),
                at = at,
                f1 = id("f1"),
                s = id("5a"),
                job = job,
            )
        };
        let refused = |code: &str| {
            format!(
                concat!(
                    "{{\"kind\":\"trial_queued\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122200,",
                    "\"arm\":\"conv\",\"trial_id\":\"digits.conv.s3\",\"seed\":3,\"seed_index\":3,",
                    "\"purpose\":\"challenger\",\"config_fingerprint\":\"{f1}\",",
                    "\"projected_gpu_ms\":600000,\"approval\":\"granted\",\"suite_hash\":\"{s}\"}}\n",
                    "{{\"kind\":\"trial_refused\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122201,",
                    "\"trial_id\":\"digits.conv.s3\",\"reason\":{{\"preflight\":{{\"codes\":[\"{code}\"]}}}}}}\n"
                ),
                f1 = id("f1"),
                s = id("5a"),
                code = code,
            )
        };
        // The fixture's `conv` preflight failed, run by `old`; a trial was
        // refused for it; and, in `newer`, a newer preflight run by `new`
        // failed too, before the refusal.
        let fixture = |clinical: &str, newer: bool| {
            let fx = ExportFixture::with_ledger(&[], &[], move |ledger| {
                let mut out = String::new();
                for line in ledger.lines() {
                    if line.contains("\"kind\":\"preflight_recorded\"") {
                        out.push_str(&preflight(old, 1_796_119_220));
                    } else {
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                if newer {
                    out.push_str(&preflight(new, 1_796_122_100));
                }
                out + &refused(if newer { "E002" } else { "E001" })
            });
            fx.index(&[(old, clinical), (new, "default")]);
            fx
        };
        let conv_of = |fx: &ExportFixture| {
            let board = fx
                .exported(|src, b| board_export(src, "digits", &opts(), b))
                .unwrap();
            arm(&board, "conv").clone()
        };
        let state_of = |conv: &ArmRow| {
            conv.trials
                .iter()
                .find(|t| t.trial_id == "digits.conv.s3")
                .map(|t| t.state)
        };
        let failed = Some(blut_types::experiment::PreflightOutcome::Failed);
        let open = fixture("default", false);
        let conv = conv_of(&open);
        assert_eq!(conv.preflight, failed);
        assert_eq!(
            conv.reason.as_deref(),
            Some("refused: the preflight failed (E001)")
        );
        assert_eq!(state_of(&conv), Some(TrialState::Refused));

        let fx = fixture("clinical/icu", false);
        let conv = conv_of(&fx);
        assert!(
            conv.preflight.is_none() && conv.reason.is_none(),
            "{conv:?}"
        );
        assert_eq!(state_of(&conv), Some(TrialState::Queued));
        let text = serde_json::to_string(&conv).unwrap();
        assert!(!text.contains("E001") && !text.contains(old), "{text}");

        // A refusal drawn from the newer preflight, which is open.
        let fx = fixture("clinical/icu", true);
        let conv = conv_of(&fx);
        assert_eq!(conv.preflight, failed);
        assert_eq!(
            conv.reason.as_deref(),
            Some("refused: the preflight failed (E002)")
        );
        assert_eq!(state_of(&conv), Some(TrialState::Refused));
    }

    #[test]
    fn arm_state_precedence() {
        use ArmStatus as A;
        use TrialState as T;
        type Case<'a> = (bool, Option<ArmStatus>, bool, &'a [TrialState], ArmStatus);
        let cases: &[Case<'_>] = &[
            (true, Some(A::Rejected), true, &[T::Running], A::Promoted),
            (false, Some(A::Rejected), true, &[T::Running], A::Rejected),
            (false, Some(A::Killed), false, &[T::Queued], A::Killed),
            (false, Some(A::Parked), false, &[], A::Parked),
            (false, Some(A::Withdrawn), false, &[], A::Withdrawn),
            (false, None, true, &[T::Running, T::Scoring], A::Scored),
            (false, None, false, &[T::Running, T::Scoring], A::Scoring),
            (false, None, false, &[T::Scored, T::Failed], A::Scoring),
            (false, None, false, &[T::Queued, T::Running], A::Running),
            (false, None, false, &[T::Unknown], A::Running),
            (
                false,
                None,
                false,
                &[T::AwaitingApproval, T::Held],
                A::Queued,
            ),
            (false, None, false, &[T::Paused], A::Queued),
            (
                false,
                None,
                false,
                &[T::AwaitingApproval],
                A::AwaitingApproval,
            ),
            (false, None, false, &[T::Failed, T::Stopped], A::Ended),
            (false, None, false, &[], A::Draft),
        ];
        for (promoted, closed, verdict, trials, want) in cases {
            assert_eq!(
                arm_status(*promoted, *closed, *verdict, trials),
                *want,
                "{promoted} {closed:?} {verdict} {trials:?}"
            );
        }
        assert_eq!(closed_status(ArmState::Revived), None);
        assert_eq!(closed_status(ArmState::Killed), Some(A::Killed));
    }

    #[test]
    fn short_ids_drop_the_prefix() {
        assert_eq!(short_id("sha256:0a1b2c3d4e5f6a7b"), "0a1b2c3d4e5f");
        assert_eq!(short_id("abc"), "abc");
    }

    #[test]
    fn refusals_read_as_sentences() {
        let budget = TrialRefusal::Budget {
            projected_gpu_ms: 7_200_000,
            remaining_gpu_ms: 60_000,
        };
        assert_eq!(
            refusal_text(&budget),
            "refused: needs 2h00m of GPU time, 1m00s left in the budget"
        );
        assert_eq!(
            refusal_text(&TrialRefusal::Preflight {
                codes: vec!["E001".into(), "E002".into()]
            }),
            "refused: the preflight failed (E001, E002)"
        );
    }
}
