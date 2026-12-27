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
//! boundary ([`ExportBoundary`], docs/EXPORT_BOUNDARY.md §8) and returns the
//! view typed (`blut_types::cloud::experiment`): admitted ids, code words,
//! names, measures and aggregates of admitted rows, digests and fixed text.
//! Before anything is drawn from the experiment it leaves out (`withhold`)
//! a trial any of whose jobs the boundary withholds (with its refusals and
//! every scorecard its jobs recorded), a scorecard whose checkpoint, eval
//! job or training run it withholds, that names no eval job, or that is
//! marked restricted (drawn from a marked line, or with no mark), a verdict
//! whose champion it withholds, that cites a scorecard the export does not
//! show (one left out, or one the ledger holds no record of) or that is
//! drawn from a trial left out, a move of the champion to a checkpoint it
//! withholds, and a preflight whose job it withholds (with the refusals
//! drawn from it). So no row, state, count or sum of an export counts them:
//! the champion, an arm's promotion and the curves' champion arm are drawn
//! from the moves shown.
//! An export names no hypothesis, reason, verdict sentence, host, phase,
//! hold, tracker link or refusal amount, and counts nothing it leaves out.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use blut_types::admission::{HoldKind, HoldReason};
use blut_types::cloud::experiment::{self as cloud, Worded as _};
use blut_types::cloud::{Admitted, Agg, Digest, Fingerprinted, Measure, Name, Number};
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
use crate::export::token::{self, Open};
use crate::export::{Admissible, ExportBoundary, Subject};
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
    let ledger = fold_experiments(&read, &shown);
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

/// [`list`] for an export: [`ViewOptions::export`] whatever `opts` says, each
/// experiment drawn only from what `boundary` lets it show (module docs),
/// typed. An experiment it leaves out is not counted.
pub fn list_export(
    src: &Sources,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<cloud::ExpList<OpenIds>> {
    let opts = exported(opts);
    let read = read_ledger(src)?;
    let shown: Vec<&ExperimentDeclared> = declarations(&read)
        .into_iter()
        .filter(|d| seen(&d.tenant, &opts) == Seen::Shown)
        .collect();
    let ledger = fold_judged(&read, &shown, Some(boundary))?;
    let registry = Registry::open(&src.registry_db)?;
    let mut experiments = Vec::new();
    for f in &ledger.folds {
        let facts = Typer::new(boundary, &f.declared.tenant);
        experiments.extend(typed_summary(&facts, f, &registry)?);
    }
    Ok(cloud::ExpList { experiments })
}

/// The board of experiment `exp`: its champion, policy, budget, arms and
/// trials. `None` when there is no such experiment the options show.
pub fn board(src: &Sources, exp: &str, opts: &ViewOptions) -> Result<Option<ExpBoard>> {
    on_board(src, exp, opts, None, |b| {
        let f = b.ctx.f;
        let arms = f
            .arm_order
            .iter()
            .filter_map(|name| f.arms.get(name))
            .filter(|arm| !arm.revisions.is_empty())
            .map(|arm| arm_row(&b.ctx, arm, &b.registry))
            .collect::<Result<Vec<_>>>()?;
        let policy: Vec<PolicyRow> = f
            .declared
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
        Ok(ExpBoard::new(b.now_ms, summary(f, &b.registry)?, budget(f))
            .with_policy(policy)
            .with_arms(arms)
            .with_queue_error(b.queue_error.clone())
            .with_ledger_malformed(b.read.malformed as u64)
            .with_ledger_unknown(b.read.unknown as u64))
    })
}

/// [`board`] for an export, drawn only from what `boundary` lets it show
/// (module docs), typed: a trial it withholds has no row, and no arm's
/// state, the budget or the count of live trials counts it.
pub fn board_export(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<cloud::ExpBoard<OpenIds>>> {
    let built = on_board(src, exp, &exported(opts), Some(boundary), |b| {
        typed_board(boundary, b)
    })?;
    Ok(built.flatten())
}

/// What a board is drawn from.
struct Board<'c, 'a> {
    ctx: Ctx<'c, 'a>,
    registry: Registry,
    now_ms: u64,
    queue_error: Option<String>,
    read: &'a ExpLedgerRead,
}

/// `draw` over the board of `exp`, its experiment folded ([`fold_judged`])
/// and joined to the host queue when a trial has a job the ledger has not
/// seen end. `None` when there is no such experiment the options show.
fn on_board<T>(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
    draw: impl FnOnce(&Board<'_, '_>) -> Result<T>,
) -> Result<Option<T>> {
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
    let board = Board {
        ctx: Ctx {
            f,
            queue: queue.as_ref(),
            links: &ledger.links,
            opts,
        },
        registry: Registry::open(&src.registry_db)?,
        now_ms,
        queue_error,
        read: &read,
    };
    draw(&board).map(Some)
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
    Ok(curves_in(src, exp, arm, metric, opts, None)?.map(|(_, set)| set))
}

/// [`curves`] for an export: only the trials `boundary` lets it show
/// (module docs), typed.
pub fn curves_export(
    src: &Sources,
    exp: &str,
    arm: &str,
    metric: Option<&str>,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<cloud::CurveSet<OpenIds>>> {
    let Some((tenant, set)) = curves_in(src, exp, arm, metric, &exported(opts), Some(boundary))?
    else {
        return Ok(None);
    };
    typed_curves(&Typer::new(boundary, &tenant), &set)
}

/// [`curves`], and the experiment's tenant.
fn curves_in(
    src: &Sources,
    exp: &str,
    arm: &str,
    metric: Option<&str>,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<(String, CurveSet)>> {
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
                judge.is_some(),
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
    Ok(Some((
        declared.tenant.clone(),
        CurveSet::new(&declared.experiment, arm, metrics, series).with_champion_arm(champion_arm),
    )))
}

/// The scorecard of `arm`'s checkpoint that can be promoted (its first seed)
/// beside the champion's. `None` when the experiment or the arm is absent.
pub fn scorecard_diff(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
) -> Result<Option<ScorecardDiff>> {
    Ok(scorecard_diff_in(src, exp, arm, opts, None)?.map(|(_, diff)| diff))
}

/// [`scorecard_diff`] for an export (module docs), typed: a side whose
/// checkpoint `boundary` withholds, or whose scorecard it withholds (the
/// eval job that measured it, or the run that trained it), has no model, no
/// scorecard, no value and no row of its own, and the two are not
/// comparable. A trial `boundary` withholds is no challenger.
pub fn scorecard_diff_export(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<cloud::ScorecardDiff<OpenIds>>> {
    let Some((tenant, diff)) = scorecard_diff_in(src, exp, arm, &exported(opts), Some(boundary))?
    else {
        return Ok(None);
    };
    typed_diff(&Typer::new(boundary, &tenant), &diff)
}

/// [`scorecard_diff`], and the experiment's tenant.
fn scorecard_diff_in(
    src: &Sources,
    exp: &str,
    arm: &str,
    opts: &ViewOptions,
    judge: Option<&ExportBoundary<'_>>,
) -> Result<Option<(String, ScorecardDiff)>> {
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
    Ok(Some((
        declared.tenant.clone(),
        ScorecardDiff::new(&declared.experiment, arm, comparable, rows)
            .with_champion_model(champion_model.map(str::to_string))
            .with_champion_scorecard(champion.map(|(id, _)| id.to_string()))
            .with_challenger_model(challenger.map(|(_, c)| c.subject.model_id().to_string()))
            .with_challenger_scorecard(challenger.map(|(id, _)| id.to_string()))
            .with_mismatches(mismatches),
    )))
}

/// Every verdict of experiment `exp` and every move of its model's
/// `@champion`, oldest first. `None` when there is no such experiment.
pub fn verdicts(src: &Sources, exp: &str, opts: &ViewOptions) -> Result<Option<VerdictHistory>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_experiments(&read, &[declared]);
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
    let moves = f.moves.iter().map(|(_, c)| change_row(c)).collect();
    Ok(Some(VerdictHistory::new(
        &declared.experiment,
        entries,
        moves,
    )))
}

/// [`verdicts`] for an export (module docs), typed: no verdict whose
/// champion `boundary` withholds, that is computed from a scorecard it
/// withholds, or that names a seed of a trial it withholds; no move of the
/// champion to a checkpoint it withholds, and none naming a verdict left
/// out.
pub fn verdicts_export(
    src: &Sources,
    exp: &str,
    opts: &ViewOptions,
    boundary: &ExportBoundary<'_>,
) -> Result<Option<cloud::VerdictHistory<OpenIds>>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, &exported(opts))? else {
        return Ok(None);
    };
    let ledger = fold_judged(&read, &[declared], Some(boundary))?;
    typed_verdicts(&Typer::new(boundary, &declared.tenant), &ledger.folds[0])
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
            withhold(read, f, boundary)?;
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
///   same id is not it. Its refusals, the scorecards of the checkpoints its
///   jobs trained, and every scorecard its jobs' ends name, whatever their
///   subject (a champion eval's), go with it;
/// - a scorecard the boundary withholds a part of: its checkpoint, the eval
///   job that measured it, or the run that trained a trial's checkpoint; one
///   that names no eval job, whose producer is not known; and one drawn from
///   a status line or track record marked restricted, or whose record has
///   no mark (`provenance.restricted`, §9). A trial it scored still reads as
///   scored, without it;
/// - a verdict whose champion the boundary withholds, that cites a
///   scorecard the fold does not show (one that went, and one the ledger
///   holds no record of: a kind a newer writer added, a line that does not
///   parse), or that names a seed of a trial that went (one that rejects an
///   arm for a seed that diverged or stopped early lists no scorecard of
///   it): its sentence is drawn from them;
/// - a move of the champion to a checkpoint the boundary withholds, and one
///   that rests on a verdict the export of the experiment that wrote it
///   does not show (one it leaves out, and one the ledger holds no record
///   of: [`withhold_moves`]): the champion, an arm's promotion, the curves'
///   champion arm, the changes listed and a verdict's staleness are drawn
///   from the moves shown, and a move shown from such a checkpoint reads as
///   the move from the champion shown before it ([`typed_change`]);
/// - a preflight any of whose jobs the boundary withholds, and a refusal
///   for a failed preflight that may be drawn from it: the refusal names the
///   codes of the newest preflight of the trial's config on a suite and a
///   host before it, and which host is not recorded, so any.
///
/// A job is shown when the export may name it
/// ([`crate::export::cloud::admit_run`]).
fn withhold<'a>(
    read: &'a ExpLedgerRead,
    f: &mut Fold<'a>,
    boundary: &ExportBoundary<'_>,
) -> Result<()> {
    let judged = withhold_records(f, boundary)?;
    withhold_moves(read, f, judged, boundary)
}

/// The verdicts of one experiment's export, by id: those it shows, and
/// those of which it leaves a record out.
struct VerdictsJudged<'a> {
    shown: BTreeSet<&'a str>,
    out: BTreeSet<&'a str>,
}

impl VerdictsJudged<'_> {
    /// Whether a move may rest on the verdict `id`: the export shows a
    /// record of it and leaves none out. One the ledger holds no record of
    /// (a kind a newer writer added, a line that does not parse) backs
    /// nothing.
    fn backs(&self, id: &str) -> bool {
        self.shown.contains(id) && !self.out.contains(id)
    }
}

/// Leave out of `f` the moves of the champion an export may not show
/// ([`withhold`]), once its verdicts are judged (`judged`):
///
/// - one to a checkpoint the boundary withholds;
/// - one that names a verdict the export of the experiment that wrote it
///   does not show ([`VerdictsJudged::backs`]): the move is that verdict's
///   outcome (a challenger beat the champion), drawn from what it was
///   computed from (docs/EXPORT_BOUNDARY.md §9). A move another experiment
///   of the same model wrote is judged by that experiment's export;
/// - one that names no verdict (a rollback, a re-pin, a move outside
///   `blut exp`) back to a checkpoint such a move moved to: it says the
///   checkpoint was the champion.
///
/// What is drawn from the moves is drawn from those left (an allowlist):
/// the registry's `@champion` pointer is shown only at the checkpoint the
/// newest move left moved to ([`Shown::champion_at`], [`typed_champion`]),
/// and a move left moved from the checkpoint the move left before it moved
/// to ([`typed_change`]).
fn withhold_moves<'a>(
    read: &'a ExpLedgerRead,
    f: &mut Fold<'a>,
    judged: VerdictsJudged<'a>,
    boundary: &ExportBoundary<'_>,
) -> Result<()> {
    let (tenant, experiment) = (f.declared.tenant.as_str(), f.declared.experiment.as_str());
    // The verdicts of the other experiments the moves name, judged once.
    let mut others: BTreeMap<&'a str, Option<VerdictsJudged<'a>>> = BTreeMap::new();
    let mut out: BTreeSet<&'a str> = BTreeSet::new();
    let mut moves = Vec::with_capacity(f.moves.len());
    for (pos, c) in std::mem::take(&mut f.moves) {
        let to = c.to.model_id.as_str();
        if !boundary.allows(Subject::Hash(to))? {
            continue;
        }
        let backed = match c.verdict_id.as_deref() {
            None => !out.contains(to),
            Some(id) if c.tenant == tenant && c.experiment == experiment => judged.backs(id),
            Some(id) => {
                if !others.contains_key(c.experiment.as_str()) {
                    let other = match declarations(read)
                        .into_iter()
                        .find(|d| d.tenant == c.tenant && d.experiment == c.experiment)
                    {
                        Some(declared) => {
                            let mut folded = fold_experiments(read, &[declared]);
                            Some(withhold_records(&mut folded.folds[0], boundary)?)
                        }
                        // No experiment declared it: nothing judges its verdicts.
                        None => None,
                    };
                    others.insert(c.experiment.as_str(), other);
                }
                others[c.experiment.as_str()]
                    .as_ref()
                    .is_some_and(|other| other.backs(id))
            }
        };
        if !backed {
            out.insert(to);
            continue;
        }
        out.remove(to);
        moves.push((pos, c));
    }
    f.moves = moves;
    Ok(())
}

/// [`withhold`] of every record but the moves of the champion; the
/// verdicts it shows and leaves out, for [`withhold_moves`].
fn withhold_records<'a>(
    f: &mut Fold<'a>,
    boundary: &ExportBoundary<'_>,
) -> Result<VerdictsJudged<'a>> {
    let job_shown = |job: &str| -> Result<bool> {
        Ok(crate::export::cloud::admit_run(boundary, job)?.is_some())
    };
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
    // The scorecards the ends of those trials name.
    let mut ended_out: BTreeSet<&'a str> = BTreeSet::new();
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
            ended_out.extend(
                t.ends
                    .iter()
                    .filter_map(|&(_, e)| e.scorecard_id.as_deref()),
            );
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
        let producer = card.provenance.eval_job_id.trim();
        // Drawn from a line marked restricted, or whose mark is not known
        // (§9): its values stay on this machine.
        let shown = !card.provenance.restricted
            && !trained_out
            && !producer.is_empty()
            && !jobs_out.contains(producer)
            && !ended_out.contains(r.scorecard_id.as_str())
            && job_shown(producer)?
            && boundary.allows(Subject::Hash(card.subject.model_id()))?;
        if shown {
            cards.push(r);
        }
    }
    f.scorecards = cards;
    // The scorecards shown, by id. The same measurement recorded by another
    // job is the same scorecard: one record the boundary allows shows it.
    let cards_shown: BTreeSet<&str> = f
        .scorecards
        .iter()
        .map(|r| r.scorecard_id.as_str())
        .collect();

    let mut verdicts = Vec::with_capacity(f.verdicts.len());
    let mut verdicts_out = BTreeSet::new();
    for (pos, v) in std::mem::take(&mut f.verdicts) {
        let verdict = &v.verdict;
        let from_cards_shown = verdict
            .champion_scorecards
            .iter()
            .chain(&verdict.challenger_scorecards)
            .chain(verdict.seeds.iter().filter_map(|s| s.scorecard_id.as_ref()))
            .all(|id| cards_shown.contains(id.as_str()));
        let from_trials_out = verdict.seeds.iter().any(|s| {
            seeds_out.iter().any(|&(arm, fp, seed, first)| {
                arm == verdict.arm
                    && fp == verdict.config_fingerprint
                    && seed == s.seed
                    && first < pos
            })
        });
        if from_cards_shown
            && !from_trials_out
            && boundary.allows(Subject::Hash(&verdict.champion_model_id))?
        {
            verdicts.push((pos, v));
        } else {
            verdicts_out.insert(v.verdict_id.as_str());
        }
    }
    f.verdicts = verdicts;
    Ok(VerdictsJudged {
        shown: f
            .verdicts
            .iter()
            .map(|(_, v)| v.verdict_id.as_str())
            .collect(),
        out: verdicts_out,
    })
}

/// What an export of an experiment shows ([`withhold`]) of the scorecards
/// and verdicts a model card (`exp card`) draws from: the card shows no
/// other. It names records of one ledger read, not ids: the ledger may hold
/// two records under one id, and the export may show one and leave out the
/// other.
pub(crate) struct Shown<'a> {
    /// The scorecard records.
    cards: Vec<&'a ScorecardRecorded>,
    /// The verdict records, by their place in the ledger.
    verdicts: BTreeSet<usize>,
    /// The checkpoint the newest move of `@champion` the export shows
    /// moved to ([`withhold_moves`]).
    champion: Option<&'a str>,
}

impl Shown<'_> {
    /// Whether the export shows `card`, a record of the same read.
    pub(crate) fn card(&self, card: &ScorecardRecorded) -> bool {
        self.cards.iter().any(|shown| std::ptr::eq(*shown, card))
    }

    /// Whether the export shows the verdict at place `pos` of the ledger.
    pub(crate) fn verdict(&self, pos: usize) -> bool {
        self.verdicts.contains(&pos)
    }

    /// Whether the export may show that the model's `@champion` points at
    /// `hash`: only when the newest move it shows moved it there. A pointer
    /// no move shown accounts for (its move left out, missing from the
    /// ledger or unreadable) may be the outcome of a verdict withheld.
    pub(crate) fn champion_at(&self, hash: &str) -> bool {
        self.champion == Some(hash)
    }
}

/// [`Shown`] of `declared`, as `boundary` judges it.
pub(crate) fn shown<'a>(
    read: &'a ExpLedgerRead,
    declared: &'a ExperimentDeclared,
    boundary: &ExportBoundary<'_>,
) -> Result<Shown<'a>> {
    let mut ledger = fold_experiments(read, &[declared]);
    let f = &mut ledger.folds[0];
    withhold(read, f, boundary)?;
    Ok(Shown {
        cards: std::mem::take(&mut f.scorecards),
        verdicts: f.verdicts.iter().map(|&(pos, _)| pos).collect(),
        champion: f.moves.last().map(|&(_, c)| c.to.model_id.as_str()),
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

/// A move of the champion.
fn change_row(c: &ChampionChanged) -> ChampionChangeRow {
    ChampionChangeRow::new(c.at_unix, c.cause, &c.to.model_id)
        .with_from(c.from.as_ref().map(|r| r.model_id.clone()))
        .with_arm(c.to.arm.clone())
        .with_verdict_id(c.verdict_id.clone())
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
    let (gpu_limit, wall_limit, usd_limit) = budget_limits(f);
    BudgetView::new()
        .with_gpu_ms_limit(gpu_limit)
        .with_gpu_ms_spent(gpu)
        .with_gpu_ms_reserved(reserved)
        .with_wall_ms_limit(wall_limit)
        .with_wall_ms_spent(wall)
        .with_usd_micros_limit(usd_limit)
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
    let verdict = arm_verdict(f, arm.name, fp);
    let promoted = f
        .moves
        .last()
        .is_some_and(|(_, c)| c.to.arm.as_deref() == Some(arm.name));
    let closed = arm.disposition.and_then(|d| closed_status(d.state));
    let status = arm_status(promoted, closed, verdict.is_some(), &states);
    let reason = match (closed, arm.disposition) {
        (Some(_), Some(d)) => Some(d.reason.clone()),
        _ => refusal_of(f, arm.name, &all).map(refusal_text),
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

/// The newest verdict on config `fp` of `arm`.
fn arm_verdict<'f, 'a>(
    f: &'f Fold<'a>,
    arm: &str,
    fp: &str,
) -> Option<&'f (usize, &'a VerdictRecorded)> {
    f.verdicts
        .iter()
        .rev()
        .find(|(_, v)| v.verdict.arm == arm && v.verdict.config_fingerprint == fp)
}

/// Why the arm's newest refusal refused, when no trial of it started since.
fn refusal_of<'a>(f: &Fold<'a>, arm: &str, trials: &[&TrialFold<'_>]) -> Option<&'a TrialRefusal> {
    let last_start = trials
        .iter()
        .flat_map(|t| t.starts.last().map(|(pos, _)| *pos))
        .max();
    let &(pos, refused) = f
        .refusals
        .iter()
        .rev()
        .find(|(_, r)| parse_trial_id(&r.trial_id).is_some_and(|(_, a, _)| a == arm))?;
    (Some(pos) > last_start).then_some(&refused.reason)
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
    .with_scored(scored.map(str::to_string))
    .with_headline(scored.and_then(|id| headline_metric(f, id)))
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
/// from the index; a live one, or one the index lacks, from its log. For an
/// export (`exported`) no point is drawn from a line marked restricted, nor
/// from a row or record without the mark (docs/EXPORT_BOUNDARY.md §9).
fn job_curves(
    lineage: Option<&LineageDb>,
    job_dir: &Path,
    job_id: &str,
    node: u32,
    live: bool,
    wanted: &Option<Vec<String>>,
    exported: bool,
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
            let series = if exported {
                db.open_metric_series_node(job_id, i64::from(node), &name)?
            } else {
                db.metric_series_node(job_id, i64::from(node), &name)?
            };
            let points: Vec<CurvePoint> = series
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
            .is_none_or(|names| names.contains(&row.metric))
            && !(exported && row.restricted);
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

// ── the export forms, typed ─────────────────────────────────────────

/// The admitted ids an export of an experiment names
/// ([`cloud::Ids`]): jobs, checkpoints by hash, experiments and tenants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpenIds {}

impl cloud::Ids for OpenIds {
    type Job = Open<token::Job>;
    type Model = Open<token::Hash>;
    type Experiment = Open<token::Experiment>;
    type Tenant = Open<token::Tenant>;
}

/// A value an experiment's records hold, and what it is about: the
/// experiment's tenant, and the jobs and checkpoints it was drawn from.
pub(crate) struct Fact<'s, T> {
    about: Vec<Subject<'s>>,
    value: T,
}

impl<T> Admissible for Fact<'_, T> {
    fn subjects(&self) -> Vec<Subject<'_>> {
        self.about.clone()
    }
}

impl Fingerprinted for Fact<'_, &str> {
    /// A content id, without its `sha256:` prefix.
    fn fingerprint(&self) -> Option<&str> {
        Some(self.value.strip_prefix("sha256:").unwrap_or(self.value))
    }
}

/// What an export of one experiment may show of a value, asked of the
/// boundary: each value is admitted as a [`Fact`] about the experiment's
/// tenant and what it was drawn from.
pub(crate) struct Typer<'t, 'b> {
    boundary: &'t ExportBoundary<'b>,
    tenant: &'t str,
}

impl<'t, 'b> Typer<'t, 'b> {
    /// The values of an experiment of `tenant`.
    pub(crate) fn new(boundary: &'t ExportBoundary<'b>, tenant: &'t str) -> Self {
        Self { boundary, tenant }
    }

    fn fact<'s, T>(&self, about: &[Subject<'s>], value: T) -> Result<Option<Admitted<Fact<'s, T>>>>
    where
        't: 's,
    {
        let mut subjects = vec![Subject::Experiment {
            tenant: self.tenant,
        }];
        subjects.extend_from_slice(about);
        self.boundary.admit(Fact {
            about: subjects,
            value,
        })
    }

    /// `value`, drawn from `about`, as a measure.
    pub(crate) fn num<'s, T: Number>(
        &self,
        about: &[Subject<'s>],
        value: T,
    ) -> Result<Option<Measure<T>>>
    where
        't: 's,
    {
        Ok(self
            .fact(about, value)?
            .map(|row| row.measure(|fact| fact.value)))
    }

    /// [`num`](Self::num) of a value that may be absent.
    fn opt<'s, T: Number>(
        &self,
        about: &[Subject<'s>],
        value: Option<T>,
    ) -> Result<Option<Measure<T>>>
    where
        't: 's,
    {
        match value {
            Some(value) => self.num(about, value),
            None => Ok(None),
        }
    }

    /// The content id `id`, drawn from `about`: `None` unless it is a
    /// sha256 digest.
    pub(crate) fn digest<'s>(&self, about: &[Subject<'s>], id: &'s str) -> Result<Option<Digest>>
    where
        't: 's,
    {
        Ok(self.fact(about, id)?.and_then(|row| row.digest()))
    }

    /// Rows of `values`, each drawn from its subjects, that the boundary
    /// admits: what an aggregate is taken over.
    fn rows<'s, T>(
        &self,
        values: impl IntoIterator<Item = (Vec<Subject<'s>>, T)>,
    ) -> Result<Vec<Admitted<Fact<'s, T>>>>
    where
        't: 's,
    {
        let mut rows = Vec::new();
        for (about, value) in values {
            rows.extend(self.fact(&about, value)?);
        }
        Ok(rows)
    }

    fn job(&self, job: &str) -> Result<Option<Open<token::Job>>> {
        crate::export::cloud::admit_run(self.boundary, job)
    }

    fn model(&self, hash: &str) -> Result<Option<Open<token::Hash>>> {
        self.boundary.admit_hash(hash)
    }

    fn experiment(&self, name: &str) -> Option<Open<token::Experiment>> {
        self.boundary.admit_experiment(self.tenant, name)
    }

    /// `text` as a name of grammar `G` (an arm, a model, a recipe, a metric,
    /// a trial), when it holds no spelling of a record the boundary
    /// withholds, as an experiment's name may not (G1).
    pub(crate) fn name<G: blut_types::cloud::Grammar>(&self, text: &str) -> Option<Name<G>> {
        self.boundary.admit_name(text)
    }
}

/// The value of an `Option`, or, when there is none, `Ok(None)` from the
/// builder: what an export does not admit it does not build.
macro_rules! shown {
    ($value:expr) => {
        match $value {
            Some(value) => value,
            None => return Ok(None),
        }
    };
}

/// The jobs of a trial, as subjects.
fn trial_jobs<'a>(t: &TrialFold<'a>) -> Vec<Subject<'a>> {
    t.starts
        .iter()
        .map(|&(_, s)| Subject::Job(s.job_id.as_str()))
        .collect()
}

/// An experiment's summary, of its judged fold.
fn typed_summary(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
    registry: &Registry,
) -> Result<Option<cloud::ExpSummary<OpenIds>>> {
    let d = f.declared;
    let experiment = shown!(facts.experiment(&d.experiment));
    let tenant = shown!(facts.boundary.admit_tenant(&d.tenant));
    let arms = facts.rows(
        f.arms
            .values()
            .filter(|arm| {
                !arm.revisions.is_empty()
                    && facts.name::<blut_types::cloud::Ident>(arm.name).is_some()
            })
            .map(|_| (Vec::new(), true)),
    )?;
    let live = facts.rows(f.trials.iter().map(|t| {
        let state = t.ledger_state(f.scored(t).is_some());
        (trial_jobs(t), !is_final(state))
    }))?;
    let pointer = registry.pointer(&d.tenant, &d.model, CHAMPION_ALIAS)?;
    let last_verdict = match f.verdicts.last() {
        Some(&(pos, v)) => typed_brief(facts, f, pos, v)?,
        None => None,
    };
    Ok(Some(cloud::ExpSummary {
        experiment,
        tenant,
        model: facts.name(&d.model),
        recipe: facts.name(&d.recipe),
        declared_unix: shown!(facts.num(&[], d.at_unix)?),
        promotion: d.promotion.word(),
        level: d.metrics.stats.level.word(),
        arms: Agg::count(&arms, |fact| fact.value),
        live: Agg::count(&live, |fact| fact.value),
        paused: shown!(facts.num(&[], f.paused)?),
        champion: typed_champion(facts, f, pointer.as_deref())?,
        last_verdict,
    }))
}

/// The champion, by the newest `ChampionChanged`, as far as the boundary
/// admits its checkpoint; with the registry's `pointer`, when it admits
/// that. `None` when it admits neither.
fn typed_champion(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
    pointer: Option<&str>,
) -> Result<Option<cloud::ChampionView<OpenIds>>> {
    let newest = f.moves.last().map(|&(_, c)| c);
    // Only a pointer the newest move shown accounts for (an allowlist,
    // [`Shown::champion_at`]): any other may be the outcome of a move left
    // out, or of one the ledger lost.
    let pointer = pointer.filter(|hash| newest.is_some_and(|c| c.to.model_id == *hash));
    let pointer_shown = match pointer {
        Some(hash) => facts.model(hash)?,
        None => None,
    };
    let model_hash = match newest {
        Some(c) => facts.model(&c.to.model_id)?,
        None => None,
    };
    if pointer_shown.is_none() && model_hash.is_none() {
        return Ok(None);
    }
    let consistent = pointer_shown.is_some()
        && model_hash.is_some()
        && newest.is_some_and(|c| pointer == Some(c.to.model_id.as_str()));
    let shown_move = newest.filter(|_| model_hash.is_some());
    let mut view = cloud::ChampionView {
        pointer: pointer_shown,
        model_hash,
        arm: None,
        seed: None,
        since_unix: None,
        suite_hash: None,
        cause: None,
        consistent: shown!(facts.num(&[], consistent)?),
        external: shown!(facts.num(
            &[],
            shown_move.is_some_and(|c| c.cause == ChangeCause::External)
        )?),
    };
    if let Some(c) = shown_move {
        let about = [Subject::Hash(c.to.model_id.as_str())];
        view.arm = c.to.arm.as_deref().and_then(|name| facts.name(name));
        view.seed = facts.opt(&about, c.to.seed)?;
        view.since_unix = facts.num(&about, c.at_unix)?;
        view.suite_hash = match c.pins.as_ref().map(|p| p.suite_hash.as_str()) {
            Some(suite) if !suite.is_empty() => facts.digest(&about, suite)?,
            _ => None,
        };
        view.cause = Some(c.cause.word());
    }
    Ok(Some(view))
}

/// A verdict in brief, of the judged fold: its label rebuilt from its word,
/// stale once the champion moved after it (a move shown: [`withhold`]),
/// unless that move rests on it.
fn typed_brief(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
    pos: usize,
    v: &VerdictRecorded,
) -> Result<Option<cloud::VerdictBrief>> {
    let champion = [Subject::Hash(v.verdict.champion_model_id.as_str())];
    let h = headline(&v.verdict);
    let needed = v.verdict.settle_seeds.or(match &v.verdict.decision {
        Decision::Indeterminate { needs } => needs.seeds_per_arm,
        _ => None,
    });
    let stale = f
        .moves
        .iter()
        .any(|&(at, c)| at > pos && c.verdict_id.as_deref() != Some(v.verdict_id.as_str()));
    Ok(Some(cloud::VerdictBrief {
        verdict_id: shown!(facts.digest(&champion, &v.verdict_id)?),
        arm: shown!(facts.name(&v.verdict.arm)),
        at_unix: shown!(facts.num(&champion, v.at_unix)?),
        level: v.verdict.level.word(),
        decision: v.verdict.decision.word(),
        action: v.action.word(),
        look: shown!(facts.num(&champion, v.verdict.look)?),
        word: h.word.word(),
        label: cloud::verdict_label(h.word),
        seeds_needed: facts.opt(&champion, needed)?,
        stale: shown!(facts.num(&champion, stale)?),
    }))
}

/// The board, of the judged fold.
fn typed_board(
    boundary: &ExportBoundary<'_>,
    b: &Board<'_, '_>,
) -> Result<Option<cloud::ExpBoard<OpenIds>>> {
    let f = b.ctx.f;
    let d = f.declared;
    let facts = Typer::new(boundary, &d.tenant);
    let experiment = shown!(typed_summary(&facts, f, &b.registry)?);
    let mut arms = Vec::new();
    for arm in f
        .arm_order
        .iter()
        .filter_map(|name| f.arms.get(name))
        .filter(|arm| !arm.revisions.is_empty())
    {
        arms.extend(typed_arm(&facts, &b.ctx, arm, &b.registry)?);
    }
    let mut policy = Vec::new();
    for m in &d.metrics.metrics {
        let Some(metric) = facts.name(&m.metric) else {
            continue;
        };
        policy.push(cloud::PolicyRow {
            metric,
            role: m.role.word(),
            direction: m.direction.word(),
            min_effect: facts.opt(&[], m.min_effect)?,
            margin: facts.opt(&[], m.margin)?,
        });
    }
    Ok(Some(cloud::ExpBoard {
        generated_unix_ms: shown!(facts.num(&[], b.now_ms)?),
        experiment,
        policy,
        arms,
        budget: typed_budget(&facts, f)?,
    }))
}

/// An arm's row, of the judged fold: the local row's state, trials and
/// verdict, typed; its refusal as a kind and fixed text, never a closed
/// arm's reason.
fn typed_arm(
    facts: &Typer<'_, '_>,
    ctx: &Ctx<'_, '_>,
    arm: &ArmFold<'_>,
    registry: &Registry,
) -> Result<Option<cloud::ArmRow<OpenIds>>> {
    let f = ctx.f;
    let name = shown!(facts.name(arm.name));
    let row = arm_row(ctx, arm, registry)?;
    let fp = row.config_fingerprint.as_str();
    let mut trials = Vec::new();
    for trial in &row.trials {
        trials.extend(typed_trial(facts, f, trial)?);
    }
    let verdict = match arm_verdict(f, arm.name, fp) {
        Some(&(pos, v)) => typed_brief(facts, f, pos, v)?,
        None => None,
    };
    let closed = arm.disposition.and_then(|d| closed_status(d.state));
    let refusal = match closed {
        Some(_) => None,
        None => refusal_of(f, arm.name, &f.trials_of(arm, true)).map(cloud::Refusal::of),
    };
    let alias = match &row.alias {
        Some(hash) => facts.model(hash)?,
        None => None,
    };
    Ok(Some(cloud::ArmRow {
        arm: name,
        revision: shown!(facts.num(&[], row.revision)?),
        control: shown!(facts.num(&[], row.control)?),
        config_fingerprint: facts.digest(&[], fp)?,
        state: row.state.word(),
        alias,
        preflight: row.preflight.as_ref().map(|p| p.word()),
        trials,
        verdict,
        refusal,
    }))
}

/// A trial's row, typed: each value drawn from the trial's newest job, a
/// score also from its scorecard's checkpoint. A trial whose job the
/// boundary does not admit has no row.
fn typed_trial(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
    row: &TrialRow,
) -> Result<Option<cloud::TrialRow<OpenIds>>> {
    let job_id = match &row.job_id {
        Some(job) => Some(shown!(facts.job(job)?)),
        None => None,
    };
    let jobs: Vec<Subject<'_>> = row
        .job_id
        .iter()
        .map(|j| Subject::Job(j.as_str()))
        .collect();
    let card = row.scored.as_deref().and_then(|id| f.scorecard(id));
    let (scored, headline) = match (row.scored.as_deref(), card) {
        (Some(id), Some(card)) => {
            let mut about = jobs.clone();
            about.push(Subject::Hash(card.subject.model_id()));
            let scored = facts.digest(&about, id)?;
            let headline = match (&row.headline, &scored) {
                (Some(h), Some(_)) => match facts.name(&h.metric) {
                    Some(metric) => Some(cloud::HeadlineMetric {
                        metric,
                        value: facts.opt(&about, h.value)?,
                    }),
                    None => None,
                },
                _ => None,
            };
            (scored, headline)
        }
        _ => (None, None),
    };
    Ok(Some(cloud::TrialRow {
        trial_id: facts.name(&row.trial_id),
        seed: shown!(facts.num(&jobs, row.seed)?),
        seed_index: shown!(facts.num(&jobs, row.seed_index)?),
        revision: facts.opt(&jobs, row.revision)?,
        attempt: facts.opt(&jobs, row.attempt)?,
        role: row.role.map(|r| r.word()),
        job_id,
        state: row.state.word(),
        priority: facts.opt(&jobs, row.priority)?,
        elapsed_ms: facts.opt(&jobs, row.elapsed_ms)?,
        outcome: row.outcome.map(|o| o.word()),
        headline,
        scored,
    }))
}

/// The budget's limits: GPU time, wall time (ms) and spend (micro-dollars).
fn budget_limits(f: &Fold<'_>) -> (Option<u64>, Option<u64>, Option<u64>) {
    let spec = &f.declared.budget;
    let hours_ms = |h: f64| (h.is_finite() && h >= 0.0).then(|| (h * 3_600_000.0).round() as u64);
    (
        spec.gpu_hours.and_then(hours_ms),
        spec.wall_secs.map(|s| s.saturating_mul(1000)),
        spec.usd_micros,
    )
}

/// The budget, typed: what the shown trials' jobs spent and reserve, as
/// aggregates over their admitted ends and starts.
fn typed_budget(facts: &Typer<'_, '_>, f: &Fold<'_>) -> Result<cloud::BudgetView> {
    let ends = facts.rows(f.trials.iter().flat_map(|t| {
        t.ends
            .iter()
            .map(|&(_, e)| (vec![Subject::Job(e.job_id.as_str())], (e.gpu_ms, e.wall_ms)))
    }))?;
    let reserved = facts.rows(f.trials.iter().flat_map(|t| {
        t.starts
            .iter()
            .filter(|&&(_, s)| t.end_of(&s.job_id).is_none())
            .map(|&(_, s)| (vec![Subject::Job(s.job_id.as_str())], s.reserved_gpu_ms))
    }))?;
    let (gpu_limit, wall_limit, usd_limit) = budget_limits(f);
    Ok(cloud::BudgetView {
        gpu_ms_limit: facts.opt(&[], gpu_limit)?,
        gpu_ms_spent: Agg::sum(&ends, |fact| fact.value.0),
        gpu_ms_reserved: Agg::sum(&reserved, |fact| fact.value),
        wall_ms_limit: facts.opt(&[], wall_limit)?,
        wall_ms_spent: Agg::sum(&ends, |fact| fact.value.1),
        usd_micros_limit: facts.opt(&[], usd_limit)?,
    })
}

/// The curves of the judged fold, typed: a series of a job the boundary
/// does not admit, or of a metric that is not a name, is left out.
fn typed_curves(facts: &Typer<'_, '_>, set: &CurveSet) -> Result<Option<cloud::CurveSet<OpenIds>>> {
    let mut series = Vec::new();
    for s in &set.series {
        series.extend(typed_series(facts, s)?);
    }
    Ok(Some(cloud::CurveSet {
        experiment: shown!(facts.experiment(&set.experiment)),
        arm: shown!(facts.name(&set.arm)),
        champion_arm: set
            .champion_arm
            .as_deref()
            .and_then(|name| facts.name(name)),
        metrics: set.metrics.iter().filter_map(|m| facts.name(m)).collect(),
        series,
    }))
}

fn typed_series(
    facts: &Typer<'_, '_>,
    s: &CurveSeries,
) -> Result<Option<cloud::CurveSeries<OpenIds>>> {
    let about = [Subject::Job(s.job_id.as_str())];
    let mut points = Vec::with_capacity(s.points.len());
    for p in &s.points {
        points.push(cloud::CurvePoint(
            shown!(facts.num(&about, p.step)?),
            shown!(facts.num(&about, p.value)?),
        ));
    }
    Ok(Some(cloud::CurveSeries {
        arm: shown!(facts.name(&s.arm)),
        side: s.side.word(),
        trial_id: facts.name(&s.trial_id),
        seed: shown!(facts.num(&about, s.seed)?),
        job_id: shown!(facts.job(&s.job_id)?),
        node: shown!(facts.num(&about, s.node)?),
        metric: shown!(facts.name(&s.metric)),
        live: shown!(facts.num(&about, s.live)?),
        source: s.source.word(),
        total_points: shown!(facts.num(&about, s.total_points)?),
        points,
    }))
}

/// The scorecard diff of the judged fold, typed. A side whose checkpoint
/// the boundary does not admit is cleared: no model, scorecard, value or
/// mismatch, and no row only it has.
fn typed_diff(
    facts: &Typer<'_, '_>,
    diff: &ScorecardDiff,
) -> Result<Option<cloud::ScorecardDiff<OpenIds>>> {
    let side = |model: Option<&str>| -> Result<Option<Open<token::Hash>>> {
        match model {
            Some(hash) => facts.model(hash),
            None => Ok(None),
        }
    };
    let champion_model = side(diff.champion_model.as_deref())?;
    let challenger_model = side(diff.challenger_model.as_deref())?;
    let champion_about: Vec<Subject<'_>> = diff
        .champion_model
        .as_deref()
        .filter(|_| champion_model.is_some())
        .map(Subject::Hash)
        .into_iter()
        .collect();
    let challenger_about: Vec<Subject<'_>> = diff
        .challenger_model
        .as_deref()
        .filter(|_| challenger_model.is_some())
        .map(Subject::Hash)
        .into_iter()
        .collect();
    let card = |about: &[Subject<'_>], id: Option<&str>| -> Result<Option<Digest>> {
        match id {
            Some(id) if !about.is_empty() => facts.digest(about, id),
            _ => Ok(None),
        }
    };
    let champion_scorecard = card(&champion_about, diff.champion_scorecard.as_deref())?;
    let challenger_scorecard = card(&challenger_about, diff.challenger_scorecard.as_deref())?;
    let (champion_shown, challenger_shown) =
        (champion_scorecard.is_some(), challenger_scorecard.is_some());
    let mut rows = Vec::new();
    for r in &diff.rows {
        let Some(metric) = facts.name(&r.metric) else {
            continue;
        };
        let champion = match champion_shown {
            true => facts.opt(&champion_about, r.champion)?,
            false => None,
        };
        let challenger = match challenger_shown {
            true => facts.opt(&challenger_about, r.challenger)?,
            false => None,
        };
        // A metric the policy does not name is a scorecard's own: shown
        // only with a value of a side that is shown.
        if r.role.is_none() && champion.is_none() && challenger.is_none() {
            continue;
        }
        rows.push(cloud::DiffRow {
            metric,
            role: r.role.map(|role| role.word()),
            direction: r.direction.map(|d| d.word()),
            champion,
            challenger,
        });
    }
    let both = champion_shown && challenger_shown;
    Ok(Some(cloud::ScorecardDiff {
        experiment: shown!(facts.experiment(&diff.experiment)),
        arm: shown!(facts.name(&diff.arm)),
        champion_model,
        champion_scorecard,
        challenger_model,
        challenger_scorecard,
        comparable: shown!(facts.num(&[], both && diff.comparable)?),
        mismatches: match both {
            true => diff
                .mismatches
                .iter()
                .filter_map(|m| facts.name(&m.key))
                .collect(),
            false => Vec::new(),
        },
        rows,
    }))
}

/// The verdict history of the judged fold, typed: each verdict against a
/// champion the boundary admits, and each move to a checkpoint it admits,
/// naming a verdict only when that verdict is shown.
fn typed_verdicts(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
) -> Result<Option<cloud::VerdictHistory<OpenIds>>> {
    let mut verdicts = Vec::new();
    for &(pos, v) in &f.verdicts {
        let Some(champion_model_id) = facts.model(&v.verdict.champion_model_id)? else {
            continue;
        };
        if let Some(verdict) = typed_brief(facts, f, pos, v)? {
            verdicts.push(cloud::VerdictEntry {
                verdict,
                champion_model_id,
            });
        }
    }
    let mut champion_changes = Vec::new();
    let mut before = None;
    for &(_, c) in &f.moves {
        champion_changes.extend(typed_change(facts, f, c, before)?);
        before = Some(c);
    }
    Ok(Some(cloud::VerdictHistory {
        experiment: shown!(facts.experiment(&f.declared.experiment)),
        verdicts,
        champion_changes,
    }))
}

/// A move of the champion, typed: `None` when the boundary does not admit
/// the checkpoint it moved to. It moved from the checkpoint the move shown
/// before it (`before`) moved to, whatever checkpoint it names (an
/// allowlist): as it reads when every move left out was never recorded. A
/// `from` it names that no move shown accounts for may be one a move left
/// out moved to, and a `from` left out after an earlier move would say that
/// one was withheld.
fn typed_change(
    facts: &Typer<'_, '_>,
    f: &Fold<'_>,
    c: &ChampionChanged,
    before: Option<&ChampionChanged>,
) -> Result<Option<cloud::ChampionChangeRow<OpenIds>>> {
    let to = shown!(facts.model(&c.to.model_id)?);
    let about = [Subject::Hash(c.to.model_id.as_str())];
    let from = match (&c.from, before) {
        (Some(_), Some(before)) => facts.model(&before.to.model_id)?,
        _ => None,
    };
    let verdict_id = match c.verdict_id.as_deref() {
        Some(id) if f.verdicts.iter().any(|(_, v)| v.verdict_id == id) => {
            facts.digest(&about, id)?
        }
        _ => None,
    };
    Ok(Some(cloud::ChampionChangeRow {
        at_unix: shown!(facts.num(&about, c.at_unix)?),
        cause: c.cause.word(),
        from,
        to,
        arm: c.to.arm.as_deref().and_then(|name| facts.name(name)),
        verdict_id,
    }))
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

        /// A registry record `name`, restricted (clinical), of bytes no
        /// run of the fixture read.
        fn restrict(&self, name: &str) {
            let conn =
                crate::datasets_db::open_at(&self.dir.path().join("conversations.db")).unwrap();
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS dataset_refs (
                    tenant TEXT NOT NULL, name TEXT NOT NULL, version TEXT NOT NULL,
                    dataset_id TEXT NOT NULL, manifest_sha256 TEXT NOT NULL,
                    clinical INTEGER NOT NULL, pinned_at INTEGER NOT NULL,
                    PRIMARY KEY (tenant, name, version));",
            )
            .unwrap();
            let record = crate::datasets_db::DatasetRecord {
                id: format!("id-{name}"),
                name: name.into(),
                kind: "jsonl".into(),
                source_path: self.dir.path().join(format!("{name}.jsonl")),
                sha256: "ab".repeat(32),
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(r#"{"clinical":true}"#.into()),
            };
            crate::datasets_db::add(&conn, &record).unwrap();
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

    /// `value` as an export emits it: the gatekeeper passes it.
    fn json<T: blut_types::cloud::Classified>(value: &T) -> serde_json::Value {
        blut_types::cloud::gatekeeper::to_value(value).unwrap()
    }

    /// The arm `name` of an exported board.
    fn arm_of<'v>(board: &'v serde_json::Value, name: &str) -> &'v serde_json::Value {
        board["arms"]
            .as_array()
            .and_then(|arms| arms.iter().find(|a| a["arm"] == name))
            .unwrap_or_else(|| panic!("no arm {name} in {board}"))
    }

    /// The trials of an exported arm.
    fn trials_of(arm: &serde_json::Value) -> Vec<serde_json::Value> {
        arm["trials"].as_array().cloned().unwrap_or_default()
    }

    /// A content id as an export names it: its hex.
    fn hex(id: &str) -> String {
        id.trim_start_matches("sha256:").to_string()
    }

    /// The verdict ids of an exported verdict history.
    fn exported_verdict_ids(history: &serde_json::Value) -> Vec<String> {
        history["verdicts"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .map(|e| e["verdict"]["verdict_id"].as_str().unwrap().to_string())
                    .collect()
            })
            .unwrap_or_default()
    }

    fn board_of(fx: &ExportFixture) -> serde_json::Value {
        json(
            &fx.exported(|src, b| board_export(src, "digits", &opts(), b))
                .unwrap(),
        )
    }

    fn verdicts_of(fx: &ExportFixture) -> serde_json::Value {
        json(
            &fx.exported(|src, b| verdicts_export(src, "digits", &opts(), b))
                .unwrap(),
        )
    }

    fn diff_of(fx: &ExportFixture, arm: &str) -> serde_json::Value {
        json(
            &fx.exported(|src, b| scorecard_diff_export(src, "digits", arm, &opts(), b))
                .unwrap(),
        )
    }

    fn curves_of(fx: &ExportFixture, arm: &str) -> serde_json::Value {
        json(
            &fx.exported(|src, b| curves_export(src, "digits", arm, None, &opts(), b))
                .unwrap(),
        )
    }

    fn list_of(fx: &ExportFixture) -> serde_json::Value {
        json(&fx.exported(|src, b| list_export(src, &opts(), b)))
    }

    /// Every export view of the fixture, as one text.
    fn every_view(fx: &ExportFixture) -> String {
        let mut text = vec![
            board_of(fx).to_string(),
            verdicts_of(fx).to_string(),
            list_of(fx).to_string(),
        ];
        for arm in ["conv", "ctrl", "wide"] {
            text.push(diff_of(fx, arm).to_string());
            text.push(curves_of(fx, arm).to_string());
        }
        text.concat()
    }

    /// E8, G7: a trial one of whose jobs the boundary withholds has no row
    /// in an export, and nothing drawn from it (its arm's state and
    /// verdict, the budget, the verdicts and the scorecard diff) counts it.
    /// What the boundary allows is shown as an open export shows it.
    #[test]
    fn board_leaves_out_a_trial_with_a_withheld_job_before_any_count_or_sum() {
        let fx = ExportFixture::new(&[CTRL_EVAL_JOB], &[]);
        let open = board_of(&ExportFixture::new(&[], &[]));
        let local = board(&fx.src, "digits", &opts()).unwrap().unwrap();
        let exported = board_of(&fx);
        // The local view shows the trial, its job and its verdict.
        let ctrl = arm(&local, "ctrl");
        assert_eq!(ctrl.trials.len(), 1);
        assert_eq!(ctrl.trials[0].job_id.as_deref(), Some(CTRL_EVAL_JOB));
        assert!(ctrl.verdict.is_some());
        // The export shows none of it.
        let ctrl = arm_of(&exported, "ctrl");
        assert!(trials_of(ctrl).is_empty(), "{ctrl}");
        assert!(ctrl.get("verdict").is_none(), "{ctrl}");
        assert_eq!(ctrl["state"], "draft", "drawn from what is shown");
        let text = exported.to_string();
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
            exported["budget"]["gpu_ms_spent"],
            serde_json::json!(local.budget.gpu_ms_spent - 600_000 - 60_000)
        );
        assert_eq!(
            open["budget"]["gpu_ms_spent"],
            serde_json::json!(local.budget.gpu_ms_spent)
        );
        // Every other arm is the open export's.
        for name in ["conv", "wide"] {
            assert_eq!(arm_of(&exported, name), arm_of(&open, name), "{name}");
        }
        // Nor does any other export view name it.
        let ids = exported_verdict_ids(&verdicts_of(&fx));
        assert_eq!(ids, [hash("d1")], "ctrl's verdict used its scorecard");
        let diff = diff_of(&fx, "ctrl");
        assert!(diff.get("challenger_model").is_none(), "{diff}");
        assert!(diff.get("challenger_scorecard").is_none(), "{diff}");
        let rows = diff["rows"].as_array().unwrap();
        assert!(rows.iter().all(|r| r.get("challenger").is_none()), "{diff}");
        let local_curves = curves(&fx.src, "digits", "ctrl", None, &opts())
            .unwrap()
            .unwrap();
        assert!(local_curves.series.iter().any(|s| s.arm == "ctrl"));
        let curves = curves_of(&fx, "ctrl");
        let series = curves["series"].as_array().unwrap();
        assert!(series.iter().all(|s| s["arm"] != "ctrl"), "{curves}");
        let list = list_of(&fx);
        let digits = list["experiments"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["experiment"] == "digits")
            .unwrap();
        assert_eq!(digits["last_verdict"]["verdict_id"], hash("d1"));
    }

    /// EMIT-S1: an export's curves hold no point drawn from a line marked
    /// restricted (docs/EXPORT_BOUNDARY.md §9); the local curves hold it.
    #[test]
    fn an_exports_curves_hold_no_point_of_a_marked_line() {
        let fx = ExportFixture::new(&[], &[]);
        for job in std::fs::read_dir(fx.dir.path().join("train-jobs")).unwrap() {
            let status = job.unwrap().path().join("status.jsonl");
            let mut text = std::fs::read_to_string(&status).unwrap();
            text.push_str(
                r#"{"kind":"stage_step","node_idx":0,"stage_name":"command","update":{"step":987654,"loss":0.123456},"data_class":"restricted","at_ms":1796129999000}"#,
            );
            text.push('\n');
            std::fs::write(&status, text).unwrap();
        }
        let local_opts = ViewOptions::export()
            .without_queue()
            .at_unix_ms(1_796_200_000_000);
        let mut marked_locally = 0;
        for arm in ["conv", "ctrl", "wide"] {
            let local = curves(&fx.src, "digits", arm, None, &local_opts)
                .unwrap()
                .unwrap();
            marked_locally += local
                .series
                .iter()
                .filter(|s| s.points.iter().any(|p| p.step == 987_654))
                .count();
            let exported = curves_of(&fx, arm).to_string();
            for hidden in ["987654", "0.123456"] {
                assert!(!exported.contains(hidden), "{arm}: {exported}");
            }
        }
        assert!(marked_locally > 0, "no local curve holds the marked line");
    }

    /// Over-withholding is a bug too: with nothing withheld, every export
    /// view shows what the local view shows.
    #[test]
    fn an_export_of_open_data_shows_what_the_local_view_shows() {
        let fx = ExportFixture::new(&[], &[]);
        let local_opts = ViewOptions::export()
            .without_queue()
            .at_unix_ms(1_796_200_000_000);
        let local = board(&fx.src, "digits", &local_opts).unwrap().unwrap();
        let exported = board_of(&fx);
        for local_arm in &local.arms {
            let arm = arm_of(&exported, &local_arm.arm);
            assert_eq!(arm["state"], serde_json::json!(local_arm.state));
            let trials: Vec<String> = trials_of(arm)
                .iter()
                .map(|t| t["trial_id"].as_str().unwrap().to_string())
                .collect();
            let local_trials: Vec<&str> = local_arm
                .trials
                .iter()
                .map(|t| t.trial_id.as_str())
                .collect();
            assert_eq!(trials, local_trials, "{}", local_arm.arm);
            assert_eq!(
                arm.get("verdict").map(|v| v["verdict_id"].clone()),
                local_arm
                    .verdict
                    .as_ref()
                    .map(|v| serde_json::json!(hex(&v.verdict_id)))
            );
        }
        let budget = &exported["budget"];
        assert_eq!(budget["gpu_ms_spent"], local.budget.gpu_ms_spent);
        assert_eq!(budget["wall_ms_spent"], local.budget.wall_ms_spent);
        assert_eq!(budget["gpu_ms_reserved"], local.budget.gpu_ms_reserved);
        assert_eq!(exported["experiment"]["arms"], local.experiment.arms);
        assert_eq!(exported["experiment"]["live"], local.experiment.live);

        let local_verdicts = verdicts(&fx.src, "digits", &local_opts).unwrap().unwrap();
        let history = verdicts_of(&fx);
        let local_ids: Vec<String> = local_verdicts
            .verdicts
            .iter()
            .map(|v| hex(&v.verdict.verdict_id))
            .collect();
        assert_eq!(exported_verdict_ids(&history), local_ids);
        assert_eq!(
            history["champion_changes"].as_array().unwrap().len(),
            local_verdicts.champion_changes.len()
        );
        for arm in ["conv", "ctrl", "wide"] {
            let local = scorecard_diff(&fx.src, "digits", arm, &local_opts)
                .unwrap()
                .unwrap();
            let diff = diff_of(&fx, arm);
            assert_eq!(diff["comparable"], local.comparable, "{arm}");
            for (key, id) in [
                ("champion_scorecard", &local.champion_scorecard),
                ("challenger_scorecard", &local.challenger_scorecard),
            ] {
                assert_eq!(
                    diff.get(key).cloned(),
                    id.as_deref().map(|id| serde_json::json!(hex(id))),
                    "{arm} {key}"
                );
            }
            assert_eq!(
                diff["rows"].as_array().unwrap().len(),
                local.rows.len(),
                "{arm}"
            );
            let local = curves(&fx.src, "digits", arm, None, &local_opts)
                .unwrap()
                .unwrap();
            let curves = curves_of(&fx, arm);
            assert_eq!(
                curves["series"].as_array().unwrap().len(),
                local.series.len(),
                "{arm}"
            );
        }
        let local_list = list(&fx.src, &local_opts).unwrap();
        let list = list_of(&fx);
        assert_eq!(
            list["experiments"].as_array().unwrap().len(),
            local_list.experiments.len()
        );
        // The open board has verdicts and trials to lose.
        assert!(arm(&local, "ctrl").verdict.is_some() && !arm(&local, "ctrl").trials.is_empty());
    }

    /// E4: no verdict whose champion the boundary withholds is exported, in
    /// the verdict history, on an arm or as the newest; no move of the
    /// champion to it either, nor the promotion from it, which rests on a
    /// verdict left out (EXP-1).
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
        let exported = verdicts_of(&fx);
        assert!(exported.get("verdicts").is_none(), "{exported}");
        // The move to the withheld champion is left out, and so is the
        // promotion from it: it rests on d1, which is left out.
        assert_eq!(local.champion_changes.len(), 2);
        let moves = exported
            .get("champion_changes")
            .and_then(|m| m.as_array())
            .cloned()
            .unwrap_or_default();
        assert!(moves.is_empty(), "{exported}");
        assert!(!exported.to_string().contains(&hash(FIRST_CHAMPION)));
        let board = board_of(&fx);
        assert!(board["experiment"].get("last_verdict").is_none());
        assert_ne!(arm_of(&board, "conv")["state"], "promoted", "{board}");
        for arm in board["arms"].as_array().unwrap() {
            assert!(arm.get("verdict").is_none(), "{arm}");
        }
        // The trials stay: their jobs are open.
        assert_eq!(trials_of(arm_of(&board, "conv")).len(), 3);
    }

    /// AL-V1: a move of the champion to a checkpoint the boundary withholds
    /// (conv's a0) is not drawn from: no arm reads as promoted by it, the
    /// curves name no champion arm from it, and the champion is the newest
    /// move shown. Every export view answers as it answers when that move,
    /// and what was drawn from its checkpoint (a0's scorecard and the
    /// verdict computed from it), were never recorded.
    #[test]
    fn a_move_to_a_withheld_checkpoint_is_not_drawn_from() {
        let withheld = ExportFixture::new(&[], &[CHAMPION]);
        let never = ExportFixture::with_ledger(&[], &[], |ledger| {
            let a0 = hash(CHAMPION);
            let d1 = format!("\"verdict_id\":\"{}\"", id("d1"));
            let kept: String = ledger
                .lines()
                .filter(|l| !l.contains(&a0) && !l.contains(&d1))
                .map(|l| format!("{l}\n"))
                .collect();
            assert_eq!(kept.lines().count() + 3, ledger.lines().count());
            kept
        });
        // The local view shows the move and draws from it.
        let local = board(&withheld.src, "digits", &opts()).unwrap().unwrap();
        assert_eq!(arm(&local, "conv").state, ArmStatus::Promoted);
        let board = board_of(&withheld);
        assert_ne!(arm_of(&board, "conv")["state"], "promoted", "{board}");
        assert_eq!(
            board["experiment"]["champion"]["model_hash"],
            hash(FIRST_CHAMPION)
        );
        let curves = curves_of(&withheld, "ctrl");
        assert!(curves.get("champion_arm").is_none(), "{curves}");
        assert!(
            curves["series"]
                .as_array()
                .unwrap()
                .iter()
                .all(|s| s["side"] != "champion"),
            "{curves}"
        );
        let diff = diff_of(&withheld, "ctrl");
        assert_eq!(diff["champion_model"], hash(FIRST_CHAMPION), "{diff}");
        assert_eq!(diff["champion_scorecard"], hash("e0"), "{diff}");
        assert_eq!(diff["comparable"], true, "{diff}");
        let text = every_view(&withheld);
        assert!(!text.contains(&hash(CHAMPION)), "{text}");
        assert_eq!(text, every_view(&never));
    }

    /// AL-V1: a move shown whose `from` is a checkpoint the boundary
    /// withholds (conv's a0, then the champion moved on to b0) reads as the
    /// move from the champion shown before it (c0), as it reads when the
    /// move to a0 was never recorded. A `from` left empty after earlier
    /// moves would say that a move between them was withheld.
    #[test]
    fn a_move_from_a_withheld_checkpoint_reads_as_the_move_from_the_champion_before_it() {
        let moved_on = |from: &str| {
            format!(
                concat!(
                    "{{\"kind\":\"champion_changed\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122400,",
                    "\"model\":\"digits\",\"alias\":\"champion\",\"cause\":\"external\",",
                    "\"from\":{{\"model_id\":\"{from}\"}},\"to\":{{\"model_id\":\"{to}\"}},",
                    "\"policy\":\"approve\",\"registry_seq\":3}}\n"
                ),
                from = id(from),
                to = id(CTRL),
            )
        };
        let withheld =
            ExportFixture::with_ledger(&[], &[CHAMPION], |ledger| ledger + &moved_on(CHAMPION));
        let never = ExportFixture::with_ledger(&[], &[], |ledger| {
            let a0 = hash(CHAMPION);
            let d1 = format!("\"verdict_id\":\"{}\"", id("d1"));
            let kept: String = ledger
                .lines()
                .filter(|l| !l.contains(&a0) && !l.contains(&d1))
                .map(|l| format!("{l}\n"))
                .collect();
            kept + &moved_on(FIRST_CHAMPION)
        });
        // The local view shows the move from a0.
        let local = verdicts(&withheld.src, "digits", &opts()).unwrap().unwrap();
        let newest = local.champion_changes.last().unwrap();
        assert_eq!(newest.from.as_deref(), Some(id(CHAMPION).as_str()));
        let history = verdicts_of(&withheld);
        let changes = history["champion_changes"].as_array().unwrap();
        assert_eq!(changes.len(), 2, "{history}");
        assert_eq!(changes[1]["from"], hash(FIRST_CHAMPION), "{history}");
        assert_eq!(changes[1]["to"], hash(CTRL), "{history}");
        let text = every_view(&withheld);
        assert!(!text.contains(&hash(CHAMPION)), "{text}");
        assert_eq!(text, every_view(&never));
    }

    /// A verdict that cites a scorecard the ledger holds no record of (one
    /// of a kind a newer writer added, one whose line was cut short) is left
    /// out: as the board's newest, as an arm's verdict and in the verdict
    /// history. Nothing shows the scorecard was not left out. The local view
    /// still lists the verdict.
    #[test]
    fn a_verdict_citing_a_scorecard_the_ledger_does_not_hold_is_left_out() {
        let fx = ExportFixture::with_ledger(&[], &[], |mut ledger| {
            // e9 by a newer writer; ea cut short.
            ledger.push_str(&format!(
                concat!(
                    "{{\"kind\":\"scorecard_recorded_v3\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122300,",
                    "\"scorecard_id\":\"{e9}\"}}\n",
                    "{{\"kind\":\"scorecard_recorded\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"scorecard_id\":\"{ea}\"\n"
                ),
                e9 = id("e9"),
                ea = id("ea"),
            ));
            for (d, e) in [("d9", "e9"), ("da", "ea")] {
                ledger.push_str(&verdict_line(
                    d,
                    "ctrl",
                    "f2",
                    FIRST_CHAMPION,
                    &["e0"],
                    &[e],
                    "[]",
                    r#""reported""#,
                ));
            }
            ledger
        });
        let local = verdicts(&fx.src, "digits", &opts()).unwrap().unwrap();
        let local_ids: Vec<String> = local
            .verdicts
            .iter()
            .map(|v| v.verdict.verdict_id.clone())
            .collect();
        assert!(local_ids.contains(&id("d9")) && local_ids.contains(&id("da")));
        let ids = exported_verdict_ids(&verdicts_of(&fx));
        assert_eq!(ids, [hash("d2"), hash("d1")]);
        let board = board_of(&fx);
        assert_eq!(
            board["experiment"]["last_verdict"]["verdict_id"],
            hash("d1")
        );
        assert_eq!(arm_of(&board, "ctrl")["verdict"]["verdict_id"], hash("d2"));
        let text = every_view(&fx);
        for absent in ["d9d9d9d9", "dadadada", "e9e9e9e9", "eaeaeaea"] {
            assert!(!text.contains(absent), "{absent} in {text}");
        }
    }

    /// E7: a scorecard diff shows no model, scorecard, value or row of a
    /// side whose checkpoint the boundary withholds, and the sides are not
    /// comparable. The other side is shown. (The champion's side is never a
    /// withheld checkpoint: the champion is the newest move shown, see
    /// `a_move_to_a_withheld_checkpoint_is_not_drawn_from`. It is cleared
    /// when its scorecard is withheld, see
    /// `an_export_leaves_out_a_scorecard_whose_eval_job_the_boundary_withholds`.)
    #[test]
    fn scorecard_diff_clears_a_withheld_side() {
        let fx = ExportFixture::new(&[], &[CTRL]);
        let local = scorecard_diff(&fx.src, "digits", "ctrl", &opts())
            .unwrap()
            .unwrap();
        assert!(local.champion_scorecard.is_some() && local.challenger_scorecard.is_some());
        assert!(local.rows.iter().any(|r| r.champion.is_some()));
        assert!(local.rows.iter().any(|r| r.challenger.is_some()));
        let diff = diff_of(&fx, "ctrl");
        assert_eq!(diff["comparable"], false, "{diff}");
        assert!(diff.get("mismatches").is_none(), "{diff}");
        let rows = diff["rows"].as_array().unwrap();
        assert!(diff.get("challenger_model").is_none(), "{diff}");
        assert!(diff.get("challenger_scorecard").is_none(), "{diff}");
        assert!(rows.iter().all(|r| r.get("challenger").is_none()), "{diff}");
        assert!(rows.iter().any(|r| r.get("champion").is_some()), "{diff}");
        assert_eq!(
            diff["champion_scorecard"],
            serde_json::json!(hex(local.champion_scorecard.as_deref().unwrap()))
        );
        // The board's trial still reads as scored, with no scorecard.
        let board = board_of(&fx);
        let trial = &trials_of(arm_of(&board, "ctrl"))[0];
        assert_eq!(trial["state"], "scored");
        assert!(
            trial.get("scored").is_none() && trial.get("headline").is_none(),
            "{trial}"
        );
        assert!(!board.to_string().contains("e2e2e2e2"), "{board}");
        // A row only the withheld side has is gone.
        assert!(rows.len() <= local.rows.len());
        let text = diff.to_string();
        assert!(!text.contains(&hash(CTRL)), "{text}");
        assert!(!text.contains("e2e2e2e2"), "{text}");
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
        let shown = diff_of(&open, "ctrl");
        assert_eq!(shown["champion_scorecard"], hash("e0"));
        assert_eq!(shown["comparable"], true);
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&open)),
            [hash("d2"), hash("d1")]
        );
        let diff = diff_of(&fx, "ctrl");
        assert_eq!(diff["champion_model"], hash(FIRST_CHAMPION), "named");
        assert!(diff.get("champion_scorecard").is_none(), "{diff}");
        assert_eq!(diff["comparable"], false, "{diff}");
        let rows = diff["rows"].as_array().unwrap();
        assert!(rows.iter().all(|r| r.get("champion").is_none()), "{diff}");
        assert_eq!(diff["challenger_scorecard"], shown["challenger_scorecard"]);
        let verdicts = verdicts_of(&fx);
        assert!(exported_verdict_ids(&verdicts).is_empty(), "{verdicts}");
        let board = board_of(&fx);
        assert!(board["experiment"].get("last_verdict").is_none());
        assert!(
            board["arms"]
                .as_array()
                .unwrap()
                .iter()
                .all(|a| a.get("verdict").is_none())
        );
        let text = [diff.to_string(), verdicts.to_string(), board.to_string()].concat();
        for withheld in ["e0e0e0e0", "d1d1d1d1", "d2d2d2d2", "0.875", "12.0"] {
            assert!(!text.contains(withheld), "{withheld} in {text}");
        }

        // `conv`'s scorecard, recorded by a rescore's eval job.
        let rescore = "20261201-104000-000000009";
        let rescored = |ledger: String| {
            let from = format!("\"provenance\":{{\"eval_job_id\":\"{CONV_EVAL_JOB}\",");
            assert_eq!(ledger.matches(&from).count(), 1);
            ledger.replace(
                &from,
                &format!("\"provenance\":{{\"eval_job_id\":\"{rescore}\","),
            )
        };
        let conv_of = |tenant: &str| {
            let fx = ExportFixture::with_ledger(&[], &[], rescored);
            fx.index(&[(rescore, tenant)]);
            let board = board_of(&fx);
            (
                trials_of(arm_of(&board, "conv"))[0].clone(),
                exported_verdict_ids(&verdicts_of(&fx)),
            )
        };
        let (trial, verdicts) = conv_of("default");
        assert_eq!(trial["scored"], hash("e1"));
        assert_eq!(verdicts, [hash("d2"), hash("d1")]);
        let (trial, verdicts) = conv_of("clinical/icu");
        assert_eq!(trial["state"], "scored", "its own jobs are open");
        assert!(
            trial.get("scored").is_none() && trial.get("headline").is_none(),
            "{trial}"
        );
        assert_eq!(verdicts, [hash("d2")], "d1 lists e1");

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
        let board = board_of(&fx);
        assert_eq!(trials_of(arm_of(&board, "conv"))[0]["scored"], hash("e1"));
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&fx)),
            [hash("d2"), hash("d1")]
        );
    }

    /// A scorecard drawn from a status line or track record marked
    /// restricted (docs/EXPORT_BOUNDARY.md §9) carries the mark
    /// (`provenance.restricted`), and so does one whose record has no mark
    /// (an engine wrote it before it kept one: not judged, fail closed). An
    /// export leaves it out as it leaves out one whose eval job the boundary
    /// withholds: the diff has no champion scorecard, value or row, and no
    /// verdict that lists it is shown. The local views still show it.
    #[test]
    fn an_export_leaves_out_a_scorecard_drawn_from_a_marked_or_unmarked_line() {
        let unpromoted = |ledger: &str| -> String {
            ledger
                .lines()
                .filter(|l| !l.contains("\"cause\":\"promote\""))
                .map(|l| format!("{l}\n"))
                .collect()
        };
        // `e0`'s record, by its eval job, with its mark set to `mark` (or
        // taken away, for `None`).
        let marked = |mark: Option<bool>| {
            move |ledger: String| -> String {
                let mut found = 0;
                let out: String = unpromoted(&ledger)
                    .lines()
                    .map(|l| {
                        let mut v: serde_json::Value = serde_json::from_str(l).unwrap();
                        if v["kind"] == "scorecard_recorded"
                            && v["scorecard"]["provenance"]["eval_job_id"] == CHAMPION_EVAL_JOB
                        {
                            found += 1;
                            let p = v["scorecard"]["provenance"].as_object_mut().unwrap();
                            match mark {
                                Some(m) => {
                                    p.insert("restricted".into(), m.into());
                                }
                                None => {
                                    p.remove("restricted");
                                }
                            }
                            format!("{v}\n")
                        } else {
                            format!("{l}\n")
                        }
                    })
                    .collect();
                assert_eq!(found, 1);
                out
            }
        };
        let open = ExportFixture::with_ledger(&[], &[], marked(Some(false)));
        let shown = diff_of(&open, "ctrl");
        assert_eq!(shown["champion_scorecard"], hash("e0"), "{shown}");
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&open)),
            [hash("d2"), hash("d1")]
        );
        for mark in [Some(true), None] {
            let fx = ExportFixture::with_ledger(&[], &[], marked(mark));
            let local = scorecard_diff(&fx.src, "digits", "ctrl", &opts())
                .unwrap()
                .unwrap();
            assert!(local.champion_scorecard.is_some(), "{mark:?}: local");
            let diff = diff_of(&fx, "ctrl");
            assert!(diff.get("champion_scorecard").is_none(), "{mark:?}: {diff}");
            assert_eq!(diff["comparable"], false, "{mark:?}: {diff}");
            let rows = diff["rows"].as_array().unwrap();
            assert!(rows.iter().all(|r| r.get("champion").is_none()), "{diff}");
            let verdicts = verdicts_of(&fx);
            assert!(exported_verdict_ids(&verdicts).is_empty(), "{verdicts}");
            let board = board_of(&fx);
            assert!(board["experiment"].get("last_verdict").is_none());
            let text = [diff.to_string(), verdicts.to_string(), board.to_string()].concat();
            for withheld in ["e0e0e0e0", "d1d1d1d1", "d2d2d2d2", "0.875", "12.0"] {
                assert!(!text.contains(withheld), "{mark:?}: {withheld} in {text}");
            }
        }
    }

    /// EXP-1: a move of the champion rests on the verdict it names. An
    /// export that leaves that verdict out (here d1, computed from e0, a
    /// scorecard drawn from lines marked restricted, or whose record has no
    /// mark), or that names a verdict the ledger holds no record of (d9),
    /// leaves the move out too, though the checkpoint it moved to (conv's
    /// a0) is open: no `champion_changes` row is it, no arm reads as
    /// promoted, the champion is the move shown before it, its cause is not
    /// `promote`, the registry's `@champion` pointer at a0 is not shown and
    /// the curves name no champion arm. The local view shows the move.
    #[test]
    fn an_export_leaves_out_a_champion_move_whose_verdict_it_withholds() {
        let d1 = id("d1");
        // e0's record (the champion's scorecard, which d1 cites) marked
        // `mark` (or with no mark, for `None`); the promote line kept.
        let marked = |mark: Option<bool>| {
            move |ledger: String| -> String {
                let mut promotes = 0;
                let out: String = ledger
                    .lines()
                    .map(|l| {
                        let mut v: serde_json::Value = serde_json::from_str(l).unwrap();
                        if v["cause"] == "promote" {
                            promotes += 1;
                            assert_eq!(v["verdict_id"], id("d1").as_str());
                        }
                        if v["kind"] == "scorecard_recorded"
                            && v["scorecard"]["provenance"]["eval_job_id"] == CHAMPION_EVAL_JOB
                        {
                            let p = v["scorecard"]["provenance"].as_object_mut().unwrap();
                            match mark {
                                Some(m) => p.insert("restricted".into(), m.into()),
                                None => p.remove("restricted"),
                            };
                        }
                        format!("{v}\n")
                    })
                    .collect();
                assert_eq!(promotes, 1);
                out
            }
        };
        let pointer_at_a0 = |fx: &ExportFixture| {
            let conn = crate::model_registry::open_at(&fx.src.registry_db).unwrap();
            conn.execute(
                "INSERT OR REPLACE INTO model_pointers (tenant, name, alias, model_hash, updated_at) \
                 VALUES ('default', 'digits', 'champion', ?1, 1)",
                rusqlite::params![id(CHAMPION)],
            )
            .unwrap();
        };
        let promotes = |history: &serde_json::Value| -> usize {
            history["champion_changes"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["cause"] == "promote" || c["to"] == hash(CHAMPION))
                .count()
        };
        // Shown: the export draws from the move.
        let open = ExportFixture::with_ledger(&[], &[], marked(Some(false)));
        pointer_at_a0(&open);
        assert_eq!(promotes(&verdicts_of(&open)), 1);
        let shown = board_of(&open);
        assert_eq!(arm_of(&shown, "conv")["state"], "promoted", "{shown}");
        assert_eq!(
            shown["experiment"]["champion"]["model_hash"],
            hash(CHAMPION)
        );
        assert_eq!(shown["experiment"]["champion"]["pointer"], hash(CHAMPION));
        assert_eq!(curves_of(&open, "ctrl")["champion_arm"], "conv");

        let unrecorded = ExportFixture::with_ledger(&[], &[], |ledger| {
            let promote = |l: &str| l.contains("\"cause\":\"promote\"");
            assert_eq!(ledger.lines().filter(|l| promote(l)).count(), 1);
            ledger
                .lines()
                .map(|l| match promote(l) {
                    true => format!("{}\n", l.replace(&d1, &id("d9"))),
                    false => format!("{l}\n"),
                })
                .collect()
        });
        let marked_true = ExportFixture::with_ledger(&[], &[], marked(Some(true)));
        let unmarked = ExportFixture::with_ledger(&[], &[], marked(None));
        for (case, fx) in [
            ("marked", &marked_true),
            ("no mark", &unmarked),
            ("no record", &unrecorded),
        ] {
            pointer_at_a0(fx);
            let local = board(&fx.src, "digits", &opts()).unwrap().unwrap();
            assert_eq!(arm(&local, "conv").state, ArmStatus::Promoted, "{case}");
            let history = verdicts_of(fx);
            assert_eq!(promotes(&history), 0, "{case}: {history}");
            let exported = board_of(fx);
            let b = &exported;
            assert_ne!(arm_of(b, "conv")["state"], "promoted", "{case}: {b}");
            let champion = &b["experiment"]["champion"];
            assert_eq!(champion["model_hash"], hash(FIRST_CHAMPION), "{case}: {b}");
            assert_ne!(champion["cause"], "promote", "{case}: {b}");
            assert!(champion.get("pointer").is_none(), "{case}: {b}");
            assert!(champion.get("arm").is_none(), "{case}: {b}");
            let curves = curves_of(fx, "ctrl");
            assert!(curves.get("champion_arm").is_none(), "{case}: {curves}");
        }
    }

    /// The registry's `@champion` pointer is shown only at the checkpoint
    /// the newest move shown moved to (an allowlist): with the promote line
    /// missing from the ledger, or cut short so it does not parse, the
    /// pointer at a0 is accounted for by no move, and the board names no
    /// pointer; the champion is the move shown (c0).
    #[test]
    fn an_export_shows_no_champion_pointer_no_move_shown_accounts_for() {
        let promote = |l: &str| l.contains("\"cause\":\"promote\"");
        let removed = |ledger: String| -> String {
            assert_eq!(ledger.lines().filter(|l| promote(l)).count(), 1);
            ledger
                .lines()
                .filter(|l| !promote(l))
                .map(|l| format!("{l}\n"))
                .collect()
        };
        let corrupted = |ledger: String| -> String {
            ledger
                .lines()
                .map(|l| match promote(l) {
                    true => format!("{}\n", &l[..l.len() / 2]),
                    false => format!("{l}\n"),
                })
                .collect()
        };
        let pointer_at_a0 = |fx: &ExportFixture| {
            let conn = crate::model_registry::open_at(&fx.src.registry_db).unwrap();
            conn.execute(
                "INSERT OR REPLACE INTO model_pointers (tenant, name, alias, model_hash, updated_at) \
                 VALUES ('default', 'digits', 'champion', ?1, 1)",
                rusqlite::params![id(CHAMPION)],
            )
            .unwrap();
        };
        let open = ExportFixture::new(&[], &[]);
        pointer_at_a0(&open);
        let shown = board_of(&open);
        assert_eq!(shown["experiment"]["champion"]["pointer"], hash(CHAMPION));
        let gone = ExportFixture::with_ledger(&[], &[], removed);
        let cut = ExportFixture::with_ledger(&[], &[], corrupted);
        for (case, fx) in [("removed", &gone), ("corrupted", &cut)] {
            pointer_at_a0(fx);
            let b = board_of(fx);
            let champion = &b["experiment"]["champion"];
            assert!(champion.get("pointer").is_none(), "{case}: {b}");
            assert_eq!(champion["model_hash"], hash(FIRST_CHAMPION), "{case}: {b}");
            assert_ne!(champion["consistent"], true, "{case}: {b}");
        }
    }

    /// X10: a trial the boundary withholds takes with it every scorecard
    /// its jobs' ends name, whatever its subject and whichever job it names
    /// as its producer: a champion eval's of an open champion, named by the
    /// end of the trial's open champion-eval job and measured by that job or
    /// by an open job outside the trial, while the trial's train job is
    /// withheld; and every verdict computed from it. A scorecard that names
    /// no eval job is never shown, nor are its verdicts.
    #[test]
    fn a_withheld_champion_eval_scorecard_and_its_verdicts_are_left_out() {
        let train = "20261202-110000-000000030";
        let eval = "20261202-110000-000000031";
        let rescore = "20261202-110000-000000032";
        let card = |e: &str, eval_job: &str| {
            format!(
                concat!(
                    "{{\"kind\":\"scorecard_recorded\",\"schema\":\"blut.exp-ledger/v1\",",
                    "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122306,",
                    "\"scorecard_id\":\"{e}\",\"scorecard\":{{\"schema\":\"blut.scorecard/v2\",",
                    "\"experiment\":\"digits\",\"tenant\":\"default\",",
                    "\"subject\":{{\"champion\":{{\"model_id\":\"{c0}\"}}}},\"suite_hash\":\"{s}\",",
                    "\"metrics\":{{\"accuracy\":{{\"value\":0.625,\"status\":\"measured\",",
                    "\"n\":1000,\"aggregate\":\"mean\"}}}},",
                    "\"provenance\":{{\"eval_job_id\":\"{eval_job}\",\"restricted\":false}}}}}}\n"
                ),
                e = id(e),
                c0 = id(FIRST_CHAMPION),
                s = id("5a"),
                eval_job = eval_job,
            )
        };
        let line = |kind: &str, at: u32, rest: &str| {
            format!(
                "{{\"kind\":\"{kind}\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\
                 \"experiment\":\"digits\",\"at_unix\":{at},{rest}}}\n"
            )
        };
        let extra_for = |producer: &str| {
            let mut extra = String::new();
            extra.push_str(&line(
                "trial_queued",
                1_796_122_300,
                &format!(
                    "\"arm\":\"ctrl\",\"trial_id\":\"digits.ctrl.s7\",\"seed\":7,\"seed_index\":7,\
                 \"purpose\":\"champion_rescore\",\"config_fingerprint\":\"{}\",\
                 \"projected_gpu_ms\":600000,\"approval\":\"granted\",\"suite_hash\":\"{}\"",
                    id("f2"),
                    id("5a")
                ),
            ));
            for (at, job, role, end) in [
                (1_796_122_301, train, "train", false),
                (1_796_122_302, train, "train", true),
                (1_796_122_303, eval, "champion_eval", false),
            ] {
                let rest = if end {
                    format!(
                        "\"trial_id\":\"digits.ctrl.s7\",\"attempt\":1,\"job_id\":\"{job}\",\
                     \"role\":\"{role}\",\"outcome\":\"completed\",\"gpu_ms\":1000,\"wall_ms\":1000"
                    )
                } else {
                    format!(
                        "\"trial_id\":\"digits.ctrl.s7\",\"attempt\":1,\"job_id\":\"{job}\",\
                     \"role\":\"{role}\",\"host\":\"gpu-1\",\"reserved_gpu_ms\":3600000,\
                     \"ceiling_ms\":0"
                    )
                };
                let kind = if end { "trial_ended" } else { "trial_started" };
                extra.push_str(&line(kind, at, &rest));
            }
            extra.push_str(&card("e7", producer));
            extra.push_str(&line(
                "trial_ended",
                1_796_122_307,
                &format!(
                    "\"trial_id\":\"digits.ctrl.s7\",\"attempt\":1,\"job_id\":\"{eval}\",\
                 \"role\":\"champion_eval\",\"outcome\":\"completed\",\"gpu_ms\":1000,\
                 \"wall_ms\":1000,\"scorecard_id\":\"{}\"",
                    id("e7")
                ),
            ));
            // A scorecard of the champion that names no eval job.
            extra.push_str(&card("e8", ""));
            for (d, e) in [("d7", "e7"), ("d8", "e8")] {
                extra.push_str(&verdict_line(
                    d,
                    "ctrl",
                    "f2",
                    FIRST_CHAMPION,
                    &[e],
                    &["e2"],
                    "[]",
                    r#""reported""#,
                ));
            }
            extra
        };
        // No promotion: the champion is c0, which e7 scores newest.
        let fixture = |tenant: &str, producer: &str| {
            let extra = extra_for(producer);
            let fx = ExportFixture::with_ledger(&[], &[], move |ledger| {
                let mut out: String = ledger
                    .lines()
                    .filter(|l| !l.contains("\"cause\":\"promote\""))
                    .map(|l| format!("{l}\n"))
                    .collect();
                out.push_str(&extra);
                out
            });
            fx.index(&[(train, tenant), (eval, "default"), (rescore, "default")]);
            fx
        };
        for producer in [eval, rescore] {
            let open = fixture("default", producer);
            assert_eq!(
                diff_of(&open, "ctrl")["champion_scorecard"],
                hash("e7"),
                "{producer}"
            );
            let ids = exported_verdict_ids(&verdicts_of(&open));
            assert!(ids.contains(&hash("d7")), "{producer}: {ids:?}");
            assert!(!ids.contains(&hash("d8")), "no producer: {ids:?}");

            let fx = fixture("clinical/icu", producer);
            assert!(
                fx.exported(|_, b| Ok(
                    b.allows(Subject::Job(eval))? && b.allows(Subject::Job(rescore))?
                )),
                "open"
            );
            assert_eq!(
                diff_of(&fx, "ctrl")["champion_scorecard"],
                hash("e0"),
                "{producer}"
            );
            let ids = exported_verdict_ids(&verdicts_of(&fx));
            assert!(
                !ids.contains(&hash("d7")) && !ids.contains(&hash("d8")),
                "{producer}: {ids:?}"
            );
            let text = every_view(&fx);
            for withheld in [
                "e7e7e7e7", "d7d7d7d7", "e8e8e8e8", "d8d8d8d8", train, eval, rescore,
            ] {
                assert!(!text.contains(withheld), "{withheld} in {text}");
            }
        }
    }

    /// X11: a refusal for the budget is its kind and fixed text: the amounts
    /// it recorded (what the trial needed, what the budget had left, a sum
    /// over trials the export may leave out) are not shown.
    #[test]
    fn a_budget_refusal_is_fixed_text_with_no_amount() {
        let refused = concat!(
            "{\"kind\":\"trial_queued\",\"schema\":\"blut.exp-ledger/v1\",",
            "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122200,",
            "\"arm\":\"conv\",\"trial_id\":\"digits.conv.s3\",\"seed\":3,\"seed_index\":3,",
            "\"purpose\":\"challenger\",",
            "\"config_fingerprint\":\"sha256:f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1\",",
            "\"projected_gpu_ms\":7234567,\"approval\":\"granted\",",
            "\"suite_hash\":\"sha256:5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a\"}\n",
            "{\"kind\":\"trial_refused\",\"schema\":\"blut.exp-ledger/v1\",",
            "\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122201,",
            "\"trial_id\":\"digits.conv.s3\",\"reason\":{\"budget\":",
            "{\"projected_gpu_ms\":7234567,\"remaining_gpu_ms\":1234567}}}\n"
        );
        let fx = ExportFixture::with_ledger(&[], &[], |ledger| ledger + refused);
        let local = board(&fx.src, "digits", &opts()).unwrap().unwrap();
        let reason = arm(&local, "conv").reason.clone().unwrap();
        assert!(reason.contains("left in the budget"), "{reason}");
        let board = board_of(&fx);
        assert_eq!(
            arm_of(&board, "conv")["refusal"],
            serde_json::json!({"kind": "budget", "text": "refused: over the GPU budget"})
        );
        let text = board.to_string();
        let left = crate::queue::render::elapsed(1_234_567);
        let needs = crate::queue::render::elapsed(7_234_567);
        for amount in ["1234567", "7234567", left.as_str(), needs.as_str()] {
            assert!(!text.contains(amount), "{amount} in {text}");
        }
    }

    /// G1: an arm whose name holds the spelling of a record the boundary
    /// withholds (`conv`, here a clinical record's name) is no name an
    /// export shows, as an experiment so named is none: the board has no
    /// row of it, no verdict, move, curve or trial names it, and its own
    /// curves and diff are not shown. The other arms are shown as before.
    #[test]
    fn an_arm_named_like_a_withheld_record_is_not_shown() {
        let open = ExportFixture::new(&[], &[]);
        let fx = ExportFixture::new(&[], &[]);
        fx.restrict("conv");
        let board = board_of(&fx);
        let arms: Vec<&str> = board["arms"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|a| a["arm"].as_str())
            .collect();
        assert_eq!(arms, ["ctrl", "wide"], "{board}");
        let open_board = board_of(&open);
        assert_eq!(
            arm_of(&board, "wide")["trials"],
            arm_of(&open_board, "wide")["trials"]
        );
        let mut text = vec![
            board.to_string(),
            verdicts_of(&fx).to_string(),
            list_of(&fx).to_string(),
        ];
        for arm in ["ctrl", "wide"] {
            text.push(curves_of(&fx, arm).to_string());
            text.push(diff_of(&fx, arm).to_string());
        }
        let text = text.concat();
        assert!(!text.to_lowercase().contains("conv"), "{text}");
        let none = fx.exported(|src, b| curves_export(src, "digits", "conv", None, &opts(), b));
        assert!(none.is_none());
        let none = fx.exported(|src, b| scorecard_diff_export(src, "digits", "conv", &opts(), b));
        assert!(none.is_none());
    }

    /// G18: an export names roles, states and outcomes by code words, so a
    /// restricted registry record named like one (`train`) neither refuses
    /// the board nor changes a word of it.
    #[test]
    fn a_restricted_record_named_train_does_not_refuse_the_board() {
        let open = ExportFixture::new(&[], &[]);
        let fx = ExportFixture::new(&[], &[]);
        fx.restrict("train@v1");
        fx.restrict("eval");
        let board = board_of(&fx);
        let roles: BTreeSet<String> = board["arms"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(trials_of)
            .filter_map(|t| t["role"].as_str().map(str::to_string))
            .collect();
        assert!(
            roles.contains("train") && roles.contains("eval"),
            "{roles:?}"
        );
        let open_board = board_of(&open);
        for name in ["conv", "ctrl", "wide"] {
            assert_eq!(
                trials_of(arm_of(&board, name)),
                trials_of(arm_of(&open_board, name)),
                "{name}"
            );
        }
        // Every other view is built too.
        let _ = every_view(&fx);
    }

    /// Every experiment export passes the gatekeeper (it has no naked
    /// leaf), whatever the boundary withholds, and names nothing it
    /// withholds.
    #[test]
    fn every_experiment_export_passes_the_gatekeeper() {
        let cases: [(&[&str], &[&str]); 4] = [
            (&[], &[]),
            (&[CTRL_EVAL_JOB], &[]),
            (&[], &[CHAMPION]),
            (&[CHAMPION_EVAL_JOB, WIDE_TRAIN_JOB], &[CTRL]),
        ];
        for (jobs, models) in cases {
            let fx = ExportFixture::new(jobs, models);
            let text = every_view(&fx);
            let mut withheld: Vec<String> = jobs.iter().map(|j| j.to_string()).collect();
            withheld.extend(models.iter().map(|m| hash(m)));
            for withheld in &withheld {
                assert!(!text.contains(withheld.as_str()), "{withheld} in {text}");
            }
        }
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
        assert!(
            local
                .verdicts
                .iter()
                .any(|v| v.verdict.verdict_id == id("d3")),
            "parsed"
        );
        let open = fixture(&[]);
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&open)),
            [hash("d2"), hash("d1"), hash("d3")]
        );
        let board = board_of(&open);
        assert_eq!(arm_of(&board, "wide")["verdict"]["verdict_id"], hash("d3"));

        let fx = fixture(&[WIDE_TRAIN_JOB]);
        let board = board_of(&fx);
        let wide = arm_of(&board, "wide");
        assert!(
            trials_of(wide)
                .iter()
                .all(|t| t["trial_id"] != "digits.wide.s0")
        );
        assert!(wide.get("verdict").is_none(), "{wide}");
        assert_ne!(
            board["experiment"]["last_verdict"]["verdict_id"],
            hash("d3")
        );
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&fx)),
            [hash("d2"), hash("d1")]
        );
        assert!(!board.to_string().contains("d3d3d3d3"), "{board}");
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
                "{{\"kind\":\"scorecard_recorded\",\"schema\":\"blut.exp-ledger/v1\",\"tenant\":\"default\",\"experiment\":\"digits\",\"at_unix\":1796122006,\"scorecard_id\":\"{e3}\",\"scorecard\":{{\"schema\":\"blut.scorecard/v2\",\"experiment\":\"digits\",\"tenant\":\"default\",\"subject\":{{\"trial\":{{\"arm\":\"ctrl\",\"trial_id\":\"digits.ctrl.s0\",\"seed\":0,\"seed_index\":0,\"run_uid\":\"{train}\",\"model_id\":\"{b1}\",\"config_fingerprint\":\"{f4}\"}}}},\"suite_hash\":\"{s}\",\"metrics\":{{\"accuracy\":{{\"value\":0.5,\"status\":\"measured\",\"n\":1000,\"aggregate\":\"mean\"}}}},\"provenance\":{{\"eval_job_id\":\"{eval}\",\"restricted\":false}}}}}}\n",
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
        let board_with = |fx: &ExportFixture, opts: &ViewOptions| {
            json(
                &fx.exported(|src, b| board_export(src, "digits", opts, b))
                    .unwrap(),
            )
        };
        let open = fixture(&[]);
        let shown = board_with(&open, &opts());
        let trials = trials_of(arm_of(&shown, "ctrl"));
        assert_eq!(trials.len(), 1);
        assert_eq!(trials[0]["scored"], hash("e3"));
        assert!(trials[0].get("headline").is_some());

        // The OLD revision's eval job withheld.
        let fx = fixture(&[CTRL_EVAL_JOB]);
        assert!(
            fx.exported(|_, b| Ok(b.allows(Subject::Job(train))? && b.allows(Subject::Job(eval))?))
        );
        let board = board_with(&fx, &opts());
        let ctrl = arm_of(&board, "ctrl");
        assert_eq!(
            trials_of(ctrl),
            trials,
            "the new revision's trial is unrelated"
        );
        assert_eq!(ctrl["verdict"]["verdict_id"], hash("d4"));
        // Every revision: the old revision's trial is not shown.
        let every = board_with(&fx, &opts().with_all_revisions(true));
        assert_eq!(trials_of(arm_of(&every, "ctrl")), trials);
        let all_open = board_with(&open, &opts().with_all_revisions(true));
        assert_eq!(trials_of(arm_of(&all_open, "ctrl")).len(), 2);
        assert_eq!(
            exported_verdict_ids(&verdicts_of(&fx)),
            [hash("d1"), hash("d4")],
            "d2 lists e2"
        );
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
        let conv_of = |fx: &ExportFixture| arm_of(&board_of(fx), "conv").clone();
        let state_of = |conv: &serde_json::Value| {
            trials_of(conv)
                .into_iter()
                .find(|t| t["trial_id"] == "digits.conv.s3")
                .map(|t| t["state"].clone())
        };
        let refusal =
            serde_json::json!({"kind": "preflight", "text": "refused: the preflight failed"});
        let open = fixture("default", false);
        let local = board(&open.src, "digits", &opts()).unwrap().unwrap();
        assert_eq!(
            arm(&local, "conv").reason.as_deref(),
            Some("refused: the preflight failed (E001)")
        );
        let conv = conv_of(&open);
        assert_eq!(conv["preflight"], "failed");
        assert_eq!(conv["refusal"], refusal, "a kind and fixed text");
        assert_eq!(state_of(&conv), Some(serde_json::json!("refused")));
        assert!(!conv.to_string().contains("E001"), "{conv}");

        let fx = fixture("clinical/icu", false);
        let conv = conv_of(&fx);
        assert!(
            conv.get("preflight").is_none() && conv.get("refusal").is_none(),
            "{conv}"
        );
        assert_eq!(state_of(&conv), Some(serde_json::json!("queued")));
        let text = conv.to_string();
        assert!(!text.contains("E001") && !text.contains(old), "{text}");

        // A refusal drawn from the newer preflight, which is open.
        let fx = fixture("clinical/icu", true);
        let conv = conv_of(&fx);
        assert_eq!(conv["preflight"], "failed");
        assert_eq!(conv["refusal"], refusal);
        assert_eq!(state_of(&conv), Some(serde_json::json!("refused")));
        assert!(!conv.to_string().contains("E002"), "{conv}");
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
