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

/// The board of experiment `exp`: its champion, policy, budget, arms and
/// trials. `None` when there is no such experiment the options show.
pub fn board(src: &Sources, exp: &str, opts: &ViewOptions) -> Result<Option<ExpBoard>> {
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_experiments(&read, &[declared]);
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
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_experiments(&read, &[declared]);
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
    let read = read_ledger(src)?;
    let Some(declared) = find(&read, exp, opts)? else {
        return Ok(None);
    };
    let ledger = fold_experiments(&read, &[declared]);
    let f = &ledger.folds[0];
    let Some(arm_fold) = f.live_arm(arm) else {
        return Ok(None);
    };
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
    preflights: Vec<&'a PreflightRecorded>,
}

/// One trial of one revision: its newest `TrialQueued` and what followed.
struct TrialFold<'a> {
    queued: &'a TrialQueued,
    queued_pos: usize,
    approved_pos: Option<usize>,
    starts: Vec<(usize, &'a TrialStarted)>,
    ends: Vec<(usize, &'a TrialEnded)>,
    refused: Option<(usize, &'a TrialRefused)>,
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
            ExpRecord::PreflightRecorded(p) => self.arm_mut(&p.record.arm).preflights.push(p),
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
                            refused: None,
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
                    t.refused = Some((pos, r));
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
        let (pos, r) = self.refused?;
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
        .find(|p| p.record.config_fingerprint == fp)
        .map(|p| p.record.outcome.clone());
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
