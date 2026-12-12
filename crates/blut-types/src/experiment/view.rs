// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The board, list, curve and verdict views shared by the CLI, the TUI, the
//! web pages and the SDK. Written by package EX-view (docs/EXPERIMENTS.md §8).
//!
//! The engine's `exp::view` fills them from what is recorded, and its
//! `exp::render` turns them into text; every front end shows these values and
//! computes none of its own. A value that is not known is `None`, never `0`.
//! A view holds no statistic the verdict did not record.
//!
//! The JSON forms carry a schema tag each: [`EXP_LIST_SCHEMA`],
//! [`EXP_BOARD_SCHEMA`], [`EXP_CURVES_SCHEMA`], [`EXP_SCORECARD_DIFF_SCHEMA`]
//! and [`EXP_VERDICTS_SCHEMA`]. The two state enums read a state a later
//! version adds as `Unknown`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::champion::ChangeCause;
use super::headline::{Headline, HeadlineWord};
use super::preflight::PreflightOutcome;
use super::score::{Decision, Mismatch, VerdictAction};
use super::spec::{ArgDelta, Direction, MetricRole, PromotionPolicy, StatsLevel};
use super::trial::{TrialOutcome, TrialRole};
use crate::builder::is_default;
use crate::queue::Estimate;

/// Schema tag of an [`ExpList`].
pub const EXP_LIST_SCHEMA: &str = "blut.exp-list/v1";
/// Schema tag of an [`ExpBoard`].
pub const EXP_BOARD_SCHEMA: &str = "blut.exp-board/v1";
/// Schema tag of a [`CurveSet`].
pub const EXP_CURVES_SCHEMA: &str = "blut.exp-curves/v1";
/// Schema tag of a [`ScorecardDiff`].
pub const EXP_SCORECARD_DIFF_SCHEMA: &str = "blut.exp-scorecard-diff/v1";
/// Schema tag of a [`VerdictHistory`].
pub const EXP_VERDICTS_SCHEMA: &str = "blut.exp-verdicts/v1";
/// What to run when [`ChampionView::consistent`] is false.
pub const RECONCILE_HINT: &str = "blut exp reconcile";

// ── the champion and verdicts ───────────────────────────────────────

/// The champion as the ledger records it, checked against the registry.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChampionView {
    /// What `@champion` points at in the registry now. `None` when it is
    /// unset or there is no registry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
    /// The checkpoint the newest `ChampionChanged` made champion. `None`
    /// when the ledger records no move and only the registry has a pointer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_hash: Option<String>,
    /// The arm it was trained in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// Its seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Since when, in Unix seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_unix: Option<i64>,
    /// The suite it was scored with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suite_hash: Option<String>,
    /// Why it moved last.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<ChangeCause>,
    /// The registry points where the ledger says. When false, the champion
    /// moved outside `blut exp` and [`RECONCILE_HINT`] records it.
    pub consistent: bool,
    /// The last move was made outside `blut exp` and recorded by reconcile
    /// (cause `External`, D2).
    #[serde(default, skip_serializing_if = "is_default")]
    pub external: bool,
}

impl ChampionView {
    /// A champion with no recorded move and no pointer: fill it in with the
    /// `with_*` methods.
    pub fn new(consistent: bool) -> Self {
        Self {
            pointer: None,
            model_hash: None,
            arm: None,
            seed: None,
            since_unix: None,
            suite_hash: None,
            cause: None,
            consistent,
            external: false,
        }
    }
}

builders!(ChampionView {
    with_pointer(pointer: Option<String>),
    with_model_hash(model_hash: Option<String>),
    with_arm(arm: Option<String>),
    with_seed(seed: Option<u64>),
    with_since_unix(since_unix: Option<i64>),
    with_suite_hash(suite_hash: Option<String>),
    with_cause(cause: Option<ChangeCause>),
    with_external(external: bool),
});

/// One recorded verdict, in brief.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VerdictBrief {
    /// Its id.
    pub verdict_id: String,
    /// The arm it judged.
    pub arm: String,
    /// When it was recorded, in Unix seconds.
    pub at_unix: i64,
    /// What it is about (D6).
    pub level: StatsLevel,
    /// What it decided.
    pub decision: Decision,
    /// What follows from it.
    pub action: VerdictAction,
    /// Which look it was.
    pub look: u32,
    /// The headline's word.
    pub word: HeadlineWord,
    /// The headline's label as the board prints it: the word, with `1 seed`
    /// beside it for a checkpoint-level verdict (`WIN, 1 seed`).
    pub label: String,
    /// Seeds a side that would settle it, when it says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seeds_needed: Option<u32>,
    /// The champion moved after it, so it compares against a former one.
    #[serde(default, skip_serializing_if = "is_default")]
    pub stale: bool,
}

impl VerdictBrief {
    /// Verdict `verdict_id` on `arm`, recorded at `at_unix`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        verdict_id: impl Into<String>,
        arm: impl Into<String>,
        at_unix: i64,
        level: StatsLevel,
        decision: Decision,
        action: VerdictAction,
        look: u32,
        word: HeadlineWord,
        label: impl Into<String>,
    ) -> Self {
        Self {
            verdict_id: verdict_id.into(),
            arm: arm.into(),
            at_unix,
            level,
            decision,
            action,
            look,
            word,
            label: label.into(),
            seeds_needed: None,
            stale: false,
        }
    }
}

builders!(VerdictBrief {
    with_seeds_needed(seeds_needed: Option<u32>),
    with_stale(stale: bool),
});

// ── the list ────────────────────────────────────────────────────────

/// One experiment, as the list and the board's header show it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExpSummary {
    /// The experiment.
    pub experiment: String,
    /// Its tenant.
    pub tenant: String,
    /// The model name whose `@champion` it moves.
    pub model: String,
    /// The recipe that trains.
    pub recipe: String,
    /// When it was last declared, in Unix seconds.
    pub declared_unix: i64,
    /// Who moves `@champion`.
    pub promotion: PromotionPolicy,
    /// The verdict level it asks for.
    pub level: StatsLevel,
    /// How many arms it has.
    pub arms: u32,
    /// How many trials are queued or running, by the ledger.
    pub live: u32,
    /// No new trials start.
    #[serde(default, skip_serializing_if = "is_default")]
    pub paused: bool,
    /// The champion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<ChampionView>,
    /// The newest verdict of any arm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verdict: Option<VerdictBrief>,
}

impl ExpSummary {
    /// `experiment` of `tenant`, which trains `model` with `recipe`.
    pub fn new(
        experiment: impl Into<String>,
        tenant: impl Into<String>,
        model: impl Into<String>,
        recipe: impl Into<String>,
        declared_unix: i64,
    ) -> Self {
        Self {
            experiment: experiment.into(),
            tenant: tenant.into(),
            model: model.into(),
            recipe: recipe.into(),
            declared_unix,
            promotion: PromotionPolicy::default(),
            level: StatsLevel::default(),
            arms: 0,
            live: 0,
            paused: false,
            champion: None,
            last_verdict: None,
        }
    }
}

builders!(ExpSummary {
    with_promotion(promotion: PromotionPolicy),
    with_level(level: StatsLevel),
    with_arms(arms: u32),
    with_live(live: u32),
    with_paused(paused: bool),
    with_champion(champion: Option<ChampionView>),
    with_last_verdict(last_verdict: Option<VerdictBrief>),
});

/// Every experiment a caller may see (`blut exp list`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExpList {
    /// Always [`EXP_LIST_SCHEMA`].
    pub schema: String,
    /// By tenant, then name.
    pub experiments: Vec<ExpSummary>,
    /// Experiments left out of an export because their tenant is restricted
    /// or cannot be parsed.
    pub withheld_restricted: u32,
    /// Ledger lines that are not records.
    pub ledger_malformed: u64,
    /// Ledger lines of a kind a later version wrote.
    pub ledger_unknown: u64,
}

impl ExpList {
    /// These experiments.
    pub fn new(experiments: Vec<ExpSummary>) -> Self {
        Self {
            schema: EXP_LIST_SCHEMA.to_string(),
            experiments,
            withheld_restricted: 0,
            ledger_malformed: 0,
            ledger_unknown: 0,
        }
    }
}

builders!(ExpList {
    with_withheld_restricted(withheld_restricted: u32),
    with_ledger_malformed(ledger_malformed: u64),
    with_ledger_unknown(ledger_unknown: u64),
});

// ── the board ───────────────────────────────────────────────────────

/// How one metric counts, as declared.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyRow {
    /// The metric.
    pub metric: String,
    /// What it is for.
    pub role: MetricRole,
    /// Which way is better.
    pub direction: Direction,
    /// The smallest improvement worth having.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_effect: Option<f64>,
    /// How much worse is still acceptable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// Its unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl PolicyRow {
    /// `metric`, better in `direction`, counted as `role`.
    pub fn new(metric: impl Into<String>, role: MetricRole, direction: Direction) -> Self {
        Self {
            metric: metric.into(),
            role,
            direction,
            min_effect: None,
            margin: None,
            unit: None,
        }
    }
}

builders!(PolicyRow {
    with_min_effect(min_effect: Option<f64>),
    with_margin(margin: Option<f64>),
    with_unit(unit: Option<String>),
});

/// What the experiment may spend and has spent, as recorded.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetView {
    /// The GPU time it may use, in ms. `None`: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_ms_limit: Option<u64>,
    /// GPU time its ended jobs used.
    pub gpu_ms_spent: u64,
    /// GPU time its running jobs reserved.
    pub gpu_ms_reserved: u64,
    /// The wall time it may use, in ms. `None`: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_ms_limit: Option<u64>,
    /// Wall time its ended jobs took.
    pub wall_ms_spent: u64,
    /// The money it may spend, in millionths of a US dollar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usd_micros_limit: Option<u64>,
}

impl BudgetView {
    /// Nothing spent and no limit.
    pub fn new() -> Self {
        Self::default()
    }
}

builders!(BudgetView {
    with_gpu_ms_limit(gpu_ms_limit: Option<u64>),
    with_gpu_ms_spent(gpu_ms_spent: u64),
    with_gpu_ms_reserved(gpu_ms_reserved: u64),
    with_wall_ms_limit(wall_ms_limit: Option<u64>),
    with_wall_ms_spent(wall_ms_spent: u64),
    with_usd_micros_limit(usd_micros_limit: Option<u64>),
});

/// Where an arm is. When several hold, the first in this order is shown.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArmStatus {
    /// It is the champion's arm.
    Promoted,
    /// A verdict was against it, and a person agreed.
    Rejected,
    /// It is not worth more trials.
    Killed,
    /// It waits.
    Parked,
    /// Its author took it back.
    Withdrawn,
    /// Its current revision has a verdict.
    Scored,
    /// A trial is being scored, or one was scored and the verdict is not in.
    Scoring,
    /// A trial is training.
    Running,
    /// A trial waits to start or to be admitted.
    Queued,
    /// A trial waits for `blut exp approve`.
    AwaitingApproval,
    /// Every trial ended, and none was scored.
    Ended,
    /// No trial was queued.
    Draft,
    /// A state a later version added.
    #[serde(other)]
    Unknown,
}

impl ArmStatus {
    /// The snake_case name, as in the JSON form.
    pub fn as_str(self) -> &'static str {
        match self {
            ArmStatus::Promoted => "promoted",
            ArmStatus::Rejected => "rejected",
            ArmStatus::Killed => "killed",
            ArmStatus::Parked => "parked",
            ArmStatus::Withdrawn => "withdrawn",
            ArmStatus::Scored => "scored",
            ArmStatus::Scoring => "scoring",
            ArmStatus::Running => "running",
            ArmStatus::Queued => "queued",
            ArmStatus::AwaitingApproval => "awaiting_approval",
            ArmStatus::Ended => "ended",
            ArmStatus::Draft => "draft",
            ArmStatus::Unknown => "unknown",
        }
    }
}

/// Where a trial is: from its job in the host queue while it runs, from its
/// `TrialEnded` once it ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrialState {
    /// Queued, waiting for `blut exp approve`.
    AwaitingApproval,
    /// Waiting to start, or for the host to admit it.
    Queued,
    /// The host holds it ([`TrialRow::held_by`] says why).
    Held,
    /// Paused.
    Paused,
    /// Training.
    Running,
    /// Trained; its checkpoint is being scored or waits to be.
    Scoring,
    /// Its checkpoint has a scorecard.
    Scored,
    /// Stopped before the end: early, preempted, out of budget or never
    /// admitted.
    Stopped,
    /// Failed, diverged, ran out of memory or time, or was lost.
    Failed,
    /// Cancelled.
    Cancelled,
    /// The engine refused to run it.
    Refused,
    /// Not known: the queue could not be read, or a later version's state.
    #[serde(other)]
    Unknown,
}

impl TrialState {
    /// The snake_case name, as in the JSON form.
    pub fn as_str(self) -> &'static str {
        match self {
            TrialState::AwaitingApproval => "awaiting_approval",
            TrialState::Queued => "queued",
            TrialState::Held => "held",
            TrialState::Paused => "paused",
            TrialState::Running => "running",
            TrialState::Scoring => "scoring",
            TrialState::Scored => "scored",
            TrialState::Stopped => "stopped",
            TrialState::Failed => "failed",
            TrialState::Cancelled => "cancelled",
            TrialState::Refused => "refused",
            TrialState::Unknown => "unknown",
        }
    }
}

/// Where a tracker mirrors a trial's run.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackerLink {
    /// The sink's name.
    pub sink: String,
    /// Its kind (`mlflow`, `wandb`, …).
    pub sink_kind: String,
    /// The run's id there.
    pub external_id: String,
    /// A link to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

impl TrackerLink {
    /// Run `external_id` in sink `sink` of kind `sink_kind`.
    pub fn new(
        sink: impl Into<String>,
        sink_kind: impl Into<String>,
        external_id: impl Into<String>,
    ) -> Self {
        Self {
            sink: sink.into(),
            sink_kind: sink_kind.into(),
            external_id: external_id.into(),
            url: None,
        }
    }
}

builders!(TrackerLink {
    with_url(url: Option<String>),
});

/// A trial's score on the experiment's first target metric, from its
/// scorecard.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HeadlineMetric {
    /// The metric.
    pub metric: String,
    /// Its value. `None` when the scorecard has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Its unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl HeadlineMetric {
    /// `metric` at `value`.
    pub fn new(metric: impl Into<String>, value: Option<f64>) -> Self {
        Self {
            metric: metric.into(),
            value,
            unit: None,
        }
    }
}

builders!(HeadlineMetric {
    with_unit(unit: Option<String>),
});

/// One trial of an arm: its newest job, and what holds or ended it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrialRow {
    /// `<exp>.<arm>.s<seed>`.
    pub trial_id: String,
    /// Its seed.
    pub seed: u64,
    /// That seed's place in the arm's list.
    pub seed_index: u32,
    /// The arm revision it belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u32>,
    /// The trial attempt of its newest job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    /// The role of its newest job. `None` before one started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<TrialRole>,
    /// Its newest job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    /// Where it is.
    pub state: TrialState,
    /// The label or stage of the job's node that runs or waits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// What holds that node, by name: `capacity`, `pool`, `paused`,
    /// `presence.cpu|ram|gpu`, `fair.cap` or `dependency`; any other hold
    /// by its full text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held_by: Vec<String>,
    /// Its ticket's priority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i8>,
    /// Its ticket's fair-share project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Its place among waiting tickets, from 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<u32>,
    /// How long the node has waited or run; for an ended job, its wall time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// How long the node is expected to take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<Estimate>,
    /// Where it runs or ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// How its newest job ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<TrialOutcome>,
    /// Its score on the first target metric.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headline: Option<HeadlineMetric>,
    /// The scorecard of its checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored: Option<String>,
    /// Where trackers mirror its runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tracker_links: Vec<TrackerLink>,
}

impl TrialRow {
    /// Trial `trial_id`, seed `seed` (number `seed_index`), in `state`.
    pub fn new(trial_id: impl Into<String>, seed: u64, seed_index: u32, state: TrialState) -> Self {
        Self {
            trial_id: trial_id.into(),
            seed,
            seed_index,
            revision: None,
            attempt: None,
            role: None,
            job_id: None,
            state,
            phase: None,
            held_by: Vec::new(),
            priority: None,
            project: None,
            queue_position: None,
            elapsed_ms: None,
            estimate: None,
            host: None,
            outcome: None,
            headline: None,
            scored: None,
            tracker_links: Vec::new(),
        }
    }
}

builders!(TrialRow {
    with_revision(revision: Option<u32>),
    with_attempt(attempt: Option<u32>),
    with_role(role: Option<TrialRole>),
    with_job_id(job_id: Option<String>),
    with_phase(phase: Option<String>),
    with_held_by(held_by: Vec<String>),
    with_priority(priority: Option<i8>),
    with_project(project: Option<String>),
    with_queue_position(queue_position: Option<u32>),
    with_elapsed_ms(elapsed_ms: Option<u64>),
    with_estimate(estimate: Option<Estimate>),
    with_host(host: Option<String>),
    with_outcome(outcome: Option<TrialOutcome>),
    with_headline(headline: Option<HeadlineMetric>),
    with_scored(scored: Option<String>),
    with_tracker_links(tracker_links: Vec<TrackerLink>),
});

/// One arm: its current revision, its trials and its newest verdict.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmRow {
    /// The arm.
    pub arm: String,
    /// Its current revision, from 1.
    pub revision: u32,
    /// Scored and reported, never promoted.
    #[serde(default, skip_serializing_if = "is_default")]
    pub control: bool,
    /// Why it should be better.
    pub hypothesis: String,
    /// What it started from.
    pub parent: String,
    /// Its config fingerprint.
    pub config_fingerprint: String,
    /// Where it is.
    pub state: ArmStatus,
    /// The checkpoint `@arm.<arm>` points at in the registry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    /// The trials of its current revision (of every revision when asked),
    /// by seed index.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trials: Vec<TrialRow>,
    /// Trials of earlier revisions left out.
    #[serde(default, skip_serializing_if = "is_default")]
    pub hidden_trials: u32,
    /// The newest verdict of its current revision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<VerdictBrief>,
    /// That verdict's sentence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headline: Option<Headline>,
    /// How its newest preflight for this revision went.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preflight: Option<PreflightOutcome>,
    /// The first 12 hex digits of its code snapshot id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// How its arguments differ from its parent's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deltas: Vec<ArgDelta>,
    /// Why it was closed, or why its last trial was refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ArmRow {
    /// Revision `revision` of `arm`, in `state`.
    pub fn new(
        arm: impl Into<String>,
        revision: u32,
        hypothesis: impl Into<String>,
        parent: impl Into<String>,
        config_fingerprint: impl Into<String>,
        state: ArmStatus,
    ) -> Self {
        Self {
            arm: arm.into(),
            revision,
            control: false,
            hypothesis: hypothesis.into(),
            parent: parent.into(),
            config_fingerprint: config_fingerprint.into(),
            state,
            alias: None,
            trials: Vec::new(),
            hidden_trials: 0,
            verdict: None,
            headline: None,
            preflight: None,
            code: None,
            deltas: Vec::new(),
            reason: None,
        }
    }
}

builders!(ArmRow {
    with_control(control: bool),
    with_alias(alias: Option<String>),
    with_trials(trials: Vec<TrialRow>),
    with_hidden_trials(hidden_trials: u32),
    with_verdict(verdict: Option<VerdictBrief>),
    with_headline(headline: Option<Headline>),
    with_preflight(preflight: Option<PreflightOutcome>),
    with_code(code: Option<String>),
    with_deltas(deltas: Vec<ArgDelta>),
    with_reason(reason: Option<String>),
});

/// One experiment in full (`blut exp board`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExpBoard {
    /// Always [`EXP_BOARD_SCHEMA`].
    pub schema: String,
    /// When it was read, in Unix ms; elapsed times are measured to it.
    pub generated_unix_ms: u64,
    /// The experiment, its champion and its newest verdict.
    pub experiment: ExpSummary,
    /// Its metrics and how each counts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub policy: Vec<PolicyRow>,
    /// Its arms, in the order they were made.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arms: Vec<ArmRow>,
    /// What it may spend and has spent.
    pub budget: BudgetView,
    /// The host queue could not be read; live trials show `unknown`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_error: Option<String>,
    /// Ledger lines that are not records.
    pub ledger_malformed: u64,
    /// Ledger lines of a kind a later version wrote.
    pub ledger_unknown: u64,
}

impl ExpBoard {
    /// The board of `experiment`, read at `generated_unix_ms`.
    pub fn new(generated_unix_ms: u64, experiment: ExpSummary, budget: BudgetView) -> Self {
        Self {
            schema: EXP_BOARD_SCHEMA.to_string(),
            generated_unix_ms,
            experiment,
            policy: Vec::new(),
            arms: Vec::new(),
            budget,
            queue_error: None,
            ledger_malformed: 0,
            ledger_unknown: 0,
        }
    }
}

builders!(ExpBoard {
    with_policy(policy: Vec<PolicyRow>),
    with_arms(arms: Vec<ArmRow>),
    with_queue_error(queue_error: Option<String>),
    with_ledger_malformed(ledger_malformed: u64),
    with_ledger_unknown(ledger_unknown: u64),
});

// ── curves ──────────────────────────────────────────────────────────

/// One point of a curve.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurvePoint {
    /// Where it is on the x axis: the update's `step`, else its `epoch`,
    /// else its place among the node's updates.
    pub step: i64,
    /// The value, always finite.
    pub value: f64,
}

impl CurvePoint {
    /// `value` at `step`.
    pub fn new(step: i64, value: f64) -> Self {
        Self { step, value }
    }
}

/// Whose curve it is.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveSide {
    /// A trial of the champion's arm.
    Champion,
    /// A trial of the arm asked for.
    Challenger,
}

/// Where a curve was read.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveSource {
    /// The lineage index, for an ended job.
    Lineage,
    /// The job's `status.jsonl`, for a live job or one not indexed.
    StatusLog,
}

/// One metric of the train node of one trial's train job.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurveSeries {
    /// The arm.
    pub arm: String,
    /// Champion or challenger.
    pub side: CurveSide,
    /// The trial.
    pub trial_id: String,
    /// Its seed.
    pub seed: u64,
    /// The train job.
    pub job_id: String,
    /// Its train node.
    pub node: u32,
    /// The metric.
    pub metric: String,
    /// The job still runs.
    #[serde(default, skip_serializing_if = "is_default")]
    pub live: bool,
    /// Where it was read.
    pub source: CurveSource,
    /// Finite points before downsampling.
    pub total_points: u64,
    /// The points, by step: the first and the last, and each bucket's
    /// lowest and highest.
    pub points: Vec<CurvePoint>,
}

impl CurveSeries {
    /// `metric` of node `node` of `job_id`, the train job of `trial_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arm: impl Into<String>,
        side: CurveSide,
        trial_id: impl Into<String>,
        seed: u64,
        job_id: impl Into<String>,
        node: u32,
        metric: impl Into<String>,
        source: CurveSource,
        points: Vec<CurvePoint>,
    ) -> Self {
        Self {
            arm: arm.into(),
            side,
            trial_id: trial_id.into(),
            seed,
            job_id: job_id.into(),
            node,
            metric: metric.into(),
            live: false,
            source,
            total_points: points.len() as u64,
            points,
        }
    }
}

builders!(CurveSeries {
    with_live(live: bool),
    with_total_points(total_points: u64),
});

/// The training curves of an arm beside the champion's (`blut exp curves`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurveSet {
    /// Always [`EXP_CURVES_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub experiment: String,
    /// The arm asked for.
    pub arm: String,
    /// The champion's arm, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion_arm: Option<String>,
    /// The metrics shown.
    pub metrics: Vec<String>,
    /// One per (trial, metric), champion side first.
    pub series: Vec<CurveSeries>,
}

impl CurveSet {
    /// The curves of `arm` of `experiment`.
    pub fn new(
        experiment: impl Into<String>,
        arm: impl Into<String>,
        metrics: Vec<String>,
        series: Vec<CurveSeries>,
    ) -> Self {
        Self {
            schema: EXP_CURVES_SCHEMA.to_string(),
            experiment: experiment.into(),
            arm: arm.into(),
            champion_arm: None,
            metrics,
            series,
        }
    }
}

builders!(CurveSet {
    with_champion_arm(champion_arm: Option<String>),
});

// ── scorecards and verdicts ─────────────────────────────────────────

/// One metric of two scorecards side by side.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiffRow {
    /// The metric's key in the scorecards.
    pub metric: String,
    /// What it is for, when the policy names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<MetricRole>,
    /// Which way is better, when the policy names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<Direction>,
    /// The champion's value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion: Option<f64>,
    /// The challenger's value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenger: Option<f64>,
    /// Challenger minus champion, when both have a value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Its unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl DiffRow {
    /// `metric` with the two values; the delta follows from them.
    pub fn new(metric: impl Into<String>, champion: Option<f64>, challenger: Option<f64>) -> Self {
        Self {
            metric: metric.into(),
            role: None,
            direction: None,
            champion,
            challenger,
            delta: champion.zip(challenger).map(|(a, b)| b - a),
            unit: None,
        }
    }
}

builders!(DiffRow {
    with_role(role: Option<MetricRole>),
    with_direction(direction: Option<Direction>),
    with_unit(unit: Option<String>),
});

/// An arm's scorecard beside the champion's.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScorecardDiff {
    /// Always [`EXP_SCORECARD_DIFF_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub experiment: String,
    /// The arm.
    pub arm: String,
    /// The champion's checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion_model: Option<String>,
    /// Its scorecard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub champion_scorecard: Option<String>,
    /// The arm's checkpoint that can be promoted (its first seed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenger_model: Option<String>,
    /// Its scorecard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub challenger_scorecard: Option<String>,
    /// Both exist, with one suite and equal comparability keys.
    pub comparable: bool,
    /// What differs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mismatches: Vec<Mismatch>,
    /// The policy's metrics first, then any other either scorecard has.
    pub rows: Vec<DiffRow>,
}

impl ScorecardDiff {
    /// The diff of `arm` of `experiment`.
    pub fn new(
        experiment: impl Into<String>,
        arm: impl Into<String>,
        comparable: bool,
        rows: Vec<DiffRow>,
    ) -> Self {
        Self {
            schema: EXP_SCORECARD_DIFF_SCHEMA.to_string(),
            experiment: experiment.into(),
            arm: arm.into(),
            champion_model: None,
            champion_scorecard: None,
            challenger_model: None,
            challenger_scorecard: None,
            comparable,
            mismatches: Vec::new(),
            rows,
        }
    }
}

builders!(ScorecardDiff {
    with_champion_model(champion_model: Option<String>),
    with_champion_scorecard(champion_scorecard: Option<String>),
    with_challenger_model(challenger_model: Option<String>),
    with_challenger_scorecard(challenger_scorecard: Option<String>),
    with_mismatches(mismatches: Vec<Mismatch>),
});

/// One recorded verdict with its sentence.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VerdictEntry {
    /// The verdict in brief.
    pub verdict: VerdictBrief,
    /// Its sentence.
    pub headline: Headline,
    /// The champion it compared against.
    pub champion_model_id: String,
    /// Who recorded it.
    pub by: String,
}

impl VerdictEntry {
    /// `verdict`, which says `headline`, against `champion_model_id`.
    pub fn new(
        verdict: VerdictBrief,
        headline: Headline,
        champion_model_id: impl Into<String>,
        by: impl Into<String>,
    ) -> Self {
        Self {
            verdict,
            headline,
            champion_model_id: champion_model_id.into(),
            by: by.into(),
        }
    }
}

/// One move of `@champion`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ChampionChangeRow {
    /// When, in Unix seconds.
    pub at_unix: i64,
    /// Why.
    pub cause: ChangeCause,
    /// The checkpoint before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The checkpoint after.
    pub to: String,
    /// Its arm.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm: Option<String>,
    /// The verdict it rests on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict_id: Option<String>,
    /// Made outside `blut exp` and recorded by reconcile.
    #[serde(default, skip_serializing_if = "is_default")]
    pub external: bool,
}

impl ChampionChangeRow {
    /// A move to `to` at `at_unix` because of `cause`.
    pub fn new(at_unix: i64, cause: ChangeCause, to: impl Into<String>) -> Self {
        Self {
            at_unix,
            cause,
            from: None,
            to: to.into(),
            arm: None,
            verdict_id: None,
            external: cause == ChangeCause::External,
        }
    }
}

builders!(ChampionChangeRow {
    with_from(from: Option<String>),
    with_arm(arm: Option<String>),
    with_verdict_id(verdict_id: Option<String>),
});

/// Every verdict of an experiment and every champion move, oldest first.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VerdictHistory {
    /// Always [`EXP_VERDICTS_SCHEMA`].
    pub schema: String,
    /// The experiment.
    pub experiment: String,
    /// Its verdicts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verdicts: Vec<VerdictEntry>,
    /// The moves of its model's `@champion`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub champion_changes: Vec<ChampionChangeRow>,
}

impl VerdictHistory {
    /// The history of `experiment`.
    pub fn new(
        experiment: impl Into<String>,
        verdicts: Vec<VerdictEntry>,
        champion_changes: Vec<ChampionChangeRow>,
    ) -> Self {
        Self {
            schema: EXP_VERDICTS_SCHEMA.to_string(),
            experiment: experiment.into(),
            verdicts,
            champion_changes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn states_are_plain_strings_and_a_later_one_reads_as_unknown() {
        assert_eq!(
            json!(ArmStatus::AwaitingApproval),
            json!("awaiting_approval")
        );
        assert_eq!(json!(TrialState::Scored), json!("scored"));
        for state in [ArmStatus::Promoted, ArmStatus::Draft, ArmStatus::Ended] {
            assert_eq!(json!(state), json!(state.as_str()));
        }
        for state in [TrialState::Held, TrialState::Refused, TrialState::Unknown] {
            assert_eq!(json!(state), json!(state.as_str()));
        }
        assert_eq!(
            serde_json::from_value::<ArmStatus>(json!("archived")).unwrap(),
            ArmStatus::Unknown
        );
        assert_eq!(
            serde_json::from_value::<TrialState>(json!("migrating")).unwrap(),
            TrialState::Unknown
        );
    }

    #[test]
    fn missing_values_are_left_out_never_zero() {
        let row = TrialRow::new("digits.conv.s0", 0, 0, TrialState::Queued);
        let text = serde_json::to_string(&row).unwrap();
        assert_eq!(
            text,
            r#"{"trial_id":"digits.conv.s0","seed":0,"seed_index":0,"state":"queued"}"#
        );
        assert_eq!(serde_json::from_str::<TrialRow>(&text).unwrap(), row);
        assert_eq!(
            json!(ChampionView::new(false)),
            json!({"consistent": false})
        );
        assert_eq!(DiffRow::new("m", Some(0.5), None).delta, None);
        assert_eq!(DiffRow::new("m", Some(0.5), Some(0.75)).delta, Some(0.25));
    }

    #[test]
    fn every_view_carries_its_schema_and_round_trips() {
        let summary = ExpSummary::new("digits", "default", "digits", "train", 1);
        let board = ExpBoard::new(1, summary.clone(), BudgetView::new());
        assert_eq!(board.schema, EXP_BOARD_SCHEMA);
        assert_eq!(ExpList::new(vec![summary]).schema, EXP_LIST_SCHEMA);
        assert_eq!(
            CurveSet::new("digits", "conv", vec![], vec![]).schema,
            EXP_CURVES_SCHEMA
        );
        assert_eq!(
            ScorecardDiff::new("digits", "conv", false, vec![]).schema,
            EXP_SCORECARD_DIFF_SCHEMA
        );
        assert_eq!(
            VerdictHistory::new("digits", vec![], vec![]).schema,
            EXP_VERDICTS_SCHEMA
        );
        let text = serde_json::to_string(&board).unwrap();
        assert_eq!(serde_json::from_str::<ExpBoard>(&text).unwrap(), board);
    }

    #[test]
    fn an_external_move_marks_itself() {
        assert!(ChampionChangeRow::new(1, ChangeCause::External, "h").external);
        assert!(!ChampionChangeRow::new(1, ChangeCause::Promote, "h").external);
    }
}
