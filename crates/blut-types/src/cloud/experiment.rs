// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The experiment views an export shows (docs/EXPORT_BOUNDARY.md §8): the
//! list, the board, the curves, the scorecard diff and the verdict history,
//! typed.
//!
//! Each mirrors its local view (`crate::experiment::view`) field for field,
//! less what never leaves: arm hypotheses and reasons, stored verdict
//! sentences (a label is rebuilt from the verdict's word), refusal amounts
//! and host text (a refusal is a kind and fixed text), queue holds' text,
//! phases, hosts, projects, tracker links, and every count of what was left
//! out. The engine fills them from admitted rows only: an id is an admitted
//! id of the engine's (`Ids`), a number a `Measure` of an admitted row, a
//! count an `Agg` over admitted rows.

use std::fmt::Debug;

use serde::Serialize;

use super::{Agg, Classified, Digest, Grammar, Ident, Measure, Name, Template, Word, id_shaped};
use crate::experiment::view::{ArmStatus, CurveSide, CurveSource, TrialState};
use crate::experiment::{
    ChangeCause, Decision, Direction, HeadlineWord, MetricRole, PreflightOutcome, PromotionPolicy,
    StatsLevel, TrialOutcome, TrialRefusal, TrialRole, VerdictAction,
};

/// The admitted ids an export names, the engine's
/// (`blut::export::token::Open<K>`).
pub trait Ids {
    /// A job.
    type Job: Classified + Clone + Debug + PartialEq;
    /// A registered model.
    type Model: Classified + Clone + Debug + PartialEq;
    /// An experiment.
    type Experiment: Classified + Clone + Debug + PartialEq;
    /// A tenant.
    type Tenant: Classified + Clone + Debug + PartialEq;
}

/// The grammar of a model pointer: `model://<name>@<alias>`, the name an
/// [`Ident`], the alias one word of `[A-Za-z0-9_][A-Za-z0-9_.-]*` of at most
/// 64 bytes, with no id-shaped part.
#[derive(Clone, Copy, Debug)]
pub struct Pointer;

impl Grammar for Pointer {
    fn admits(text: &str) -> bool {
        text.strip_prefix("model://")
            .and_then(|rest| rest.rsplit_once('@'))
            .is_some_and(|(name, alias)| {
                let mut bytes = alias.bytes();
                Ident::admits(name)
                    && alias.len() <= 64
                    && bytes
                        .next()
                        .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && bytes.all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
                    && !id_shaped(alias)
            })
    }
}

/// A code enum's variant as the [`Word`] its serde name is.
pub trait Worded {
    /// The word.
    fn word(&self) -> Word;
}

macro_rules! worded {
    ($ty:ty { $($variant:pat => $text:literal),* $(,)? }) => {
        impl Worded for $ty {
            fn word(&self) -> Word {
                match self {
                    $($variant => crate::word!($text),)*
                }
            }
        }
    };
}

worded!(ArmStatus {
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
});

worded!(TrialState {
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
});

worded!(TrialRole {
    TrialRole::Train => "train",
    TrialRole::Eval => "eval",
    TrialRole::ChampionEval => "champion_eval",
});

worded!(TrialOutcome {
    TrialOutcome::Completed => "completed",
    TrialOutcome::EarlyStopped => "early_stopped",
    TrialOutcome::Diverged => "diverged",
    TrialOutcome::Oom => "oom",
    TrialOutcome::Preempted => "preempted",
    TrialOutcome::Failed => "failed",
    TrialOutcome::Cancelled => "cancelled",
    TrialOutcome::Lost => "lost",
    TrialOutcome::BudgetExhausted => "budget_exhausted",
    TrialOutcome::TimedOut => "timed_out",
    TrialOutcome::NotAdmitted => "not_admitted",
    TrialOutcome::Refused => "refused",
});

worded!(PromotionPolicy {
    PromotionPolicy::Auto => "auto",
    PromotionPolicy::Approve => "approve",
});

worded!(StatsLevel {
    StatsLevel::Checkpoint => "checkpoint",
    StatsLevel::Config => "config",
    StatsLevel::Auto => "auto",
});

worded!(VerdictAction {
    VerdictAction::AwaitingApproval => "awaiting_approval",
    VerdictAction::Auto => "auto",
    VerdictAction::None => "none",
});

worded!(HeadlineWord {
    HeadlineWord::Win => "win",
    HeadlineWord::Loss => "loss",
    HeadlineWord::NoGain => "no_gain",
    HeadlineWord::CantTell => "cant_tell",
    HeadlineWord::CantCompare => "cant_compare",
    HeadlineWord::Reported => "reported",
});

worded!(ChangeCause {
    ChangeCause::Set => "set",
    ChangeCause::Promote => "promote",
    ChangeCause::Rollback => "rollback",
    ChangeCause::Repin => "repin",
    ChangeCause::Override => "override",
    ChangeCause::External => "external",
});

worded!(MetricRole {
    MetricRole::Target => "target",
    MetricRole::Guardrail => "guardrail",
    MetricRole::Cost => "cost",
    MetricRole::Info => "info",
});

worded!(Direction {
    Direction::Minimize => "minimize",
    Direction::Maximize => "maximize",
});

worded!(CurveSide {
    CurveSide::Champion => "champion",
    CurveSide::Challenger => "challenger",
});

worded!(CurveSource {
    CurveSource::Lineage => "lineage",
    CurveSource::StatusLog => "status_log",
});

worded!(Decision {
    Decision::Promote => "promote",
    Decision::Reject { .. } => "reject",
    Decision::Indeterminate { .. } => "indeterminate",
    Decision::NotComparable { .. } => "not_comparable",
    Decision::Reported => "reported",
});

worded!(PreflightOutcome {
    PreflightOutcome::Passed => "passed",
    PreflightOutcome::Partial { .. } => "partial",
    PreflightOutcome::Failed => "failed",
    PreflightOutcome::Skipped { .. } => "skipped",
});

worded!(TrialRefusal {
    TrialRefusal::Budget { .. } => "budget",
    TrialRefusal::Deadline => "deadline",
    TrialRefusal::ApprovalPending => "approval_pending",
    TrialRefusal::AttemptsExhausted => "attempts_exhausted",
    TrialRefusal::NotComparable => "not_comparable",
    TrialRefusal::ChampionMissing => "champion_missing",
    TrialRefusal::ChampionExternal => "champion_external",
    TrialRefusal::ArmClosed => "arm_closed",
    TrialRefusal::HostConfig { .. } => "host_config",
    TrialRefusal::Preflight { .. } => "preflight",
});

/// A verdict's label, rebuilt from its headline word: fixed text.
pub fn verdict_label(word: HeadlineWord) -> Template {
    match word {
        HeadlineWord::Win => crate::template!("win"),
        HeadlineWord::Loss => crate::template!("loss"),
        HeadlineWord::NoGain => crate::template!("no gain"),
        HeadlineWord::CantTell => crate::template!("can't tell yet"),
        HeadlineWord::CantCompare => crate::template!("can't compare"),
        HeadlineWord::Reported => crate::template!("reported"),
    }
}

/// A refusal in fixed text: its kind's sentence, never an amount, a host's
/// reason or a preflight's codes.
pub fn refusal_text(refusal: &TrialRefusal) -> Template {
    match refusal {
        TrialRefusal::Budget { .. } => crate::template!("refused: over the GPU budget"),
        TrialRefusal::Deadline => crate::template!("refused: past the deadline"),
        TrialRefusal::ApprovalPending => crate::template!("refused: waits for approval"),
        TrialRefusal::AttemptsExhausted => crate::template!("refused: no attempts left"),
        TrialRefusal::NotComparable => {
            crate::template!("refused: not comparable with the champion")
        }
        TrialRefusal::ChampionMissing => crate::template!("refused: there is no champion"),
        TrialRefusal::ChampionExternal => {
            crate::template!("refused: the champion moved outside blut exp")
        }
        TrialRefusal::ArmClosed => crate::template!("refused: the arm is closed"),
        TrialRefusal::HostConfig { .. } => crate::template!("refused by the host"),
        TrialRefusal::Preflight { .. } => crate::template!("refused: the preflight failed"),
    }
}

/// A refusal: its kind and fixed text.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Refusal {
    /// The kind (`budget`, `deadline`, ...).
    pub kind: Word,
    /// Its sentence.
    pub text: Template,
}

impl Refusal {
    /// `refusal`, typed.
    pub fn of(refusal: &TrialRefusal) -> Self {
        Self {
            kind: refusal.word(),
            text: refusal_text(refusal),
        }
    }
}

/// Every experiment an export shows.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ExpList<I: Ids> {
    /// The experiments, by tenant and name.
    pub experiments: Vec<ExpSummary<I>>,
}

/// One experiment.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ExpSummary<I: Ids> {
    /// Its name.
    pub experiment: I::Experiment,
    /// Its tenant.
    pub tenant: I::Tenant,
    /// The model it trains, when its name is a name.
    pub model: Option<Name<Ident>>,
    /// Its recipe, likewise.
    pub recipe: Option<Name<Ident>>,
    /// When it was declared.
    pub declared_unix: Measure<i64>,
    /// How a winner is promoted.
    pub promotion: Word,
    /// The level its statistics are drawn at.
    pub level: Word,
    /// How many arms are shown.
    pub arms: Agg<u64>,
    /// How many shown trials are live.
    pub live: Agg<u64>,
    /// Whether it is paused.
    pub paused: Measure<bool>,
    /// Its champion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion: Option<ChampionView<I>>,
    /// Its newest shown verdict.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_verdict: Option<VerdictBrief>,
}

/// The champion of an experiment's model.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ChampionView<I: Ids> {
    /// The checkpoint the registry's `@champion` pointer names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pointer: Option<I::Model>,
    /// The checkpoint it points at.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_hash: Option<I::Model>,
    /// The arm it came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arm: Option<Name<Ident>>,
    /// Its seed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<Measure<u64>>,
    /// Since when.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub since_unix: Option<Measure<i64>>,
    /// The suite it was scored on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suite_hash: Option<Digest>,
    /// Why it moved last.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause: Option<Word>,
    /// Whether the pointer and the ledger agree: both shown, and the same.
    pub consistent: Measure<bool>,
    /// Whether it was set outside `blut exp`.
    pub external: Measure<bool>,
}

/// A verdict, briefly.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct VerdictBrief {
    /// Its id.
    pub verdict_id: Digest,
    /// The arm it judged.
    pub arm: Name<Ident>,
    /// When.
    pub at_unix: Measure<i64>,
    /// The level of its statistics.
    pub level: Word,
    /// What it decided: the kind of its decision.
    pub decision: Word,
    /// What was done about it.
    pub action: Word,
    /// Which look of the sequential test it was.
    pub look: Measure<u32>,
    /// Its headline word.
    pub word: Word,
    /// Its label, rebuilt from its word ([`verdict_label`]).
    pub label: Template,
    /// How many seeds per arm would settle it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seeds_needed: Option<Measure<u32>>,
    /// Whether a later move of the champion makes it stale.
    pub stale: Measure<bool>,
}

/// A metric of the promotion policy.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct PolicyRow {
    /// Its name.
    pub metric: Name<Ident>,
    /// Its role.
    pub role: Word,
    /// Which way is better.
    pub direction: Word,
    /// The smallest effect that counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_effect: Option<Measure<f64>>,
    /// The margin of a guardrail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<Measure<f64>>,
}

/// The budget: its limits, and what the shown trials spent.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct BudgetView {
    /// The GPU time limit, in ms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_ms_limit: Option<Measure<u64>>,
    /// The GPU time the shown trials spent.
    pub gpu_ms_spent: Agg<u64>,
    /// The GPU time the shown live trials reserved.
    pub gpu_ms_reserved: Agg<u64>,
    /// The wall time limit, in ms.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_ms_limit: Option<Measure<u64>>,
    /// The wall time the shown trials spent.
    pub wall_ms_spent: Agg<u64>,
    /// The spending limit, in micro-dollars.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usd_micros_limit: Option<Measure<u64>>,
}

/// A trial's headline metric.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct HeadlineMetric {
    /// The metric.
    pub metric: Name<Ident>,
    /// Its value in the trial's scorecard.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Measure<f64>>,
}

/// One trial.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct TrialRow<I: Ids> {
    /// Its id, `<experiment>.<arm>.s<seed>`, when that is a name.
    pub trial_id: Option<Name<Ident>>,
    /// Its seed.
    pub seed: Measure<u64>,
    /// Its seed's index.
    pub seed_index: Measure<u32>,
    /// The arm revision it ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<Measure<u32>>,
    /// The attempt of its newest job.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attempt: Option<Measure<u32>>,
    /// Its newest job's role.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Word>,
    /// Its newest job.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<I::Job>,
    /// Its state.
    pub state: Word,
    /// Its priority in the queue.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<Measure<i8>>,
    /// How long it ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<Measure<u64>>,
    /// How its newest job ended.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Word>,
    /// Its headline metric.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headline: Option<HeadlineMetric>,
    /// The scorecard that scored it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scored: Option<Digest>,
}

/// One arm.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ArmRow<I: Ids> {
    /// Its name.
    pub arm: Name<Ident>,
    /// Its current revision.
    pub revision: Measure<u32>,
    /// Whether it is a control arm.
    pub control: Measure<bool>,
    /// Its configuration fingerprint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<Digest>,
    /// Its state.
    pub state: Word,
    /// The checkpoint its pointer names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias: Option<I::Model>,
    /// How its newest preflight of this config ended.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preflight: Option<Word>,
    /// Its shown trials.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trials: Vec<TrialRow<I>>,
    /// Its newest shown verdict.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict: Option<VerdictBrief>,
    /// Why its newest trial was refused, when none started since.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
}

/// An experiment's board.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ExpBoard<I: Ids> {
    /// When it was drawn.
    pub generated_unix_ms: Measure<u64>,
    /// The experiment.
    pub experiment: ExpSummary<I>,
    /// Its promotion policy.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub policy: Vec<PolicyRow>,
    /// Its arms.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub arms: Vec<ArmRow<I>>,
    /// Its budget.
    pub budget: BudgetView,
}

/// `[step, value]`.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct CurvePoint(pub Measure<i64>, pub Measure<f64>);

/// One trial's curve of one metric.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct CurveSeries<I: Ids> {
    /// The arm.
    pub arm: Name<Ident>,
    /// Which side.
    pub side: Word,
    /// The trial.
    pub trial_id: Option<Name<Ident>>,
    /// Its seed.
    pub seed: Measure<u64>,
    /// Its train job.
    pub job_id: I::Job,
    /// The node of the job.
    pub node: Measure<u32>,
    /// The metric.
    pub metric: Name<Ident>,
    /// Whether the job runs.
    pub live: Measure<bool>,
    /// Where the points come from.
    pub source: Word,
    /// How many points there were before downsampling.
    pub total_points: Measure<u64>,
    /// The points.
    pub points: Vec<CurvePoint>,
}

/// The curves of an arm beside the champion arm's.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct CurveSet<I: Ids> {
    /// The experiment.
    pub experiment: I::Experiment,
    /// The arm.
    pub arm: Name<Ident>,
    /// The champion's arm.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion_arm: Option<Name<Ident>>,
    /// The metrics.
    pub metrics: Vec<Name<Ident>>,
    /// The series.
    pub series: Vec<CurveSeries<I>>,
}

/// One metric of a scorecard diff.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct DiffRow {
    /// The metric.
    pub metric: Name<Ident>,
    /// Its role in the policy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Word>,
    /// Which way is better.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<Word>,
    /// The champion's value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion: Option<Measure<f64>>,
    /// The challenger's value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub challenger: Option<Measure<f64>>,
}

/// The scorecard of an arm beside the champion's.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ScorecardDiff<I: Ids> {
    /// The experiment.
    pub experiment: I::Experiment,
    /// The arm.
    pub arm: Name<Ident>,
    /// The champion checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion_model: Option<I::Model>,
    /// Its scorecard.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion_scorecard: Option<Digest>,
    /// The challenger checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub challenger_model: Option<I::Model>,
    /// Its scorecard.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub challenger_scorecard: Option<Digest>,
    /// Whether the two were measured the same way.
    pub comparable: Measure<bool>,
    /// What differs in how they were measured, by key.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mismatches: Vec<Name<Ident>>,
    /// The metrics.
    pub rows: Vec<DiffRow>,
}

/// A verdict of the history.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct VerdictEntry<I: Ids> {
    /// The verdict.
    pub verdict: VerdictBrief,
    /// The champion it was judged against.
    pub champion_model_id: I::Model,
}

/// A move of the champion.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct ChampionChangeRow<I: Ids> {
    /// When.
    pub at_unix: Measure<i64>,
    /// Why.
    pub cause: Word,
    /// From which checkpoint, when shown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from: Option<I::Model>,
    /// To which.
    pub to: I::Model,
    /// The arm it came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arm: Option<Name<Ident>>,
    /// The verdict it rests on, when shown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict_id: Option<Digest>,
}

/// Every shown verdict of an experiment and every move of its champion
/// whose checkpoint is shown.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(bound = "")]
pub struct VerdictHistory<I: Ids> {
    /// The experiment.
    pub experiment: I::Experiment,
    /// The verdicts, oldest first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub verdicts: Vec<VerdictEntry<I>>,
    /// The moves, oldest first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub champion_changes: Vec<ChampionChangeRow<I>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model pointer is a name, an `@` and an alias; nothing else is.
    #[test]
    fn a_pointer_names_a_model_and_an_alias() {
        for ok in ["model://digits@champion", "model://digits@arm.conv.s7"] {
            assert!(Pointer::admits(ok), "{ok}");
        }
        for bad in [
            "digits@champion",
            "model://digits",
            "model://Ward 7@x",
            "model://d@20270101",
        ] {
            assert!(!Pointer::admits(bad), "{bad}");
        }
    }

    /// A refusal's text names no amount, whatever the refusal recorded.
    #[test]
    fn a_refusal_is_its_kind_and_fixed_text() {
        let refusal = Refusal::of(&TrialRefusal::Budget {
            projected_gpu_ms: 7_200_000,
            remaining_gpu_ms: 1_800_000,
        });
        let json = serde_json::to_string(&refusal).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"budget","text":"refused: over the GPU budget"}"#
        );
    }
}
