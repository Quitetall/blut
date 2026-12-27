// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Custody, notices and summaries for lines of the experiment ledger,
//! `exp-ledger.jsonl` (one [`ExpRecord`] per line).
//!
//! Rules match a ledger line as raw JSON, so a kind this build does not know
//! still routes. A local sink gets a summary, built from the typed record
//! when the line parses as one. An off-box sink gets a [`LedgerNotice`]
//! only, of a line this build reads: a kind it knows, at the schema it
//! knows ([`EXP_LEDGER_SCHEMA`]).

use std::collections::{BTreeSet, HashMap};

use blut_types::cloud::{Classified, Ident, Name, Word};
use blut_types::experiment::{
    EXP_LEDGER_SCHEMA, ExpRecord, ExpVerdict, ScoredSubject, TrialOutcome, VerdictRecorded,
};
use blut_types::tenant::Tenant;
use blut_types::trust::{DataClass, SidecarJob, custody_allows_off_box};
use serde::Deserialize as _;
use serde::Serialize;
use serde_json::Value;

use crate::tailer::excerpt;

/// The longest name (experiment, arm, model, checkpoint) a summary carries.
const NAME_MAX_CHARS: usize = 64;
/// The longest reason text a summary carries, in characters.
const REASON_MAX_CHARS: usize = 200;

/// The custody of one ledger line: the record's `tenant`, and `Restricted`
/// data when that tenant is restricted or the line says `restricted`.
///
/// A missing, non-string or unparseable tenant fails closed: the line is
/// treated as restricted data, so its summary carries no reason text and it
/// leaves the box in no form. A tenant whose canonical form differs from
/// what was written (`" clinical/prod"`) counts as unparseable, as a job's
/// `tenant` marker does.
pub fn ledger_custody(value: &Value) -> (Tenant, DataClass) {
    let tenant = value
        .get("tenant")
        .and_then(Value::as_str)
        .and_then(|written| Tenant::parse(written).filter(|t| t.to_string() == written));
    match tenant {
        Some(tenant) if !tenant.is_restricted() => {
            let class = if value
                .get("data_class")
                .and_then(Value::as_str)
                .is_some_and(|class| class.eq_ignore_ascii_case("restricted"))
            {
                DataClass::Restricted
            } else {
                DataClass::Internal
            };
            (tenant, class)
        }
        Some(tenant) => (tenant, DataClass::Restricted),
        None => (Tenant::default(), DataClass::Restricted),
    }
}

/// What an off-box sink is told of one ledger line
/// (docs/EXPORT_BOUNDARY.md §8): the experiment's tenant, the event kind,
/// and a trial's job as a [`SidecarJob`]. Hashes, models, ids, verdicts,
/// reasons and hypotheses never leave, and nor does a name: an arm,
/// experiment or model is a name the user chose, and this sidecar cannot ask
/// the registry whether it spells a record the boundary withholds, as the
/// engine's exports do before they show one (G1).
#[derive(Clone, Debug, Serialize, Classified)]
pub struct LedgerNotice {
    tenant: Name<Ident>,
    kind: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    job: Option<SidecarJob>,
}

/// Whether the ledger line `value` is at the schema this build reads,
/// [`EXP_LEDGER_SCHEMA`]. A line of another, one a later BLUT wrote, may
/// hold fields this build would drop, so it is not read as a record.
fn known_schema(value: &Value) -> bool {
    value.get("schema").and_then(Value::as_str) == Some(EXP_LEDGER_SCHEMA)
}

/// What the lines of an experiment ledger that rest on a verdict stand on,
/// read from the whole ledger: each recording of each scorecard, the jobs
/// each trial started, each verdict, by tenant, experiment and id, and the
/// lines it could not read.
///
/// It vouches only for what it read: a verdict of an experiment with a line
/// it could not read is backed by nothing, since that line may be the job of
/// a trial behind it. The default backing read nothing, and backs nothing.
#[derive(Debug, Default)]
pub struct Backing {
    /// Each recording of a scorecard. `None` for a subject this build does
    /// not know, which backs nothing.
    scorecards: HashMap<Key, Vec<Option<Scored>>>,
    /// The jobs each trial started.
    trials: HashMap<Key, Vec<String>>,
    /// Each verdict recorded under an id.
    verdicts: HashMap<Key, Vec<ExpVerdict>>,
    /// The lines it could not read.
    unread: Unread,
}

/// The lines of a ledger a [`Backing`] could not read, by what they name.
#[derive(Debug, Default)]
enum Unread {
    /// It read every line.
    Nothing,
    /// Lines that name these experiments.
    Experiments(BTreeSet<String>),
    /// A line that names no experiment as text, or the ledger itself.
    #[default]
    Everything,
}

impl Unread {
    /// One more line it could not read, naming `experiment`.
    fn add(&mut self, experiment: Option<&str>) {
        *self = match (std::mem::take(self), experiment) {
            (Self::Everything, _) | (_, None) => Self::Everything,
            (Self::Nothing, Some(experiment)) => {
                Self::Experiments(BTreeSet::from([experiment.to_string()]))
            }
            (Self::Experiments(mut experiments), Some(experiment)) => {
                experiments.insert(experiment.to_string());
                Self::Experiments(experiments)
            }
        };
    }

    /// Whether a line it could not read may belong to `experiment`.
    fn covers(&self, experiment: &str) -> bool {
        match self {
            Self::Nothing => false,
            Self::Experiments(experiments) => experiments.contains(experiment),
            Self::Everything => true,
        }
    }
}

/// A tenant as written, an experiment, and an id in it.
type Key = (String, String, String);

/// One recording of a scorecard: the jobs behind it (its evaluation job,
/// and for a trial's checkpoint the run that trained it) and the
/// checkpoint it scored.
#[derive(Debug)]
struct Scored {
    jobs: Vec<String>,
    model: String,
}

impl Backing {
    /// The backing of the ledger at `path`. A ledger that does not read
    /// backs nothing, so every line that rests on a verdict is held.
    pub fn read(path: &std::path::Path) -> Self {
        std::fs::read_to_string(path)
            .map(|text| Self::of_ledger(&text))
            .unwrap_or_default()
    }

    /// The backing of the ledger text `text`, one record per whole line.
    ///
    /// A line this build does not read (not a JSON object of a kind it
    /// knows at [`EXP_LEDGER_SCHEMA`], or one with a duplicate field) backs
    /// nothing and holds every verdict
    /// of the experiment it names, or of every experiment when it names
    /// none as text. A blank line holds nothing, and nor does the text
    /// after the last newline: a line still being written comes after every
    /// line judged against this backing.
    pub fn of_ledger(text: &str) -> Self {
        let mut backing = Self {
            unread: Unread::Nothing,
            ..Self::default()
        };
        for line in text.split_inclusive('\n') {
            let Some(line) = line.strip_suffix('\n') else {
                continue;
            };
            if line.trim().is_empty() {
                continue;
            }
            // The record is parsed from the text, which refuses a duplicate
            // field that a `Value` would keep only the last of.
            let value = serde_json::from_str::<Value>(line).ok();
            let record = value
                .as_ref()
                .filter(|value| known_schema(value))
                .and_then(|_| serde_json::from_str::<ExpRecord>(line).ok());
            let Some(record) = record else {
                let named = value.as_ref().and_then(|value| value.get("experiment"));
                backing.unread.add(named.and_then(Value::as_str));
                continue;
            };
            let Some(experiment) = record.experiment() else {
                continue;
            };
            let key = |id: &str| {
                (
                    record.tenant().to_string(),
                    experiment.to_string(),
                    id.to_string(),
                )
            };
            match &record {
                ExpRecord::ScorecardRecorded(r) => {
                    let card = &r.scorecard;
                    let eval = card.provenance.eval_job_id.clone();
                    // One drawn from a line marked restricted, or with no
                    // mark, backs nothing (docs/EXPORT_BOUNDARY.md §9).
                    let scored = match &card.subject {
                        _ if card.provenance.restricted => None,
                        ScoredSubject::Champion { model_id, .. } => Some(Scored {
                            jobs: vec![eval],
                            model: model_id.clone(),
                        }),
                        ScoredSubject::Trial {
                            run_uid, model_id, ..
                        } => Some(Scored {
                            jobs: vec![eval, run_uid.clone()],
                            model: model_id.clone(),
                        }),
                        _ => None,
                    };
                    backing
                        .scorecards
                        .entry(key(&r.scorecard_id))
                        .or_default()
                        .push(scored);
                }
                ExpRecord::TrialStarted(r) => backing
                    .trials
                    .entry(key(&r.trial_id))
                    .or_default()
                    .push(r.job_id.clone()),
                ExpRecord::TrialEnded(r) => backing
                    .trials
                    .entry(key(&r.trial_id))
                    .or_default()
                    .push(r.job_id.clone()),
                ExpRecord::VerdictRecorded(r) => backing
                    .verdicts
                    .entry(key(&r.verdict_id))
                    .or_default()
                    .push(r.verdict.clone()),
                _ => {}
            }
        }
        backing
    }

    /// The checkpoints `verdict`, of experiment `experiment` of `tenant`,
    /// was computed from, when every job behind it is one `job_of` admits:
    /// a recording of each scorecard it names whose jobs are all admitted,
    /// every job of every trial of its seeds (at least one for a seed whose
    /// outcome says a job ran), and its champion among the checkpoints its
    /// champion's scorecards scored (their evaluation jobs read the
    /// champion). `None` holds it, and so does a line of the experiment the
    /// backing could not read.
    fn verdict(
        &self,
        tenant: &str,
        experiment: &str,
        verdict: &ExpVerdict,
        job_of: &mut dyn FnMut(&str) -> Option<SidecarJob>,
    ) -> Option<BTreeSet<String>> {
        if self.unread.covers(experiment) {
            return None;
        }
        let key = |id: &str| (tenant.to_string(), experiment.to_string(), id.to_string());
        let mut card = |id: &String| -> Option<String> {
            self.scorecards
                .get(&key(id))?
                .iter()
                .flatten()
                .find(|scored| scored.jobs.iter().all(|job| job_of(job).is_some()))
                .map(|scored| scored.model.clone())
        };
        let champions = verdict
            .champion_scorecards
            .iter()
            .map(&mut card)
            .collect::<Option<BTreeSet<String>>>()?;
        if !verdict.champion_model_id.is_empty() && !champions.contains(&verdict.champion_model_id)
        {
            return None;
        }
        let mut models = champions;
        for id in verdict.challenger_scorecards.iter().chain(
            verdict
                .seeds
                .iter()
                .filter_map(|seed| seed.scorecard_id.as_ref()),
        ) {
            models.insert(card(id)?);
        }
        for seed in &verdict.seeds {
            let trial = blut_types::experiment::trial_id(experiment, &verdict.arm, seed.seed);
            let jobs = self.trials.get(&key(&trial)).map_or(&[][..], Vec::as_slice);
            if jobs.is_empty() && ran_a_job(seed.outcome) {
                return None;
            }
            for job in jobs {
                job_of(job)?;
            }
        }
        Some(models)
    }

    /// The checkpoints the verdict `record` was computed from, when the
    /// backing holds it ([`Self::verdict_by_id`]). A backing read from a
    /// ledger without the line (another file, a copy cut short) does not
    /// know what it rests on.
    fn verdict_recorded(
        &self,
        record: &VerdictRecorded,
        job_of: &mut dyn FnMut(&str) -> Option<SidecarJob>,
    ) -> Option<BTreeSet<String>> {
        let key = (
            record.tenant.clone(),
            record.experiment.clone(),
            record.verdict_id.clone(),
        );
        if !self.verdicts.get(&key)?.contains(&record.verdict) {
            return None;
        }
        self.verdict_by_id(
            &record.tenant,
            &record.experiment,
            &record.verdict_id,
            job_of,
        )
    }

    /// The checkpoints the verdicts recorded as `id` were computed from,
    /// when there is one and every one is backed ([`Self::verdict`]).
    fn verdict_by_id(
        &self,
        tenant: &str,
        experiment: &str,
        id: &str,
        job_of: &mut dyn FnMut(&str) -> Option<SidecarJob>,
    ) -> Option<BTreeSet<String>> {
        let key = (tenant.to_string(), experiment.to_string(), id.to_string());
        let mut models = BTreeSet::new();
        for verdict in self.verdicts.get(&key).filter(|v| !v.is_empty())? {
            models.extend(self.verdict(tenant, experiment, verdict, job_of)?);
        }
        Some(models)
    }
}

/// The notice of the ledger line `value`, when it may leave: its tenant is
/// canonical and open, the line is not marked restricted, it is a kind this
/// build knows at [`EXP_LEDGER_SCHEMA`], no scorecard it is or rests on is
/// marked restricted (`provenance.restricted`, absent reads as marked), and
/// `admit` admits every job it names or rests
/// on, in its tenant: a trial's job, a scorecard's evaluation job and
/// trained run, a tracker link's run, a preflight's jobs, and every job
/// behind a verdict, a champion move or an arm disposition that rests on a
/// verdict, as `backing` finds them. Anything else is held whole.
///
/// A trial queued, approved or refused names no job, and the jobs its trial
/// starts later may be withheld: its notice beside the notices of the
/// trials started would count the trials that ran on withheld data, which
/// every export leaves out (§8). It is held (G3); a trial's notices are its
/// start and end, each with its admitted job.
pub fn ledger_notice(
    value: &Value,
    admit: &mut dyn FnMut(&str) -> Option<SidecarJob>,
    backing: &Backing,
) -> Option<LedgerNotice> {
    let (tenant, class) = ledger_custody(value);
    if class == DataClass::Restricted {
        return None;
    }
    if !known_schema(value) {
        return None;
    }
    let record = ExpRecord::deserialize(value).ok()?;
    let (written, experiment) = (record.tenant(), record.experiment().unwrap_or_default());
    let mut job_of = |id: &str| admit(id).filter(|job| job.tenant() == &tenant);
    let (kind, job) = match &record {
        ExpRecord::ExperimentDeclared(_) => (blut_types::word!("experiment_declared"), None),
        ExpRecord::ModelClaimed(_) => (blut_types::word!("model_claimed"), None),
        ExpRecord::ArmCreated(_) => (blut_types::word!("arm_created"), None),
        ExpRecord::ArmDisposition(r) => {
            // A person's act stands on nothing; one that rests on a verdict
            // stands on what that verdict does.
            if !r.reference.is_empty() {
                backing.verdict_by_id(written, experiment, &r.reference, &mut job_of)?;
            }
            (blut_types::word!("arm_disposition"), None)
        }
        // No job to judge, and its trial's jobs may be withheld (G3).
        ExpRecord::TrialQueued(_) | ExpRecord::TrialApproved(_) | ExpRecord::TrialRefused(_) => {
            return None;
        }
        ExpRecord::TrialStarted(r) => {
            (blut_types::word!("trial_started"), Some(job_of(&r.job_id)?))
        }
        ExpRecord::TrialEnded(r) => (blut_types::word!("trial_ended"), Some(job_of(&r.job_id)?)),
        ExpRecord::ScorecardRecorded(r) => {
            // Drawn from a line marked restricted, or with no mark (§9).
            if r.scorecard.provenance.restricted {
                return None;
            }
            job_of(&r.scorecard.provenance.eval_job_id)?;
            match &r.scorecard.subject {
                ScoredSubject::Champion { .. } => {}
                ScoredSubject::Trial { run_uid, .. } => {
                    job_of(run_uid)?;
                }
                _ => return None,
            }
            (blut_types::word!("scorecard_recorded"), None)
        }
        ExpRecord::VerdictRecorded(r) => {
            backing.verdict_recorded(r, &mut job_of)?;
            (blut_types::word!("verdict_recorded"), None)
        }
        ExpRecord::ChampionChanged(r) => {
            // A move rests on the verdict behind it, and goes only between
            // checkpoints that verdict scored. One with no verdict (a
            // rollback, a re-pin, a move outside `blut exp`) rests on a
            // checkpoint nothing here can judge.
            let models = backing.verdict_by_id(
                written,
                experiment,
                r.verdict_id.as_deref()?,
                &mut job_of,
            )?;
            if !std::iter::once(&r.to)
                .chain(&r.from)
                .all(|checkpoint| models.contains(&checkpoint.model_id))
            {
                return None;
            }
            (blut_types::word!("champion_changed"), None)
        }
        ExpRecord::ExperimentState(_) => (blut_types::word!("experiment_state"), None),
        ExpRecord::TrackerLinked(r) => {
            job_of(&r.root_run_uid)?;
            (blut_types::word!("tracker_linked"), None)
        }
        ExpRecord::PreflightRecorded(r) => {
            for id in &r.record.job_ids {
                job_of(id)?;
            }
            (blut_types::word!("preflight_recorded"), None)
        }
        _ => return None,
    };
    Some(LedgerNotice {
        tenant: Name::parse(&tenant.to_string())?,
        kind,
        job,
    })
}

/// Whether a seed that ended as `outcome` ran a job: every outcome but not
/// admitted and refused, which never started one. The engine records a seed
/// it found no job of as failed (`exp::verdict`), so such a verdict is held
/// too: the backing cannot tell that seed from one whose job line it lost.
fn ran_a_job(outcome: TrialOutcome) -> bool {
    !matches!(outcome, TrialOutcome::NotAdmitted | TrialOutcome::Refused)
}

/// A one-line summary of a ledger line.
///
/// - `verdict_recorded`: the experiment, the arm, the decision and what the
///   promotion policy does with it, e.g. `verdict on experiment 'lr' arm
///   'warmup': promote, awaiting approval`.
/// - `champion_changed`: the model, how it moved and from which checkpoint to
///   which, with the verdict behind it.
/// - any other kind: `ledger event <kind> for experiment '<name>'`.
///
/// The summary reaches local sinks only. Reason text (why a verdict
/// rejected or could not decide, its cautions) is free-form and can name
/// files, subjects or metrics. It is included only with
/// `include_reason_text` (`--include-error-text`), and never for restricted
/// data ([`custody_allows_off_box`] of the line's custody). Control
/// characters are replaced and every field is bounded, so a line cannot
/// forge extra lines in a message.
pub fn ledger_summary(
    value: &Value,
    tenant: &Tenant,
    class: DataClass,
    include_reason_text: bool,
) -> String {
    let reason_policy = if !custody_allows_off_box(tenant, class) {
        ReasonPolicy::Withheld("restricted data")
    } else if include_reason_text {
        ReasonPolicy::Included
    } else {
        ReasonPolicy::Withheld("--include-error-text is off")
    };
    match ExpRecord::deserialize(value) {
        Ok(ExpRecord::VerdictRecorded(record)) => {
            verdict_summary(&record.verdict, &record.action, reason_policy)
        }
        Ok(ExpRecord::ChampionChanged(record)) => {
            let mut summary = format!(
                "champion of model '{}' (experiment '{}') moved by {}",
                name(&record.model),
                name(&record.experiment),
                wire_name(&record.cause),
            );
            if let Some(from) = &record.from {
                summary.push_str(&format!(" from {}", name(&from.model_id)));
            }
            summary.push_str(&format!(" to {}", name(&record.to.model_id)));
            if let Some(arm) = &record.to.arm {
                summary.push_str(&format!(" (arm '{}')", name(arm)));
            }
            if let Some(verdict) = &record.verdict_id {
                summary.push_str(&format!(", verdict {}", name(verdict)));
            }
            summary
        }
        Ok(record) => generic_summary(record.kind_name(), record.experiment()),
        Err(_) => generic_summary(
            value
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("unknown"),
            value.get("experiment").and_then(Value::as_str),
        ),
    }
}

#[derive(Clone, Copy)]
enum ReasonPolicy {
    Included,
    Withheld(&'static str),
}

fn verdict_summary(
    verdict: &ExpVerdict,
    action: &blut_types::experiment::VerdictAction,
    reason_policy: ReasonPolicy,
) -> String {
    let decision = serde_json::to_value(&verdict.decision).unwrap_or(Value::Null);
    let (decision_name, detail) = match &decision {
        Value::String(name) => (name.clone(), None),
        Value::Object(map) if map.len() == 1 => {
            let (name, detail) = map.iter().next().expect("one entry");
            (name.clone(), Some(detail.clone()))
        }
        _ => ("unknown".to_string(), None),
    };
    let mut summary = format!(
        "verdict on experiment '{}' arm '{}': {}",
        name(&verdict.experiment),
        name(&verdict.arm),
        excerpt(&decision_name, NAME_MAX_CHARS),
    );
    match wire_name(action).as_str() {
        "awaiting_approval" => summary.push_str(", awaiting approval"),
        "auto" => summary.push_str(", champion moves automatically"),
        "none" => {}
        other => summary.push_str(&format!(", action {other}")),
    }
    let mut reasons: Vec<String> = Vec::new();
    if let Some(detail) = detail {
        let rendered = render(&detail);
        if !rendered.is_empty() {
            reasons.push(rendered);
        }
    }
    reasons.extend(verdict.cautions.iter().cloned());
    if reasons.is_empty() {
        return summary;
    }
    match reason_policy {
        ReasonPolicy::Included => {
            summary.push_str(&format!(
                " — {}",
                excerpt(&reasons.join("; "), REASON_MAX_CHARS)
            ));
        }
        ReasonPolicy::Withheld(why) => {
            summary.push_str(&format!(" (reasons withheld: {why})"));
        }
    }
    summary
}

fn generic_summary(kind: &str, experiment: Option<&str>) -> String {
    let mut summary = format!("ledger event {}", excerpt(kind, NAME_MAX_CHARS));
    if let Some(experiment) = experiment {
        summary.push_str(&format!(" for experiment '{}'", name(experiment)));
    }
    summary
}

fn name(text: &str) -> String {
    excerpt(text, NAME_MAX_CHARS)
}

/// The serde name of a unit enum value (`awaiting_approval`, `promote`).
fn wire_name(value: &impl serde::Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(Value::String(name)) => excerpt(&name, NAME_MAX_CHARS),
        _ => "unknown".to_string(),
    }
}

/// A compact, single-line rendering of a decision's detail:
/// `{"reasons":[{"target_loss":{"metric":"acc"}}]}` becomes
/// `target_loss(metric=acc)`.
fn render(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Bool(_) | Value::Number(_) => value.to_string(),
        Value::Array(items) => items
            .iter()
            .map(render)
            .filter(|item| !item.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        Value::Object(map) => {
            // A one-key wrapper (`reasons`, `needs`) adds nothing.
            if map.len() == 1 {
                let (key, inner) = map.iter().next().expect("one entry");
                return match inner {
                    Value::Object(_) => format!("{key}({})", render_fields(inner)),
                    Value::Array(_) => render(inner),
                    scalar => format!("{key}={}", render(scalar)),
                };
            }
            render_fields(value)
        }
    }
}

fn render_fields(value: &Value) -> String {
    let Value::Object(map) = value else {
        return render(value);
    };
    map.iter()
        .filter(|(_, inner)| !inner.is_null())
        .map(|(key, inner)| format!("{key}={}", render(inner)))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::experiment::{
        ChampionChanged, ChampionRef, ChangeCause, Decision, Needs, RejectReason, StatsLevel,
        VerdictAction, VerdictRecorded,
    };

    fn verdict(tenant: &str, decision: Decision, action: VerdictAction) -> Value {
        let verdict = ExpVerdict::new(
            "lr-sweep",
            tenant,
            "warmup",
            "fp-1",
            StatsLevel::Checkpoint,
            "model-0",
            decision,
        );
        serde_json::to_value(ExpRecord::from(VerdictRecorded::new(
            1, "v-1", verdict, action, "auto",
        )))
        .unwrap()
    }

    fn shared() -> Tenant {
        Tenant::parse("shared").unwrap()
    }

    #[test]
    fn verdict_names_the_arm_the_decision_and_the_action() {
        let line = verdict("shared", Decision::Promote, VerdictAction::AwaitingApproval);
        assert_eq!(
            ledger_summary(&line, &shared(), DataClass::Internal, false),
            "verdict on experiment 'lr-sweep' arm 'warmup': promote, awaiting approval"
        );
    }

    #[test]
    fn reason_text_is_opt_in_and_never_for_restricted_data() {
        let decision = Decision::Reject {
            reasons: vec![RejectReason::TargetLoss {
                metric: "subject-17 acc".into(),
            }],
        };
        let line = verdict("shared", decision.clone(), VerdictAction::None);
        assert_eq!(
            ledger_summary(&line, &shared(), DataClass::Internal, false),
            "verdict on experiment 'lr-sweep' arm 'warmup': reject \
             (reasons withheld: --include-error-text is off)"
        );
        assert_eq!(
            ledger_summary(&line, &shared(), DataClass::Internal, true),
            "verdict on experiment 'lr-sweep' arm 'warmup': reject \
             — target_loss(metric=subject-17 acc)"
        );
        let clinical = verdict("clinical/prod", decision, VerdictAction::None);
        let (tenant, class) = ledger_custody(&clinical);
        let summary = ledger_summary(&clinical, &tenant, class, true);
        assert!(!summary.contains("subject-17"), "{summary}");
        assert!(summary.ends_with("(reasons withheld: restricted data)"));
    }

    #[test]
    fn indeterminate_notes_and_cautions_are_reason_text() {
        let decision = Decision::Indeterminate {
            needs: Needs::new()
                .with_seeds_per_arm(Some(5))
                .with_note(Some("run\nmore seeds".into())),
        };
        let line = verdict("shared", decision, VerdictAction::None);
        let summary = ledger_summary(&line, &shared(), DataClass::Internal, true);
        assert_eq!(
            summary,
            "verdict on experiment 'lr-sweep' arm 'warmup': indeterminate \
             — needs(note=run more seeds, seeds_per_arm=5)"
        );
    }

    #[test]
    fn champion_move_names_both_checkpoints() {
        let record = ChampionChanged::new(
            "shared",
            "lr-sweep",
            2,
            "eeg-net",
            ChangeCause::Promote,
            ChampionRef::new("model-9").with_arm(Some("warmup".into())),
            41,
        )
        .with_from(Some(ChampionRef::new("model-0")))
        .with_verdict_id(Some("v-1".into()));
        let line = serde_json::to_value(ExpRecord::from(record)).unwrap();
        assert_eq!(
            ledger_summary(&line, &shared(), DataClass::Internal, false),
            "champion of model 'eeg-net' (experiment 'lr-sweep') moved by promote \
             from model-0 to model-9 (arm 'warmup'), verdict v-1"
        );
    }

    #[test]
    fn unknown_kinds_still_summarise() {
        let line = serde_json::json!({
            "kind": "from_the_future",
            "tenant": "shared",
            "experiment": "lr\u{1b}[31m",
        });
        assert_eq!(
            ledger_summary(&line, &shared(), DataClass::Internal, true),
            "ledger event from_the_future for experiment 'lr [31m'"
        );
    }

    /// A ledger line leaves an off-box sink as its tenant and kind, and a
    /// trial's job only when `of_record` admits it. No hash, model, id,
    /// verdict, reason or name leaves.
    #[test]
    fn exp_ledger_lines_carry_no_hash() {
        use crate::fixture::{JOB, World};
        use blut_types::experiment::{TrialRole, TrialStarted};
        use blut_types::trust::VerdictWord;
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let withheld = "20261224-120000-000000002";
        w.v2_job(withheld, "research/dev", VerdictWord::Restricted);
        let elsewhere = "20261224-120000-000000003";
        w.v2_job(elsewhere, "research/other", VerdictWord::Open);
        let mut custodian = crate::custody::Custodian::new(Some(w.data()));
        let jobs = w.jobs();
        let mut admit = |id: &str| custodian.admit(&jobs, id);
        let emitted = |notice: Option<LedgerNotice>| {
            notice.map(|notice| blut_types::cloud::gatekeeper::to_string(&notice).unwrap())
        };
        let hash = "a".repeat(64);
        let backing = Backing::default();

        let started = |job: &str| {
            serde_json::to_value(ExpRecord::from(TrialStarted::new(
                "research/dev",
                "lr-sweep",
                3,
                "t-1",
                TrialRole::Train,
                1,
                job,
            )))
            .unwrap()
        };
        assert_eq!(
            emitted(ledger_notice(&started(JOB), &mut admit, &backing)),
            Some(format!(
                r#"{{"tenant":"research/dev","kind":"trial_started","job":"{JOB}"}}"#
            ))
        );
        // A trial whose job is withheld, unknown or another tenant's: held whole.
        for job in [withheld, "20261224-120000-000000009", elsewhere, "../x"] {
            assert_eq!(
                emitted(ledger_notice(&started(job), &mut admit, &backing)),
                None,
                "{job}"
            );
        }
        // A line marked restricted, a restricted tenant, a kind this build
        // does not know, a schema it does not know: held.
        let mut marked = started(JOB);
        marked["data_class"] = "restricted".into();
        let mut clinical = started(JOB);
        clinical["tenant"] = "clinical/prod".into();
        let future = serde_json::json!({"kind": "from_the_future", "tenant": "research/dev",
                                         "experiment": "lr-sweep", "hash": hash});
        let mut newer = started(JOB);
        newer["schema"] = "blut.exp-ledger/v2".into();
        for line in [marked, clinical, future, newer] {
            assert_eq!(
                emitted(ledger_notice(&line, &mut admit, &backing)),
                None,
                "{line}"
            );
        }
    }

    /// A verdict, a champion move, or an arm disposition that rests on a
    /// verdict, leaves an off-box sink only when every job behind it is
    /// admitted (the web's rule, docs/EXPORT_BOUNDARY.md §8): the eval job
    /// and the trained run of each scorecard the verdict names, each job
    /// of each trial of its seeds, and the champion through the eval jobs
    /// of its scorecards. A scorecard or verdict the ledger does not hold,
    /// a champion with no scorecard, and a move with no verdict hold it.
    #[test]
    fn a_verdict_leaves_only_when_every_job_behind_it_is_admitted() {
        use crate::fixture::{JOB, World};
        use blut_types::experiment::{
            ArmDisposition, ArmState, ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject,
            SeedRow, TrialOutcome, TrialRole, TrialStarted, trial_id,
        };
        use blut_types::trust::VerdictWord;
        let tenant = "research/dev";
        let (eval, champion_eval) = ("20261224-120000-000000004", "20261224-120000-000000005");
        let (withheld, other_seed) = ("20261224-120000-000000002", "20261224-120000-000000006");
        let w = World::new();
        for job in [JOB, eval, champion_eval, other_seed] {
            w.v2_job(job, tenant, VerdictWord::Open);
        }
        w.v2_job(withheld, tenant, VerdictWord::Restricted);
        let mut custodian = crate::custody::Custodian::new(Some(w.data()));
        let jobs = w.jobs();
        let mut admit = |id: &str| custodian.admit(&jobs, id);

        let line = |record: ExpRecord| serde_json::to_string(&record).unwrap();
        let card = |id: &str, subject: ScoredSubject, eval_job: &str| {
            line(ExpRecord::from(ScorecardRecorded::new(
                2,
                id,
                Scorecard::new(
                    "lr-sweep",
                    tenant,
                    subject,
                    "suite",
                    Default::default(),
                    ScoreProvenance::new(eval_job, Vec::new()).with_restricted(false),
                ),
            )))
        };
        let trained = |run: &str| ScoredSubject::Trial {
            arm: "warmup".into(),
            trial_id: trial_id("lr-sweep", "warmup", 1),
            seed: 1,
            seed_index: 0,
            run_uid: run.into(),
            model_id: "m-9".into(),
            config_fingerprint: "fp-1".into(),
        };
        let champion = ScoredSubject::Champion {
            model_id: "m-0".into(),
            config_fingerprint: String::new(),
        };
        let trial = |seed: u64, job: &str| {
            line(ExpRecord::from(TrialStarted::new(
                tenant,
                "lr-sweep",
                1,
                trial_id("lr-sweep", "warmup", seed),
                TrialRole::Train,
                1,
                job,
            )))
        };
        let verdict = |id: &str, champions: &[&str], challengers: &[&str], seeds: &[u64]| {
            let to = |ids: &[&str]| ids.iter().map(|id| id.to_string()).collect::<Vec<_>>();
            let verdict = ExpVerdict::new(
                "lr-sweep",
                tenant,
                "warmup",
                "fp-1",
                StatsLevel::Checkpoint,
                "m-0",
                Decision::Promote,
            )
            .with_champion_scorecards(to(champions))
            .with_challenger_scorecards(to(challengers))
            .with_seeds(
                seeds
                    .iter()
                    .map(|seed| SeedRow::new(*seed, 0, TrialOutcome::Completed))
                    .collect::<Vec<_>>(),
            );
            VerdictRecorded::new(3, id, verdict, VerdictAction::Auto, "auto")
        };
        let moved = |verdict_id: Option<&str>, to: &str| {
            ChampionChanged::new(
                tenant,
                "lr-sweep",
                4,
                "eeg-net",
                ChangeCause::Promote,
                ChampionRef::new(to).with_arm(Some("warmup".into())),
                41,
            )
            .with_from(Some(ChampionRef::new("m-0")))
            .with_verdict_id(verdict_id.map(str::to_string))
        };
        // Each held verdict is in the ledger under its own id, so it is held
        // for what it rests on and not for being absent.
        let held = [
            (
                "eval job",
                verdict("x-eval", &["c-champion"], &["c-held-eval"], &[1]),
            ),
            (
                "trained run",
                verdict("x-run", &["c-champion"], &["c-held-run"], &[1]),
            ),
            (
                "trial",
                verdict("x-trial", &["c-champion"], &["c-trial"], &[1, 3]),
            ),
            (
                "unknown card",
                verdict("x-card", &["c-champion"], &["c-nowhere"], &[1]),
            ),
            (
                "no champion card",
                verdict("x-champion", &[], &["c-trial"], &[1]),
            ),
            (
                "champion card of another checkpoint",
                verdict("x-other", &["c-trial"], &["c-trial"], &[1]),
            ),
        ];
        let ledger = [
            trial(1, JOB),
            trial(2, other_seed),
            trial(3, withheld),
            card("c-trial", trained(JOB), eval),
            card("c-champion", champion, champion_eval),
            card("c-held-eval", trained(JOB), withheld),
            card("c-held-run", trained(withheld), eval),
            line(verdict("v-1", &["c-champion"], &["c-trial"], &[1, 2]).into()),
            line(verdict("v-held", &["c-champion"], &["c-held-eval"], &[1]).into()),
        ]
        .into_iter()
        .chain(held.iter().map(|(_, record)| line(record.clone().into())))
        .map(|line| line + "\n")
        .collect::<String>();
        let backing = Backing::of_ledger(&ledger);
        let mut notice = |record: ExpRecord| {
            let value = serde_json::to_value(record).unwrap();
            ledger_notice(&value, &mut admit, &backing)
                .map(|notice| blut_types::cloud::gatekeeper::to_string(&notice).unwrap())
        };

        // Every job behind it admitted: the verdict, its move and an arm
        // disposition that rests on it leave, as tenant and kind (no arm,
        // G1).
        assert_eq!(
            notice(verdict("v-1", &["c-champion"], &["c-trial"], &[1, 2]).into()).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"verdict_recorded"}"#)
        );
        assert_eq!(
            notice(moved(Some("v-1"), "m-9").into()).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"champion_changed"}"#)
        );
        let disposed = |reference: &str| {
            ArmDisposition::new(
                tenant,
                "lr-sweep",
                5,
                "warmup",
                ArmState::Rejected,
                "a verdict",
                "me",
            )
            .with_reference(reference.to_string())
        };
        assert_eq!(
            notice(disposed("v-1").into()).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"arm_disposition"}"#)
        );
        // An arm disposition that rests on no verdict is a person's act.
        assert!(notice(disposed("").into()).is_some());

        // Held: a scorecard whose eval job or trained run is withheld, a
        // trial of one of its seeds that ran a withheld job, a scorecard the
        // ledger does not hold, a champion with no scorecard of it.
        for (case, record) in held {
            assert_eq!(notice(record.into()), None, "{case}");
        }
        // A move with no verdict, an unknown verdict, a held verdict, or to
        // a checkpoint its verdict did not score: held. So is a disposition
        // that rests on a held or unknown verdict.
        for (case, record) in [
            ("no verdict", moved(None, "m-9")),
            ("unknown verdict", moved(Some("v-nowhere"), "m-9")),
            ("held verdict", moved(Some("v-held"), "m-9")),
            ("unscored checkpoint", moved(Some("v-1"), "m-7")),
        ] {
            assert_eq!(notice(record.into()), None, "{case}");
        }
        for reference in ["v-held", "v-nowhere"] {
            assert_eq!(notice(disposed(reference).into()), None, "{reference}");
        }
        // Another tenant's ledger backs nothing here.
        let elsewhere = Backing::of_ledger(&ledger.replace("research/dev", "research/other"));
        let value = serde_json::to_value(ExpRecord::from(verdict(
            "v-1",
            &["c-champion"],
            &["c-trial"],
            &[1, 2],
        )))
        .unwrap();
        assert!(ledger_notice(&value, &mut admit, &elsewhere).is_none());
    }

    /// A scorecard drawn from a status line or track record marked
    /// restricted (`provenance.restricted`, docs/EXPORT_BOUNDARY.md §9), or
    /// whose record carries no mark (not judged: fail closed), leaves no
    /// notice though its jobs are admitted, and backs no verdict: the
    /// verdict and the champion move that rest on it are held. Marked open,
    /// all three leave.
    #[test]
    fn a_scorecard_drawn_from_a_marked_line_leaves_no_notice_and_backs_nothing() {
        use crate::fixture::{JOB, World};
        use blut_types::experiment::{
            ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, SeedRow, TrialOutcome,
            TrialRole, TrialStarted, trial_id,
        };
        use blut_types::trust::VerdictWord;
        let tenant = "research/dev";
        let (eval, champion_eval) = ("20261224-120000-000000004", "20261224-120000-000000005");
        let w = World::new();
        for job in [JOB, eval, champion_eval] {
            w.v2_job(job, tenant, VerdictWord::Open);
        }
        let mut custodian = crate::custody::Custodian::new(Some(w.data()));
        let jobs = w.jobs();
        let mut admit = |id: &str| custodian.admit(&jobs, id);
        // The scorecard record `id` of `subject` by `eval_job`, its mark set
        // to `mark` (taken away for `None`).
        let card = |id: &str, subject: ScoredSubject, eval_job: &str, mark: Option<bool>| {
            let mut value = serde_json::to_value(ExpRecord::from(ScorecardRecorded::new(
                2,
                id,
                Scorecard::new(
                    "lr-sweep",
                    tenant,
                    subject,
                    "suite",
                    Default::default(),
                    ScoreProvenance::new(eval_job, Vec::new()),
                ),
            )))
            .unwrap();
            let provenance = value["scorecard"]["provenance"].as_object_mut().unwrap();
            match mark {
                Some(m) => provenance.insert("restricted".into(), m.into()),
                None => provenance.remove("restricted"),
            };
            value
        };
        let trained = ScoredSubject::Trial {
            arm: "warmup".into(),
            trial_id: trial_id("lr-sweep", "warmup", 1),
            seed: 1,
            seed_index: 0,
            run_uid: JOB.into(),
            model_id: "m-9".into(),
            config_fingerprint: "fp-1".into(),
        };
        let champion = ScoredSubject::Champion {
            model_id: "m-0".into(),
            config_fingerprint: String::new(),
        };
        let started = serde_json::to_value(ExpRecord::from(TrialStarted::new(
            tenant,
            "lr-sweep",
            1,
            trial_id("lr-sweep", "warmup", 1),
            TrialRole::Train,
            1,
            JOB,
        )))
        .unwrap();
        let verdict = ExpRecord::from(VerdictRecorded::new(
            3,
            "v-1",
            ExpVerdict::new(
                "lr-sweep",
                tenant,
                "warmup",
                "fp-1",
                StatsLevel::Checkpoint,
                "m-0",
                Decision::Promote,
            )
            .with_champion_scorecards(vec!["c-champion".into()])
            .with_challenger_scorecards(vec!["c-trial".into()])
            .with_seeds(vec![SeedRow::new(1, 0, TrialOutcome::Completed)]),
            VerdictAction::Auto,
            "auto",
        ));
        let moved = ExpRecord::from(
            ChampionChanged::new(
                tenant,
                "lr-sweep",
                4,
                "eeg-net",
                ChangeCause::Promote,
                ChampionRef::new("m-9").with_arm(Some("warmup".into())),
                41,
            )
            .with_from(Some(ChampionRef::new("m-0")))
            .with_verdict_id(Some("v-1".into())),
        );
        for (mark, leaves) in [(Some(false), true), (Some(true), false), (None, false)] {
            let trial_card = card("c-trial", trained.clone(), eval, mark);
            let lines = [
                started.clone(),
                card("c-champion", champion.clone(), champion_eval, Some(false)),
                trial_card.clone(),
                serde_json::to_value(&verdict).unwrap(),
            ];
            let ledger: String = lines.iter().map(|v| format!("{v}\n")).collect();
            let backing = Backing::of_ledger(&ledger);
            for (case, value) in [
                ("scorecard", trial_card),
                ("verdict", serde_json::to_value(&verdict).unwrap()),
                ("move", serde_json::to_value(&moved).unwrap()),
            ] {
                assert_eq!(
                    ledger_notice(&value, &mut admit, &backing).is_some(),
                    leaves,
                    "{case} of a scorecard marked {mark:?}"
                );
            }
            // EXP-1: a move that names a verdict the ledger holds no record
            // of rests on nothing, whatever the scorecards are marked.
            let unrecorded = match &moved {
                ExpRecord::ChampionChanged(c) => {
                    ExpRecord::from(c.clone().with_verdict_id(Some("v-none".into())))
                }
                _ => unreachable!(),
            };
            let value = serde_json::to_value(&unrecorded).unwrap();
            assert!(
                ledger_notice(&value, &mut admit, &backing).is_none(),
                "a move resting on no recorded verdict, scorecard marked {mark:?}"
            );
        }
    }

    /// G1: no notice names an arm. An arm is a name the user chose, and
    /// this sidecar cannot ask whether it spells a withheld record (here
    /// `ward7`, a clinical ward): an arm's disposition, a move to its
    /// checkpoint and the experiment's state leave as tenant and kind. G3:
    /// a trial queued, approved or refused names no job, and the trial's
    /// started job may be withheld, so none of the three leaves; the
    /// trial's start does, with its admitted job, and its start with a
    /// withheld job does not.
    #[test]
    fn no_notice_names_an_arm_or_a_trial_with_no_job() {
        use crate::fixture::{JOB, World};
        use blut_types::experiment::{
            ArmDisposition, ArmState, TrialApproved, TrialPurpose, TrialQueued, TrialRefusal,
            TrialRefused, TrialRole, TrialStarted, trial_id,
        };
        use blut_types::trust::VerdictWord;
        let w = World::new();
        w.v2_job(JOB, "research/dev", VerdictWord::Open);
        let withheld = "20261224-120000-000000002";
        w.v2_job(withheld, "research/dev", VerdictWord::Restricted);
        let mut custodian = crate::custody::Custodian::new(Some(w.data()));
        let jobs = w.jobs();
        let mut admit = |id: &str| custodian.admit(&jobs, id);
        let backing = Backing::default();
        let mut notice = |record: ExpRecord| {
            let value = serde_json::to_value(record).unwrap();
            ledger_notice(&value, &mut admit, &backing)
                .map(|notice| blut_types::cloud::gatekeeper::to_string(&notice).unwrap())
        };
        let (tenant, exp, arm) = ("research/dev", "lr-sweep", "ward7_holdout");
        let trial = trial_id(exp, arm, 1);
        for record in [
            ExpRecord::from(TrialQueued::new(
                tenant,
                exp,
                1,
                arm,
                1,
                0,
                TrialPurpose::Challenger,
            )),
            ExpRecord::from(TrialApproved::new(tenant, exp, 2, trial.clone(), "me")),
            ExpRecord::from(TrialRefused::new(
                tenant,
                exp,
                3,
                trial.clone(),
                TrialRefusal::Deadline,
            )),
        ] {
            assert_eq!(notice(record.clone()), None, "{record:?}");
        }
        let started = |job: &str| {
            ExpRecord::from(TrialStarted::new(
                tenant,
                exp,
                4,
                trial.clone(),
                TrialRole::Train,
                1,
                job,
            ))
        };
        assert_eq!(
            notice(started(JOB)),
            Some(format!(
                r#"{{"tenant":"research/dev","kind":"trial_started","job":"{JOB}"}}"#
            ))
        );
        assert_eq!(notice(started(withheld)), None);
        let disposed = ArmDisposition::new(tenant, exp, 5, arm, ArmState::Rejected, "why", "me");
        assert_eq!(
            notice(disposed.into()).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"arm_disposition"}"#)
        );
    }

    /// The ledger of AL-S3's tests: experiment `lr-sweep` of `research/dev`,
    /// whose arm `warmup` ran seed 1 as the Open job [`crate::fixture::JOB`],
    /// with an admitted scorecard of the champion and of seed 1's
    /// checkpoint. Seed 2's trial is what each test varies.
    struct Ledger {
        w: crate::fixture::World,
        lines: Vec<String>,
    }

    /// An Open job of the tenant, another seed's.
    const OTHER_SEED: &str = "20261224-120000-000000006";
    /// A Restricted job of the tenant.
    const WITHHELD: &str = "20261224-120000-000000002";

    impl Ledger {
        fn new() -> Self {
            use crate::fixture::{JOB, World};
            use blut_types::experiment::{
                ScoreProvenance, Scorecard, ScorecardRecorded, ScoredSubject, trial_id,
            };
            use blut_types::trust::VerdictWord;
            let (eval, champion_eval) = ("20261224-120000-000000004", "20261224-120000-000000005");
            let w = World::new();
            for job in [JOB, eval, champion_eval, OTHER_SEED] {
                w.v2_job(job, "research/dev", VerdictWord::Open);
            }
            w.v2_job(WITHHELD, "research/dev", VerdictWord::Restricted);
            let card = |id: &str, subject: ScoredSubject, eval_job: &str| {
                serde_json::to_string(&ExpRecord::from(ScorecardRecorded::new(
                    2,
                    id,
                    Scorecard::new(
                        "lr-sweep",
                        "research/dev",
                        subject,
                        "suite",
                        Default::default(),
                        ScoreProvenance::new(eval_job, Vec::new()).with_restricted(false),
                    ),
                )))
                .unwrap()
            };
            let lines = vec![
                Self::started(1, JOB).to_string(),
                card(
                    "c-champion",
                    ScoredSubject::Champion {
                        model_id: "m-0".into(),
                        config_fingerprint: String::new(),
                    },
                    champion_eval,
                ),
                card(
                    "c-trial",
                    ScoredSubject::Trial {
                        arm: "warmup".into(),
                        trial_id: trial_id("lr-sweep", "warmup", 1),
                        seed: 1,
                        seed_index: 0,
                        run_uid: JOB.into(),
                        model_id: "m-9".into(),
                        config_fingerprint: "fp-1".into(),
                    },
                    eval,
                ),
            ];
            Self { w, lines }
        }

        /// The `trial_started` line of seed `seed`'s trial, run as `job`.
        fn started(seed: u64, job: &str) -> Value {
            use blut_types::experiment::{TrialRole, TrialStarted, trial_id};
            serde_json::to_value(ExpRecord::from(TrialStarted::new(
                "research/dev",
                "lr-sweep",
                1,
                trial_id("lr-sweep", "warmup", seed),
                TrialRole::Train,
                1,
                job,
            )))
            .unwrap()
        }

        /// The verdict `id` on seeds 1 and 2, seed 2 ended as `seed_2`.
        fn verdict(id: &str, seed_2: blut_types::experiment::TrialOutcome) -> ExpRecord {
            use blut_types::experiment::{SeedRow, TrialOutcome};
            Self::verdict_on(
                id,
                vec![
                    SeedRow::new(1, 0, TrialOutcome::Completed),
                    SeedRow::new(2, 1, seed_2),
                ],
            )
        }

        /// The verdict `id` on `seeds`.
        fn verdict_on(id: &str, seeds: Vec<blut_types::experiment::SeedRow>) -> ExpRecord {
            let verdict = ExpVerdict::new(
                "lr-sweep",
                "research/dev",
                "warmup",
                "fp-1",
                StatsLevel::Checkpoint,
                "m-0",
                Decision::Promote,
            )
            .with_champion_scorecards(vec!["c-champion".into()])
            .with_challenger_scorecards(vec!["c-trial".into()])
            .with_seeds(seeds);
            VerdictRecorded::new(3, id, verdict, VerdictAction::Auto, "auto").into()
        }

        /// The ledger's text: its lines, then `extra`, then `record`, each a
        /// whole line, then `tail`.
        fn text(&self, extra: &[String], record: Option<&ExpRecord>, tail: &str) -> String {
            let record = record.map(|record| serde_json::to_string(record).unwrap());
            let mut text = String::new();
            for line in self.lines.iter().chain(extra).chain(&record) {
                text.push_str(line);
                text.push('\n');
            }
            text.push_str(tail);
            text
        }

        /// What leaves of `record` with `backing` behind it.
        fn notice(&self, record: &ExpRecord, backing: &Backing) -> Option<String> {
            let mut custodian = crate::custody::Custodian::new(Some(self.w.data()));
            let jobs = self.w.jobs();
            let value = serde_json::to_value(record).unwrap();
            ledger_notice(&value, &mut |id| custodian.admit(&jobs, id), backing)
                .map(|notice| blut_types::cloud::gatekeeper::to_string(&notice).unwrap())
        }

        /// What leaves of `record`, in a ledger of `extra` and `record`.
        fn judged(&self, extra: &[String], record: &ExpRecord) -> Option<String> {
            self.notice(
                record,
                &Backing::of_ledger(&self.text(extra, Some(record), "")),
            )
        }
    }

    const VERDICT_LEAVES: &str = r#"{"tenant":"research/dev","kind":"verdict_recorded"}"#;

    /// AL-S3: a line the backing cannot read as a record this build knows
    /// may be the job of a trial behind a verdict, so it holds every verdict
    /// of its experiment, and every verdict when it names no experiment as
    /// text: a job line with a duplicate field, in a newer shape (a field
    /// renamed), of another schema (whose extra fields this build drops), a
    /// kind from a later BLUT, a torn line and a line that is no JSON
    /// object. A move and a disposition resting on such a verdict are held
    /// with it. A line of another experiment and a blank line hold nothing.
    #[test]
    fn a_line_the_backing_cannot_read_holds_the_verdicts_of_its_experiment() {
        use blut_types::experiment::{
            ArmDisposition, ArmState, EXP_LEDGER_SCHEMA, TrialOutcome, trial_id,
        };
        let l = Ledger::new();
        let v = Ledger::verdict("v-1", TrialOutcome::Completed);
        let backed = Ledger::started(2, OTHER_SEED).to_string();
        let moved = ExpRecord::from(
            ChampionChanged::new(
                "research/dev",
                "lr-sweep",
                4,
                "eeg-net",
                ChangeCause::Promote,
                ChampionRef::new("m-9").with_arm(Some("warmup".into())),
                41,
            )
            .with_from(Some(ChampionRef::new("m-0")))
            .with_verdict_id(Some("v-1".into())),
        );
        let disposed = ExpRecord::from(
            ArmDisposition::new(
                "research/dev",
                "lr-sweep",
                5,
                "warmup",
                ArmState::Rejected,
                "a verdict",
                "me",
            )
            .with_reference("v-1".to_string()),
        );
        // Backed: the verdict, its move and a disposition on it leave.
        let clean = Backing::of_ledger(&l.text(std::slice::from_ref(&backed), Some(&v), ""));
        assert_eq!(l.notice(&v, &clean).as_deref(), Some(VERDICT_LEAVES));
        assert!(l.notice(&moved, &clean).is_some());
        assert!(l.notice(&disposed, &clean).is_some());

        let mut renamed = Ledger::started(2, WITHHELD);
        let job = renamed.as_object_mut().unwrap().remove("job_id").unwrap();
        renamed["job"] = job;
        let mut newer = Ledger::started(2, OTHER_SEED);
        newer["schema"] = "blut.exp-ledger/v2".into();
        newer["resumed_job_id"] = WITHHELD.into();
        let later = serde_json::json!({
            "kind": "trial_resumed", "schema": EXP_LEDGER_SCHEMA, "tenant": "research/dev",
            "experiment": "lr-sweep", "at_unix": 1,
            "trial_id": trial_id("lr-sweep", "warmup", 2), "job_id": WITHHELD,
        });
        let torn = format!(
            r#"{{"kind":"trial_started","tenant":"research/dev","experiment":"lr-sweep","job_id":"{WITHHELD}""#
        );
        let nameless = serde_json::json!({"kind": "trial_started", "job_id": WITHHELD});
        let mut odd_name = Ledger::started(2, WITHHELD);
        odd_name["experiment"] = serde_json::json!(["lr-sweep"]);
        odd_name["job"] = odd_name["job_id"].take();
        let not_object = serde_json::json!([WITHHELD]);
        // The withheld job first, an admitted one last: a `Value` keeps the
        // last, and a reader that takes the first runs the withheld one.
        let twice = Ledger::started(2, OTHER_SEED).to_string().replacen(
            '{',
            &format!(r#"{{"job_id":"{WITHHELD}","#),
            1,
        );
        for (case, line) in [
            ("a duplicate field", twice),
            ("a renamed field", renamed.to_string()),
            ("another schema", newer.to_string()),
            ("a later kind", later.to_string()),
            ("a torn line", torn),
            ("no experiment", nameless.to_string()),
            ("an experiment that is not text", odd_name.to_string()),
            ("not an object", not_object.to_string()),
        ] {
            let extra = [backed.clone(), line];
            assert_eq!(l.judged(&extra, &v), None, "{case}");
            let backing = Backing::of_ledger(&l.text(&extra, Some(&v), ""));
            assert_eq!(l.notice(&moved, &backing), None, "{case}: move");
            assert_eq!(l.notice(&disposed, &backing), None, "{case}: disposition");
        }

        // Another experiment's line and a blank line hold nothing here.
        let mut elsewhere = renamed;
        elsewhere["experiment"] = "other-sweep".into();
        let extra = [backed, elsewhere.to_string(), String::new()];
        assert_eq!(l.judged(&extra, &v).as_deref(), Some(VERDICT_LEAVES));
    }

    /// AL-S3: the text after the ledger's last newline is a line still being
    /// written, after every line judged against the backing; it holds
    /// nothing until it is whole.
    #[test]
    fn a_line_still_being_written_holds_nothing() {
        use blut_types::experiment::TrialOutcome;
        let l = Ledger::new();
        let v = Ledger::verdict("v-1", TrialOutcome::Completed);
        let backed = [Ledger::started(2, OTHER_SEED).to_string()];
        let partial = r#"{"kind":"trial_started","tenant":"research/dev","experiment":"lr-sweep""#;
        let writing = Backing::of_ledger(&l.text(&backed, Some(&v), partial));
        assert_eq!(l.notice(&v, &writing).as_deref(), Some(VERDICT_LEAVES));
        let whole = Backing::of_ledger(&l.text(&backed, Some(&v), &format!("{partial}\n")));
        assert_eq!(l.notice(&v, &whole), None);
    }

    /// AL-S3: a seed whose outcome says a job ran needs a job the ledger
    /// records for its trial: with none, the verdict is held. A seed that
    /// was not admitted or was refused ran none.
    #[test]
    fn a_seed_that_ran_needs_a_recorded_job() {
        use blut_types::experiment::TrialOutcome;
        let l = Ledger::new();
        for outcome in [
            TrialOutcome::Completed,
            TrialOutcome::Failed,
            TrialOutcome::Diverged,
            TrialOutcome::Cancelled,
            TrialOutcome::Lost,
        ] {
            let v = Ledger::verdict("v-1", outcome);
            assert_eq!(l.judged(&[], &v), None, "{outcome:?}");
        }
        for outcome in [TrialOutcome::NotAdmitted, TrialOutcome::Refused] {
            let v = Ledger::verdict("v-1", outcome);
            assert_eq!(
                l.judged(&[], &v).as_deref(),
                Some(VERDICT_LEAVES),
                "{outcome:?}"
            );
        }
    }

    /// AL-S3: a verdict leaves only on a backing read from a ledger that
    /// holds it. A ledger that does not read, the default backing, and a
    /// ledger without the verdict's line (another file, a copy cut short)
    /// back nothing, not even a verdict that rests on no scorecard or seed.
    #[test]
    fn a_verdict_the_backing_does_not_hold_is_held() {
        use blut_types::experiment::TrialOutcome;
        let l = Ledger::new();
        let backed = [Ledger::started(2, OTHER_SEED).to_string()];
        let bare = ExpRecord::from(VerdictRecorded::new(
            3,
            "v-bare",
            ExpVerdict::new(
                "lr-sweep",
                "research/dev",
                "warmup",
                "fp-1",
                StatsLevel::Checkpoint,
                "",
                Decision::Promote,
            ),
            VerdictAction::None,
            "auto",
        ));
        let missing = l.w.td.path().join("no-such-ledger.jsonl");
        for v in [Ledger::verdict("v-1", TrialOutcome::Completed), bare] {
            assert_eq!(l.judged(&backed, &v).as_deref(), Some(VERDICT_LEAVES));
            for (case, backing) in [
                ("a ledger that does not read", Backing::read(&missing)),
                ("the default", Backing::default()),
                (
                    "a ledger without the verdict",
                    Backing::of_ledger(&l.text(&backed, None, "")),
                ),
            ] {
                assert_eq!(l.notice(&v, &backing), None, "{case}");
            }
        }
    }

    /// AL-S3: another verdict recorded under a verdict's id backs only
    /// itself. The ledger holds `v-1` on seed 1 alone, backed; the line
    /// judged is `v-1` on seeds 1 and 2, whose seed 2 ran a withheld job.
    #[test]
    fn another_verdict_under_its_id_backs_only_itself() {
        use blut_types::experiment::{SeedRow, TrialOutcome};
        let l = Ledger::new();
        let alone = Ledger::verdict_on("v-1", vec![SeedRow::new(1, 0, TrialOutcome::Completed)]);
        assert_eq!(l.judged(&[], &alone).as_deref(), Some(VERDICT_LEAVES));
        let withheld = [Ledger::started(2, WITHHELD).to_string()];
        let backing = Backing::of_ledger(&l.text(&withheld, Some(&alone), ""));
        let v = Ledger::verdict("v-1", TrialOutcome::Completed);
        assert_eq!(l.notice(&v, &backing), None, "another verdict under its id");
    }

    #[test]
    fn a_missing_or_bad_tenant_fails_closed() {
        for line in [
            serde_json::json!({"kind": "verdict_recorded"}),
            serde_json::json!({"kind": "verdict_recorded", "tenant": 7}),
            serde_json::json!({"kind": "verdict_recorded", "tenant": "a/b/c"}),
            serde_json::json!({"kind": "verdict_recorded", "tenant": " shared"}),
        ] {
            let (tenant, class) = ledger_custody(&line);
            assert_eq!(class, DataClass::Restricted, "{line}");
            assert!(!custody_allows_off_box(&tenant, class));
        }
        let (tenant, class) = ledger_custody(&serde_json::json!({"tenant": "research/dev"}));
        assert_eq!(
            (tenant.to_string(), class),
            ("research/dev".into(), DataClass::Internal)
        );
        let (_, class) = ledger_custody(&serde_json::json!({"tenant": "clinical/prod"}));
        assert_eq!(class, DataClass::Restricted);
    }
}
