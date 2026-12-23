// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Custody, notices and summaries for lines of the experiment ledger,
//! `exp-ledger.jsonl` (one [`ExpRecord`] per line).
//!
//! Rules match a ledger line as raw JSON, so a kind this build does not know
//! still routes. A local sink gets a summary, built from the typed record
//! when the line parses as one. An off-box sink gets a [`LedgerNotice`]
//! only, of a line that parses as a kind this build knows.

use blut_types::cloud::{Classified, Ident, Name, Word};
use blut_types::experiment::{ExpRecord, ExpVerdict, ScoredSubject};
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
/// the arm as a `Name`, and a trial's job as a [`SidecarJob`]. Hashes,
/// models, ids, verdicts, reasons and hypotheses never leave.
#[derive(Clone, Debug, Serialize, Classified)]
pub struct LedgerNotice {
    tenant: Name<Ident>,
    kind: Word,
    #[serde(skip_serializing_if = "Option::is_none")]
    arm: Option<Name<Ident>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    job: Option<SidecarJob>,
}

/// The notice of the ledger line `value`, when it may leave: its tenant is
/// canonical and open, the line is not marked restricted, it parses as a
/// kind this build knows, and `admit` admits every job it names, in its
/// tenant: a trial's job, a scorecard's evaluation job and trained run, a
/// tracker link's run, a preflight's jobs. Anything else is held whole.
/// An arm that is not a `Name` is left out.
pub fn ledger_notice(
    value: &Value,
    admit: &mut dyn FnMut(&str) -> Option<SidecarJob>,
) -> Option<LedgerNotice> {
    let (tenant, class) = ledger_custody(value);
    if class == DataClass::Restricted {
        return None;
    }
    let record = ExpRecord::deserialize(value).ok()?;
    let mut job_of = |id: &str| admit(id).filter(|job| job.tenant() == &tenant);
    let (kind, arm, job) = match &record {
        ExpRecord::ExperimentDeclared(_) => (blut_types::word!("experiment_declared"), None, None),
        ExpRecord::ModelClaimed(_) => (blut_types::word!("model_claimed"), None, None),
        ExpRecord::ArmCreated(r) => (blut_types::word!("arm_created"), Some(&r.arm), None),
        ExpRecord::ArmDisposition(r) => (blut_types::word!("arm_disposition"), Some(&r.arm), None),
        ExpRecord::TrialQueued(r) => (blut_types::word!("trial_queued"), Some(&r.arm), None),
        ExpRecord::TrialApproved(_) => (blut_types::word!("trial_approved"), None, None),
        ExpRecord::TrialRefused(_) => (blut_types::word!("trial_refused"), None, None),
        ExpRecord::TrialStarted(r) => (
            blut_types::word!("trial_started"),
            None,
            Some(job_of(&r.job_id)?),
        ),
        ExpRecord::TrialEnded(r) => (
            blut_types::word!("trial_ended"),
            None,
            Some(job_of(&r.job_id)?),
        ),
        ExpRecord::ScorecardRecorded(r) => {
            job_of(&r.scorecard.provenance.eval_job_id)?;
            let arm = match &r.scorecard.subject {
                ScoredSubject::Champion { .. } => None,
                ScoredSubject::Trial { arm, run_uid, .. } => {
                    job_of(run_uid)?;
                    Some(arm)
                }
                _ => return None,
            };
            (blut_types::word!("scorecard_recorded"), arm, None)
        }
        ExpRecord::VerdictRecorded(r) => (
            blut_types::word!("verdict_recorded"),
            Some(&r.verdict.arm),
            None,
        ),
        ExpRecord::ChampionChanged(r) => (
            blut_types::word!("champion_changed"),
            r.to.arm.as_ref(),
            None,
        ),
        ExpRecord::ExperimentState(r) => {
            (blut_types::word!("experiment_state"), r.arm.as_ref(), None)
        }
        ExpRecord::TrackerLinked(r) => {
            job_of(&r.root_run_uid)?;
            (blut_types::word!("tracker_linked"), None, None)
        }
        ExpRecord::PreflightRecorded(r) => {
            for id in &r.record.job_ids {
                job_of(id)?;
            }
            (
                blut_types::word!("preflight_recorded"),
                Some(&r.record.arm),
                None,
            )
        }
        _ => return None,
    };
    Some(LedgerNotice {
        tenant: Name::parse(&tenant.to_string())?,
        kind,
        arm: arm.and_then(|arm| Name::parse(arm)),
        job,
    })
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

    /// A ledger line leaves an off-box sink as its tenant, kind and arm, and
    /// a trial's job only when `of_record` admits it. No hash, model, id,
    /// verdict or reason leaves.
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

        let champion = ChampionChanged::new(
            "research/dev",
            "lr-sweep",
            2,
            "eeg-net",
            ChangeCause::Promote,
            ChampionRef::new(hash.clone()).with_arm(Some("warmup".into())),
            41,
        )
        .with_from(Some(ChampionRef::new("b".repeat(64))))
        .with_verdict_id(Some("v-1".into()));
        let line = serde_json::to_value(ExpRecord::from(champion)).unwrap();
        assert_eq!(
            emitted(ledger_notice(&line, &mut admit)).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"champion_changed","arm":"warmup"}"#)
        );

        let mut verdict = ExpVerdict::new(
            "lr-sweep",
            "research/dev",
            "warmup",
            "fp-1",
            StatsLevel::Checkpoint,
            hash.clone(),
            Decision::Reject {
                reasons: vec![RejectReason::TargetLoss {
                    metric: "subject-17 acc".into(),
                }],
            },
        );
        verdict.champion_scorecards = vec!["c".repeat(64)];
        let line = serde_json::to_value(ExpRecord::from(VerdictRecorded::new(
            1,
            "v-1",
            verdict,
            VerdictAction::None,
            "auto",
        )))
        .unwrap();
        assert_eq!(
            emitted(ledger_notice(&line, &mut admit)).as_deref(),
            Some(r#"{"tenant":"research/dev","kind":"verdict_recorded","arm":"warmup"}"#)
        );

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
            emitted(ledger_notice(&started(JOB), &mut admit)),
            Some(format!(
                r#"{{"tenant":"research/dev","kind":"trial_started","job":"{JOB}"}}"#
            ))
        );
        // A trial whose job is withheld, unknown or another tenant's: held whole.
        for job in [withheld, "20261224-120000-000000009", elsewhere, "../x"] {
            assert_eq!(
                emitted(ledger_notice(&started(job), &mut admit)),
                None,
                "{job}"
            );
        }
        // A line marked restricted, a restricted tenant, a kind this build
        // does not know: held.
        let mut marked = started(JOB);
        marked["data_class"] = "restricted".into();
        let mut clinical = started(JOB);
        clinical["tenant"] = "clinical/prod".into();
        let future = serde_json::json!({"kind": "from_the_future", "tenant": "research/dev",
                                         "experiment": "lr-sweep", "hash": hash});
        for line in [marked, clinical, future] {
            assert_eq!(emitted(ledger_notice(&line, &mut admit)), None, "{line}");
        }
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
