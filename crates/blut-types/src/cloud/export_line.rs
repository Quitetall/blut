// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The typed status line an export carries (docs/EXPORT_BOUNDARY.md §8,
//! §9): the web's job status and event stream, and the sidecars' status
//! relays, draw one from each line of an admitted job's `status.jsonl`.
//!
//! A line leaves as its kind, its node, its stage (a [`Label`] of the
//! caller's stage vocabulary) and its numbers. Its text never does: no
//! error, reason, path, hash, phase, host or detail. A line of a kind not
//! listed in [`KINDS`] does not leave at all.

use serde::Serialize;

use super::classes::{AdmittedJob, Label, Measure, Vocabulary, Word};

/// Every kind of status line that may leave, as its code literal: the
/// engine's stage events and the trainer protocol's updates.
pub const KINDS: &[Word] = &[
    crate::word!("stage_io_configured"),
    crate::word!("stage_begin"),
    crate::word!("stage_end"),
    crate::word!("stage_skipped"),
    crate::word!("stage_failed"),
    crate::word!("stage_pruned"),
    crate::word!("stage_blocked"),
    crate::word!("stage_step"),
    crate::word!("step_gap"),
    crate::word!("stage_retrying"),
    crate::word!("stage_checkpoint"),
    crate::word!("stage_held"),
    crate::word!("stage_admitted"),
    crate::word!("stage_paused"),
    crate::word!("stage_resumed"),
    crate::word!("stage_upstream_failed"),
    crate::word!("stage_placed"),
    crate::word!("step"),
    crate::word!("eval"),
    crate::word!("saved"),
    crate::word!("done"),
    crate::word!("failed"),
    crate::word!("heartbeat"),
];

/// One status line of the admitted job `J`, typed. `V` is the vocabulary
/// of stage names. Only [`ExportLine::of`] makes one, from a status line.
#[derive(Debug, Serialize, blut_export_derive::Classified)]
#[serde(bound(serialize = "J: Serialize"))]
pub struct ExportLine<J: AdmittedJob, V> {
    /// The job: an admitted id (`Open<Job>`, or a sidecar's `SidecarJob`).
    job: J,
    /// The line's kind.
    kind: Word,
    /// The plan node it is about.
    #[serde(skip_serializing_if = "Option::is_none")]
    node: Option<Measure<u64>>,
    /// The node's stage, when the vocabulary holds its name.
    #[serde(skip_serializing_if = "Option::is_none")]
    stage: Option<Label<V>>,
    /// The training step.
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<Measure<u64>>,
    /// The steps in all.
    #[serde(skip_serializing_if = "Option::is_none")]
    total: Option<Measure<u64>>,
    /// The training loss.
    #[serde(skip_serializing_if = "Option::is_none")]
    loss: Option<Measure<f64>>,
    /// The evaluation loss.
    #[serde(skip_serializing_if = "Option::is_none")]
    eval_loss: Option<Measure<f64>>,
    /// The learning rate.
    #[serde(skip_serializing_if = "Option::is_none")]
    lr: Option<Measure<f64>>,
    /// The attempt of a retried or checkpointed stage.
    #[serde(skip_serializing_if = "Option::is_none")]
    attempt: Option<Measure<u64>>,
    /// The attempts allowed.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_attempts: Option<Measure<u64>>,
    /// The upstream node a failure came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    upstream: Option<Measure<u64>>,
    /// How long the stage ran, in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<Measure<u64>>,
    /// How long the stage waited for admission, in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    waited_ms: Option<Measure<u64>>,
    /// How long the stage was paused, in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    paused_ms: Option<Measure<u64>>,
    /// The backoff before a retry, in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    backoff_ms: Option<Measure<u64>>,
}

impl<J: AdmittedJob, V: Vocabulary> ExportLine<J, V> {
    /// The status line `line` of the admitted job `job`: `None` unless it is
    /// a JSON object whose `kind` is one of [`KINDS`], and `None` for a line
    /// marked restricted, or forwarding a trainer update marked so
    /// ([`crate::trust::line_marked_restricted`]): such a line is withheld
    /// whole, whoever relays it. Its stage is shown when `stages` holds the
    /// name; any field that is not one of the numbers above is left out.
    pub fn of(job: J, line: &serde_json::Value, stages: &V) -> Option<Self> {
        if crate::trust::line_marked_restricted(line) {
            return None;
        }
        let object = line.as_object()?;
        let kind = object.get("kind")?.as_str()?;
        let kind = *KINDS.iter().find(|word| word.as_str() == kind)?;
        // A trainer's own update rides inside a stage_step line.
        let update = object.get("update").and_then(serde_json::Value::as_object);
        let field = |name: &str| {
            object
                .get(name)
                .or_else(|| update.and_then(|update| update.get(name)))
        };
        let count = |name: &str| {
            field(name)
                .and_then(serde_json::Value::as_u64)
                .map(Measure::of_line)
        };
        let real = |name: &str| {
            field(name)
                .and_then(serde_json::Value::as_f64)
                .filter(|value| value.is_finite())
                .map(Measure::of_line)
        };
        let elapsed_ms = object.get("elapsed").and_then(|elapsed| {
            let secs = elapsed.get("secs")?.as_u64()?;
            let nanos = elapsed.get("nanos")?.as_u64()?;
            Some(Measure::of_line(
                secs.checked_mul(1000)?.checked_add(nanos / 1_000_000)?,
            ))
        });
        Some(Self {
            job,
            kind,
            node: count("node_idx"),
            stage: object
                .get("stage_name")
                .and_then(serde_json::Value::as_str)
                .and_then(|name| Label::lookup(stages, name)),
            step: count("step"),
            total: count("total"),
            loss: real("loss"),
            eval_loss: real("eval_loss"),
            lr: real("lr"),
            attempt: count("attempt"),
            max_attempts: count("max_attempts"),
            upstream: count("upstream_idx"),
            elapsed_ms,
            waited_ms: count("waited_ms"),
            paused_ms: count("paused_ms"),
            backoff_ms: count("backoff_ms"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::SidecarJob;

    fn job() -> SidecarJob {
        SidecarJob::for_tests("job")
    }

    struct Stages;
    impl Vocabulary for Stages {
        fn contains(&self, word: &str) -> bool {
            word == "train"
        }
    }

    #[test]
    fn a_line_leaves_as_its_kind_stage_and_numbers_only() {
        let line = serde_json::json!({
            "kind": "stage_failed", "node_idx": 2, "stage_name": "train",
            "error": "could not read /srv/clinical/ward7/rec.edf",
            "failure": {"message": "patient Alice"}
        });
        let out = ExportLine::of(job(), &line, &Stages).unwrap();
        let json = crate::cloud::gatekeeper::to_string(&out).unwrap();
        assert_eq!(
            json,
            r#"{"job":"job","kind":"stage_failed","node":2,"stage":"train"}"#
        );

        let step = serde_json::json!({
            "kind": "stage_step", "node_idx": 0, "stage_name": "/srv/clinical",
            "update": {"kind": "step", "step": 3, "total": 10, "loss": 0.5, "lr": 1e-4,
                       "phase": "patient Alice"}
        });
        let out = ExportLine::of(job(), &step, &Stages).unwrap();
        let json = serde_json::to_value(&out).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"job": "job", "kind": "stage_step", "node": 0, "step": 3,
                               "total": 10, "loss": 0.5, "lr": 1e-4})
        );
        let end = serde_json::json!({"kind": "stage_end", "elapsed": {"secs": 2, "nanos": 5_000_000},
                                     "content_id": "ab"});
        let out = ExportLine::of(job(), &end, &Stages).unwrap();
        assert_eq!(out.elapsed_ms.map(Measure::get), Some(2005));
        for unknown in [
            serde_json::json!({"kind": "patient_note", "text": "x"}),
            serde_json::json!({"kind": 3}),
            serde_json::json!(["stage_end"]),
            serde_json::json!("stage_end"),
        ] {
            assert!(ExportLine::of(job(), &unknown, &Stages).is_none());
        }
    }

    /// G2: a line marked restricted leaves in no form, and nor does a
    /// `stage_step` line whose forwarded trainer update is marked so (the
    /// stage relays the update as it was written, so the mark is inside
    /// it). A mark that is not a string fails closed; an open mark leaves.
    #[test]
    fn a_line_marked_restricted_or_forwarding_a_marked_update_does_not_leave() {
        let step = |outer: Option<serde_json::Value>, inner: Option<serde_json::Value>| {
            let mut update = serde_json::json!({"kind": "step", "step": 412, "total": 500,
                                                "loss": 0.0831, "lr": 1e-4, "vram_mb": 0});
            if let Some(class) = inner {
                update["data_class"] = class;
            }
            let mut line = serde_json::json!({"kind": "stage_step", "node_idx": 0,
                                              "stage_name": "train", "update": update});
            if let Some(class) = outer {
                line["data_class"] = class;
            }
            line
        };
        let restricted = serde_json::json!("restricted");
        for line in [
            step(Some(restricted.clone()), None),
            step(None, Some(restricted.clone())),
            step(None, Some(serde_json::json!("Clinical"))),
            step(None, Some(serde_json::json!(1))),
            step(Some(serde_json::json!(null)), None),
            serde_json::json!({"kind": "step", "step": 412, "total": 500, "loss": 0.0831,
                               "lr": 1e-4, "vram_mb": 0, "data_class": "restricted"}),
        ] {
            assert!(ExportLine::of(job(), &line, &Stages).is_none(), "{line}");
        }
        for open in [None, Some(serde_json::json!("internal"))] {
            let line = step(open.clone(), open);
            let out = ExportLine::of(job(), &line, &Stages).unwrap();
            assert_eq!(out.step.map(Measure::get), Some(412), "{line}");
        }
    }
}
