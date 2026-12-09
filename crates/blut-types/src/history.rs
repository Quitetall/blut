// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Run-history samples (DurationSample) for #141 duration estimates.
//!
//! The engine folds every finished job's status log into one
//! [`DurationSample`] per node that ran to an end, and appends them to
//! `<admission_state_dir>/history/durations.jsonl`, one JSON object per line
//! (docs/GENERAL_RUNNER.md, "Admission state directory"). Estimates group
//! the samples by repository and workload.
//!
//! wasm32-safe: no filesystem, clocks or threads.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::admission::{QueueClass, ResourceNeeds};

/// Past runs needed before a node gets a duration estimate.
pub const DEFAULT_MIN_SAMPLES: u32 = 3;

/// How a sampled node ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SampleOutcome {
    /// The node produced its output.
    Done,
    /// The node failed.
    Failed,
    /// The node was cancelled while it ran.
    Cancelled,
}

impl SampleOutcome {
    /// The lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            SampleOutcome::Done => "done",
            SampleOutcome::Failed => "failed",
            SampleOutcome::Cancelled => "cancelled",
        }
    }
}

impl std::fmt::Display for SampleOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// How long one node of one job ran.
///
/// `workload` is what estimates are keyed on, together with `repo`: the
/// node's label when its stage gives one, else its stage name.
/// [`DurationSample::new`] sets it to the stage name and
/// [`DurationSample::with_label`] to the label.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DurationSample {
    /// The repository the job was launched from (its git remote URL, else
    /// its checkout path), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// The workload: the node's label, else its stage name.
    pub workload: String,
    /// The node's stage name.
    pub stage: String,
    /// The node's label, when its stage gives one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The host the node ran on, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// The queue class the job was launched in, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<QueueClass>,
    /// The node's declared needs, when it declared any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<ResourceNeeds>,
    /// Run time (ms): from host admission (from the start, when the node
    /// was not admitted by the host queue) to the end, less the time the
    /// node spent paused.
    pub elapsed_ms: u64,
    /// Time the node waited for host admission (ms), when the host queue
    /// admitted it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_ms: Option<u64>,
    /// How the node ended.
    pub outcome: SampleOutcome,
    /// When the node ended (unix ms).
    pub finished_unix_ms: u64,
    /// The job the node belongs to.
    pub job_id: String,
    /// The node's position in the job's plan (its `node_idx`).
    pub node_idx: u32,
}

impl DurationSample {
    /// A sample of node `node_idx` of `job_id`, a `stage` node that ended
    /// with `outcome` at `finished_unix_ms` after running `elapsed_ms`. Its
    /// workload is the stage name until [`with_label`](Self::with_label)
    /// gives it a label.
    pub fn new(
        job_id: impl Into<String>,
        node_idx: u32,
        stage: impl Into<String>,
        outcome: SampleOutcome,
        elapsed_ms: u64,
        finished_unix_ms: u64,
    ) -> Self {
        let stage = stage.into();
        Self {
            repo: None,
            workload: stage.clone(),
            stage,
            label: None,
            host: None,
            class: None,
            needs: None,
            elapsed_ms,
            queued_ms: None,
            outcome,
            finished_unix_ms,
            job_id: job_id.into(),
            node_idx,
        }
    }

    /// Set the node's label, which also becomes its workload.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let label = label.into();
        self.workload = label.clone();
        self.label = Some(label);
        self
    }

    /// Set the repository.
    pub fn with_repo(mut self, repo: impl Into<String>) -> Self {
        self.repo = Some(repo.into());
        self
    }

    /// Set the host the node ran on.
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = Some(host.into());
        self
    }

    /// Set the queue class.
    pub fn with_class(mut self, class: QueueClass) -> Self {
        self.class = Some(class);
        self
    }

    /// Set the declared needs.
    pub fn with_needs(mut self, needs: ResourceNeeds) -> Self {
        self.needs = Some(needs);
        self
    }

    /// Set the time waited for host admission (ms).
    pub fn with_queued_ms(mut self, queued_ms: u64) -> Self {
        self.queued_ms = Some(queued_ms);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_workload_is_the_label_else_the_stage() {
        let plain = DurationSample::new("j", 0, "train", SampleOutcome::Done, 10, 20);
        assert_eq!(plain.workload, "train");
        assert_eq!(plain.label, None);
        let labelled = plain.with_label("sleep 2");
        assert_eq!(labelled.workload, "sleep 2");
        assert_eq!(labelled.stage, "train");
        assert_eq!(labelled.label.as_deref(), Some("sleep 2"));
    }

    #[test]
    fn history_sample_line_omits_unset_fields_and_round_trips() {
        let bare = DurationSample::new("j1", 2, "fit", SampleOutcome::Failed, 1500, 99);
        let line = serde_json::to_string(&bare).unwrap();
        assert_eq!(
            line,
            r#"{"workload":"fit","stage":"fit","elapsed_ms":1500,"outcome":"failed","finished_unix_ms":99,"job_id":"j1","node_idx":2}"#
        );
        let full = bare
            .with_label("fit small")
            .with_repo("https://example.org/r.git")
            .with_host("box")
            .with_class(QueueClass::Ci)
            .with_needs(ResourceNeeds::new().with_cpu_millis(2000))
            .with_queued_ms(7);
        let line = serde_json::to_string(&full).unwrap();
        let back: DurationSample = serde_json::from_str(&line).unwrap();
        assert_eq!(back, full);
        assert!(line.contains(r#""class":"ci""#), "{line}");
        assert!(line.contains(r#""queued_ms":7"#), "{line}");
    }

    #[test]
    fn history_outcome_names() {
        for (outcome, name) in [
            (SampleOutcome::Done, "done"),
            (SampleOutcome::Failed, "failed"),
            (SampleOutcome::Cancelled, "cancelled"),
        ] {
            assert_eq!(outcome.to_string(), name);
            assert_eq!(
                serde_json::to_string(&outcome).unwrap(),
                format!("\"{name}\"")
            );
        }
    }
}
