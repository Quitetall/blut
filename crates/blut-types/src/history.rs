// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Run-history samples (DurationSample) for #141 duration estimates.
//!
//! The engine folds every finished job's status log into one
//! [`DurationSample`] per node that ran to an end, and appends them to
//! `<admission_state_dir>/history/durations.jsonl`, one JSON object per line
//! (docs/GENERAL_RUNNER.md, "Admission state directory"). Estimates group
//! the samples by repository and workload, and per-node estimates also by
//! node and participation profile (docs/PARTICIPATION.md P8).
//!
//! wasm32-safe: no filesystem, clocks or threads.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::admission::{QueueClass, ResourceNeeds};

/// Past runs needed before a node gets a duration estimate.
pub const DEFAULT_MIN_SAMPLES: u32 = 3;

/// The profile of a sample recorded under no known participation profile: a
/// sample from before profiles were recorded (a line without `profile` reads
/// as this), or one from a node without `[presence]`. Estimates for a profile
/// with too little history of its own fall back to it.
pub const UNKNOWN_PROFILE: &str = "unknown";

fn unknown_profile() -> String {
    UNKNOWN_PROFILE.to_string()
}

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
    /// The stable identity of the node (machine) it ran on (P8,
    /// docs/PARTICIPATION.md), when recorded. Samples written before node
    /// identities, and nodes placed on another host, have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// The participation profile (docs/PARTICIPATION.md P5) in force on that
    /// node when the node was admitted: `present`, `away` or a named profile.
    /// [`UNKNOWN_PROFILE`] when none was recorded; a line written before
    /// profiles were recorded reads as it.
    #[serde(default = "unknown_profile")]
    pub profile: String,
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
    /// gives it a label, and its profile [`UNKNOWN_PROFILE`] until
    /// [`with_profile`](Self::with_profile) names one.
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
            node: None,
            profile: unknown_profile(),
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

    /// Set the identity of the node (machine) it ran on.
    pub fn with_node(mut self, node: impl Into<String>) -> Self {
        self.node = Some(node.into());
        self
    }

    /// Set the participation profile it ran under.
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = profile.into();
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

/// Where a per-node duration estimate came from (P8).
///
/// For an estimate under a profile, the node's own runs count in this order:
/// those under that profile ([`Node`](Self::Node)), those under
/// [`UNKNOWN_PROFILE`] ([`UnknownProfile`](Self::UnknownProfile)), those
/// under every profile ([`AnyProfile`](Self::AnyProfile)); then every node's
/// runs ([`Calibrated`](Self::Calibrated), [`AllNodes`](Self::AllNodes)).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EstimateBasis {
    /// The node's own past runs of the workload: under the profile asked
    /// for, when the estimate names one.
    Node,
    /// The node's own runs recorded under [`UNKNOWN_PROFILE`] (from before
    /// profiles were recorded): too few under the profile asked for.
    UnknownProfile,
    /// The node's own runs under every profile: too few under the profile
    /// asked for and under [`UNKNOWN_PROFILE`].
    AnyProfile,
    /// Every node's runs, each scaled by its node's calibrated speed
    /// relative to this node's: the node has too few runs of its own.
    Calibrated,
    /// Every node's runs, unscaled: the node has too few runs of its own
    /// and no calibrated speed (or none of the other nodes has one).
    AllNodes,
}

impl EstimateBasis {
    /// The snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            EstimateBasis::Node => "node",
            EstimateBasis::UnknownProfile => "unknown_profile",
            EstimateBasis::AnyProfile => "any_profile",
            EstimateBasis::Calibrated => "calibrated",
            EstimateBasis::AllNodes => "all_nodes",
        }
    }
}

impl std::fmt::Display for EstimateBasis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A node's relative CPU speed, measured by `blut node calibrate` (P8).
///
/// `speed` is the reference time of the calibration workload over the
/// fastest measured run: 2.0 runs it twice as fast as the reference. Only
/// ratios between nodes are meaningful, and only between calibrations of
/// the same `version`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeSpeed {
    /// The node's identity.
    pub node: String,
    /// Relative speed (reference time over the fastest run).
    pub speed: f64,
    /// The fastest run of the workload (ms).
    pub best_ms: u64,
    /// Runs measured.
    pub runs: u32,
    /// Version of the calibration workload.
    pub version: u32,
    /// When it was measured (unix ms).
    pub measured_unix_ms: u64,
}

impl NodeSpeed {
    /// `node`'s speed `speed`, from the fastest of `runs` runs of `best_ms`
    /// of workload `version`, measured at `measured_unix_ms`.
    pub fn new(
        node: impl Into<String>,
        speed: f64,
        best_ms: u64,
        runs: u32,
        version: u32,
        measured_unix_ms: u64,
    ) -> Self {
        Self {
            node: node.into(),
            speed,
            best_ms,
            runs,
            version,
            measured_unix_ms,
        }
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
            r#"{"workload":"fit","stage":"fit","profile":"unknown","elapsed_ms":1500,"outcome":"failed","finished_unix_ms":99,"job_id":"j1","node_idx":2}"#
        );
        let full = bare
            .with_label("fit small")
            .with_repo("https://example.org/r.git")
            .with_host("box")
            .with_node("host-0123456789abcdef")
            .with_profile("present")
            .with_class(QueueClass::Ci)
            .with_needs(ResourceNeeds::new().with_cpu_millis(2000))
            .with_queued_ms(7);
        let line = serde_json::to_string(&full).unwrap();
        let back: DurationSample = serde_json::from_str(&line).unwrap();
        assert_eq!(back, full);
        assert!(line.contains(r#""class":"ci""#), "{line}");
        assert!(line.contains(r#""queued_ms":7"#), "{line}");
        assert!(line.contains(r#""node":"host-0123456789abcdef""#), "{line}");
        assert!(line.contains(r#""profile":"present""#), "{line}");
    }

    #[test]
    fn history_line_from_before_node_identities_still_parses() {
        let old = r#"{"workload":"w","stage":"s","host":"box","elapsed_ms":5,"outcome":"done","finished_unix_ms":9,"job_id":"j","node_idx":0}"#;
        let sample: DurationSample = serde_json::from_str(old).unwrap();
        assert_eq!(sample.node, None);
        assert_eq!(sample.host.as_deref(), Some("box"));
        assert_eq!(sample.profile, UNKNOWN_PROFILE, "a line without a profile");
    }

    #[test]
    fn history_basis_names() {
        for (basis, name) in [
            (EstimateBasis::Node, "node"),
            (EstimateBasis::UnknownProfile, "unknown_profile"),
            (EstimateBasis::AnyProfile, "any_profile"),
            (EstimateBasis::Calibrated, "calibrated"),
            (EstimateBasis::AllNodes, "all_nodes"),
        ] {
            assert_eq!(basis.to_string(), name);
            assert_eq!(
                serde_json::to_string(&basis).unwrap(),
                format!("\"{name}\"")
            );
        }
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
