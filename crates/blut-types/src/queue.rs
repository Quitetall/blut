// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue view wire types for the general runner (#145, docs/GENERAL_RUNNER.md).
//!
//! `blut queue status --json` and the blut-web sidecar exchange a
//! [`QueueSnapshot`]: every job the host ledger knows, its nodes, why each
//! waiting node is held and when the job is estimated to finish.
//!
//! wasm32-safe: no filesystem, clocks or threads.

use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};
use crate::sched::{LeaseParentRef, PresenceView, TicketMeta};

/// Schema tag of [`QueueSnapshot`].
pub const QUEUE_SCHEMA: &str = "blut.queue/v1";

/// One view of the host queue.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueueSnapshot {
    /// Always [`QUEUE_SCHEMA`].
    pub schema: String,
    /// When the snapshot was taken (unix ms).
    pub generated_unix_ms: u64,
    /// The host the snapshot describes.
    pub host: String,
    /// Jobs, in queue order.
    pub jobs: Vec<QueueJob>,
    /// Pool usage.
    pub pools: Vec<PoolUsage>,
    /// Presence, when `[presence]` is configured (0.4 scheduling track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence: Option<PresenceView>,
}

impl QueueSnapshot {
    /// A snapshot with no jobs and no pools.
    pub fn empty(host: impl Into<String>, now_ms: u64) -> Self {
        Self {
            schema: QUEUE_SCHEMA.to_string(),
            generated_unix_ms: now_ms,
            host: host.into(),
            jobs: Vec::new(),
            pools: Vec::new(),
            presence: None,
        }
    }

    /// Add a job.
    pub fn with_job(mut self, job: QueueJob) -> Self {
        self.jobs.push(job);
        self
    }

    /// Add a pool.
    pub fn with_pool(mut self, pool: PoolUsage) -> Self {
        self.pools.push(pool);
        self
    }
}

/// The queue state of a whole job.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobQueueState {
    /// No node has been admitted yet.
    Queued,
    /// At least one node runs.
    Running,
    /// Paused.
    Paused,
    /// Finished successfully.
    Done,
    /// Finished with a failure.
    Failed,
    /// Cancelled.
    Cancelled,
    /// A state this reader does not know.
    #[serde(other)]
    Unknown,
}

/// The queue state of one node.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NodeQueueState {
    /// Waiting for its inputs.
    Pending,
    /// Inputs ready, waiting its turn.
    Queued,
    /// Held by an admission rule.
    Held,
    /// Running.
    Running,
    /// Paused.
    Paused,
    /// Finished successfully.
    Done,
    /// Failed.
    Failed,
    /// Skipped (a cache hit or a condition).
    Skipped,
    /// Not run because an upstream node failed.
    UpstreamFailed,
    /// Cancelled.
    Cancelled,
    /// A state this reader does not know.
    #[serde(other)]
    Unknown,
}

/// A duration estimate for a node.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Estimate {
    /// Too few past runs to estimate.
    NoHistory {
        /// Past runs on record.
        samples: u32,
        /// Runs needed before an estimate is given.
        min_samples: u32,
    },
    /// An estimate from past runs.
    Known {
        /// Past runs the estimate uses.
        samples: u32,
        /// Median duration (ms).
        median_ms: u64,
        /// 80th percentile duration (ms).
        p80_ms: u64,
        /// Time left for a running node (ms).
        remaining_ms: Option<u64>,
    },
    /// Held by a rule, so no finish time can be given.
    Blocked {
        /// The rule that holds the node.
        rule: String,
    },
}

impl Estimate {
    /// No estimate yet: `samples` of `min_samples` runs recorded.
    pub fn no_history(samples: u32, min_samples: u32) -> Self {
        Estimate::NoHistory {
            samples,
            min_samples,
        }
    }

    /// An estimate from `samples` past runs.
    pub fn known(samples: u32, median_ms: u64, p80_ms: u64, remaining_ms: Option<u64>) -> Self {
        Estimate::Known {
            samples,
            median_ms,
            p80_ms,
            remaining_ms,
        }
    }

    /// No finish time while `rule` holds the node.
    pub fn blocked(rule: impl Into<String>) -> Self {
        Estimate::Blocked { rule: rule.into() }
    }
}

impl Default for Estimate {
    fn default() -> Self {
        Estimate::no_history(0, 0)
    }
}

fn fmt_minutes(ms: u64) -> String {
    let minutes = ms.div_ceil(60_000);
    format!("~{minutes}m")
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Estimate::NoHistory {
                samples,
                min_samples,
            } => write!(f, "no history ({samples} of {min_samples} samples)"),
            Estimate::Known {
                samples,
                median_ms,
                remaining_ms,
                ..
            } => write!(
                f,
                "{} ({samples} samples)",
                fmt_minutes(remaining_ms.unwrap_or(*median_ms))
            ),
            Estimate::Blocked { rule } => {
                write!(f, "blocked by {rule}; no finish estimate while held")
            }
        }
    }
}

/// Usage sampled from a running node.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservedUsage {
    /// CPU use in percent of one core.
    pub cpu_pct: Option<f32>,
    /// Resident memory in bytes.
    pub rss_bytes: Option<u64>,
    /// GPU memory in MiB.
    pub gpu_mem_mib: Option<u64>,
    /// When the sample was taken (unix ms).
    pub sampled_unix_ms: u64,
}

impl ObservedUsage {
    /// An empty sample taken at `sampled_unix_ms`.
    pub fn new(sampled_unix_ms: u64) -> Self {
        Self {
            sampled_unix_ms,
            ..Self::default()
        }
    }
}

/// Use of one named pool.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PoolUsage {
    /// Pool name.
    pub name: String,
    /// Slots in the pool.
    pub capacity: u32,
    /// Slots held by ledger leases.
    pub used: u32,
    /// Slots held by legacy slot holders outside the ledger.
    pub legacy_used: u32,
}

impl PoolUsage {
    /// A pool with this capacity and nothing in use.
    pub fn new(name: impl Into<String>, capacity: u32) -> Self {
        Self {
            name: name.into(),
            capacity,
            used: 0,
            legacy_used: 0,
        }
    }
}

/// One node of a queued job.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueueNode {
    /// Plan node index.
    pub idx: u32,
    /// Stage name.
    pub stage: String,
    /// Human label, when the stage gives one.
    pub label: Option<String>,
    /// Node state.
    pub state: NodeQueueState,
    /// Why the node is held.
    pub held_by: Vec<HoldReason>,
    /// Time since the node began (ms).
    pub elapsed_ms: Option<u64>,
    /// Duration estimate.
    pub estimate: Estimate,
    /// Declared needs.
    pub needs: Option<ResourceNeeds>,
    /// Granted resources.
    pub granted: Option<NodeResources>,
    /// Observed usage.
    pub observed: Option<ObservedUsage>,
    /// Host the node runs on.
    pub host: Option<String>,
    /// Position in the host queue.
    pub queue_position: Option<u32>,
    /// What the node's ticket carries besides class and needs (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<TicketMeta>,
    /// The node's remaining critical path (ms), when known (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp_ms: Option<u64>,
}

impl QueueNode {
    /// A node in `state`, with nothing else known.
    pub fn new(idx: u32, stage: impl Into<String>, state: NodeQueueState) -> Self {
        Self {
            idx,
            stage: stage.into(),
            label: None,
            state,
            held_by: Vec::new(),
            elapsed_ms: None,
            estimate: Estimate::default(),
            needs: None,
            granted: None,
            observed: None,
            host: None,
            queue_position: None,
            meta: None,
            cp_ms: None,
        }
    }
}

/// One job in the queue.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueueJob {
    /// Job id.
    pub job_id: String,
    /// Job name.
    pub name: Option<String>,
    /// Queue class.
    pub class: QueueClass,
    /// Job state.
    pub state: JobQueueState,
    /// When the job was submitted (unix ms).
    pub submitted_unix_ms: Option<u64>,
    /// Nodes.
    pub nodes: Vec<QueueNode>,
    /// Estimated finish time (unix ms).
    pub estimate_finish_unix_ms: Option<u64>,
    /// The finish estimate leaves out nodes without history.
    pub estimate_is_lower_bound: bool,
}

impl QueueJob {
    /// A job with no nodes yet.
    pub fn new(job_id: impl Into<String>, class: QueueClass, state: JobQueueState) -> Self {
        Self {
            job_id: job_id.into(),
            name: None,
            class,
            state,
            submitted_unix_ms: None,
            nodes: Vec::new(),
            estimate_finish_unix_ms: None,
            estimate_is_lower_bound: false,
        }
    }
}

/// Whether a ledger entry is waiting or holds a lease.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueueEntryState {
    /// Waiting for admission.
    Waiting,
    /// Admitted; holds a lease.
    Leased,
}

/// One node's entry in the host ledger.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueueEntry {
    /// Job id.
    pub job_id: String,
    /// Plan node index.
    pub node_idx: u32,
    /// Queue class.
    pub class: QueueClass,
    /// What the node needs.
    pub needs: ResourceNeeds,
    /// When the entry was filed (unix ms).
    pub enqueued_unix_ms: u64,
    /// Waiting or leased.
    pub state: QueueEntryState,
    /// Why the entry waits.
    pub holds: Vec<HoldReason>,
    /// Lease id, once leased.
    pub lease_id: Option<String>,
    /// Process that owns the entry.
    pub pid: Option<u32>,
    /// Boot id of the owning process's host.
    pub boot_id: Option<String>,
    /// Host of the owning process.
    pub host: Option<String>,
    /// What the ticket carries besides class and needs (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<TicketMeta>,
    /// The duration estimate the decision used (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<Estimate>,
    /// The node's remaining critical path (ms), when known (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp_ms: Option<u64>,
    /// The node's declared hard timeout (ms), which bounds EASY backfill (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    /// The lease was admitted ahead of unheld tickets (0.4).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub backfilled: bool,
    /// The lease a nested launch runs under (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<LeaseParentRef>,
    /// The blut version that wrote the entry; absent before 0.4.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

impl QueueEntry {
    /// A waiting entry with no holds.
    pub fn new(
        job_id: impl Into<String>,
        node_idx: u32,
        class: QueueClass,
        needs: ResourceNeeds,
        enqueued_unix_ms: u64,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            node_idx,
            class,
            needs,
            enqueued_unix_ms,
            state: QueueEntryState::Waiting,
            holds: Vec::new(),
            lease_id: None,
            pid: None,
            boot_id: None,
            host: None,
            meta: None,
            estimate: None,
            cp_ms: None,
            timeout_ms: None,
            backfilled: false,
            parent: None,
            engine: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::HoldKind;

    fn full_snapshot() -> QueueSnapshot {
        let mut held = QueueNode::new(1, "train", NodeQueueState::Held);
        held.label = Some("train fold 1".into());
        held.held_by = vec![
            HoldReason::new("ram-free", HoldKind::Ambient)
                .with_resource("ram")
                .with_current(10.0)
                .with_limit(">=", 16.0)
                .with_unit("G"),
        ];
        held.estimate = Estimate::blocked("ram-free");
        held.needs = Some(
            ResourceNeeds::new()
                .with_cpu_millis(2000)
                .with_ram_bytes(1 << 30),
        );
        held.queue_position = Some(1);
        let mut running = QueueNode::new(0, "prep", NodeQueueState::Running);
        running.elapsed_ms = Some(90_000);
        running.estimate = Estimate::known(5, 120_000, 150_000, Some(30_000));
        running.granted = Some(
            NodeResources::new()
                .with_cpu_millis(1000)
                .with_gpu_devices(vec![0]),
        );
        let mut observed = ObservedUsage::new(1_700_000_000_000);
        observed.rss_bytes = Some(4096);
        running.observed = Some(observed);
        running.host = Some("box1".into());
        let mut job = QueueJob::new("job-1", QueueClass::Ci, JobQueueState::Running);
        job.name = Some("nightly".into());
        job.submitted_unix_ms = Some(1_700_000_000_000);
        job.nodes = vec![running, held];
        job.estimate_finish_unix_ms = Some(1_700_000_200_000);
        job.estimate_is_lower_bound = true;
        let mut pool = PoolUsage::new("4tb", 2);
        pool.used = 1;
        QueueSnapshot::empty("box1", 1_700_000_100_000)
            .with_job(job)
            .with_pool(pool)
    }

    const GOLDEN: &str = r#"{"schema":"blut.queue/v1","generated_unix_ms":1700000100000,"host":"box1","jobs":[{"job_id":"job-1","name":"nightly","class":"ci","state":"running","submitted_unix_ms":1700000000000,"nodes":[{"idx":0,"stage":"prep","label":null,"state":"running","held_by":[],"elapsed_ms":90000,"estimate":{"kind":"known","samples":5,"median_ms":120000,"p80_ms":150000,"remaining_ms":30000},"needs":null,"granted":{"cpu_millis":1000,"ram_bytes":0,"gpu_devices":[0],"pools":{}},"observed":{"cpu_pct":null,"rss_bytes":4096,"gpu_mem_mib":null,"sampled_unix_ms":1700000000000},"host":"box1","queue_position":null},{"idx":1,"stage":"train","label":"train fold 1","state":"held","held_by":[{"rule":"ram-free","kind":"ambient","resource":"ram","current":10.0,"limit":16.0,"cmp":">=","unit":"G","reason":null,"host":null,"observed_unix_ms":null}],"elapsed_ms":null,"estimate":{"kind":"blocked","rule":"ram-free"},"needs":{"cpu_millis":2000,"ram_bytes":1073741824,"gpu":{"count":0,"min_vram_mib":0},"io":null,"pools":{}},"granted":null,"observed":null,"host":null,"queue_position":1}],"estimate_finish_unix_ms":1700000200000,"estimate_is_lower_bound":true}],"pools":[{"name":"4tb","capacity":2,"used":1,"legacy_used":0}]}"#;

    #[test]
    fn snapshot_serde_golden() {
        let snap = full_snapshot();
        let json = serde_json::to_string(&snap).unwrap();
        assert_eq!(json, GOLDEN);
        let back: QueueSnapshot = serde_json::from_str(GOLDEN).unwrap();
        assert_eq!(back, snap);
    }

    #[test]
    fn scheduling_fields_are_left_out_when_unset_and_round_trip_when_set() {
        let mut entry = QueueEntry::new("j", 1, QueueClass::Batch, ResourceNeeds::new(), 5);
        let bare = serde_json::to_value(&entry).unwrap();
        for key in [
            "meta",
            "estimate",
            "cp_ms",
            "timeout_ms",
            "backfilled",
            "parent",
            "engine",
        ] {
            assert!(bare.get(key).is_none(), "{key} left out");
        }
        entry.meta = Some(TicketMeta::new().with_project("p"));
        entry.estimate = Some(Estimate::known(3, 10, 20, None));
        entry.cp_ms = Some(7);
        entry.timeout_ms = Some(9);
        entry.backfilled = true;
        entry.parent = Some(LeaseParentRef::new("l", "pj", 2));
        entry.engine = Some("0.4.0-alpha.1".into());
        let json = serde_json::to_string(&entry).unwrap();
        assert_eq!(serde_json::from_str::<QueueEntry>(&json).unwrap(), entry);

        let mut node = QueueNode::new(0, "s", NodeQueueState::Queued);
        node.meta = Some(TicketMeta::new().with_priority(5).unwrap());
        node.cp_ms = Some(1);
        let snap = QueueSnapshot::empty("h", 1).with_job({
            let mut job = QueueJob::new("j", QueueClass::Batch, JobQueueState::Queued);
            job.nodes = vec![node];
            job
        });
        let value = serde_json::to_value(&snap).unwrap();
        assert_eq!(value["jobs"][0]["nodes"][0]["meta"]["priority"], 5);
        assert!(value.get("presence").is_none());
    }

    #[test]
    fn unknown_states_deserialize_to_unknown() {
        assert_eq!(
            serde_json::from_str::<NodeQueueState>("\"teleporting\"").unwrap(),
            NodeQueueState::Unknown
        );
        assert_eq!(
            serde_json::from_str::<JobQueueState>("\"archived\"").unwrap(),
            JobQueueState::Unknown
        );
        assert_eq!(
            serde_json::from_str::<NodeQueueState>("\"upstream_failed\"").unwrap(),
            NodeQueueState::UpstreamFailed
        );
    }

    #[test]
    fn estimate_display() {
        assert_eq!(
            Estimate::no_history(1, 3).to_string(),
            "no history (1 of 3 samples)"
        );
        assert_eq!(
            Estimate::known(4, 125_000, 200_000, None).to_string(),
            "~3m (4 samples)"
        );
        assert_eq!(
            Estimate::blocked("gpu-idle").to_string(),
            "blocked by gpu-idle; no finish estimate while held"
        );
    }
}
