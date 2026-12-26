// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Finish-time estimates for queued jobs (#141, P141-estimate), built from the
//! duration history and the ledger's queue order.
//!
//! [`estimate_queue`] plays the host queue forward in time over an
//! [`AdmissionState`], a discrete-event simulation:
//!
//! - a running node finishes at its admission plus its duration estimate, or
//!   now when it has already run longer than that;
//! - at each event, the waiting tickets are decided again in queue order by
//!   the ledger's own policy (`queue_policy::decide`, never a copy of it)
//!   until a pass admits nothing; then time moves to the next finish, or to
//!   the next ageing step of a waiting ticket;
//! - a node whose predecessors have all finished files a ticket at that
//!   time, with its job's class and its needs;
//! - a node held by an ambient rule or a pause never starts, and a paused
//!   running node never finishes (it keeps what it holds). They and their
//!   dependants are blocked by that rule and get no time;
//! - a node with too little history takes no time, so every time that
//!   depends on it is a lower bound: its dependants', and any admission it
//!   might still delay;
//! - two runs: median durations give the estimate, 80th percentiles the
//!   upper figure.
//!
//! Every node estimate carries the sample count of its history.
//!
//! [`AdmissionState::read`] reads the live state (`broker.toml`, the ledger,
//! every live job's records); [`AdmissionState::replay`] rebuilds the state a
//! recorded queue was in at a past time, from the ledger's `events.jsonl` and
//! the job status logs cut at that time. Neither writes anything.

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::admission::{HoldReason, QueueClass, ResourceNeeds};
use blut_types::history::{DurationSample, EstimateBasis};
use blut_types::queue::{Estimate, QueueSnapshot};
use serde::{Deserialize, Serialize};

use super::history::{self, EstimateKey};
use super::queue_policy::Policy;
use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::CapacityConfig;
use crate::error::{Result, TrainError};

mod replay;
mod simulate;

use self::replay::{LedgerNode, job_progress, line_at_ms, replay_ledger, submitted_from_id};
pub use self::simulate::estimate_queue;

/// Schema tag of `blut queue estimate --json`.
pub const ESTIMATE_SCHEMA: &str = "blut.queue-estimate/v1";

/// The simulation stops after this many events. Nodes it has not placed by
/// then get no time.
pub const MAX_EVENTS: usize = 100_000;

/// The rule of a pause hold (`pause` module).
const PAUSED_RULE: &str = "paused";

// ── history ─────────────────────────────────────────────────────────────

/// Where duration estimates come from.
pub trait HistorySource {
    /// The duration estimate of one workload.
    fn estimate(&self, key: &EstimateKey) -> Estimate;
}

/// Estimates from these samples ([`history::estimate_from`]), with no ingest.
impl HistorySource for Vec<DurationSample> {
    fn estimate(&self, key: &EstimateKey) -> Estimate {
        history::estimate_from(self, key)
    }
}

/// The duration history on disk ([`history::estimate_node`]), which first
/// ingests finished jobs at most once per `history::INGEST_INTERVAL`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default)]
pub struct DiskHistory;

impl DiskHistory {
    /// The history under the admission state directory.
    pub fn new() -> Self {
        Self
    }
}

impl HistorySource for DiskHistory {
    fn estimate(&self, key: &EstimateKey) -> Estimate {
        history::estimate_node(key)
    }
}

/// The duration history on disk, estimated for one node (P8,
/// docs/PARTICIPATION.md, [`history::estimate_detail`]): every key gets
/// that node, and the profile when one is set
/// ([`NodeDiskHistory::with_profile`]). It remembers where each estimate
/// came from, for [`NodeDiskHistory::annotate`].
#[derive(Debug)]
pub struct NodeDiskHistory {
    node: String,
    profile: Option<String>,
    ctx: history::NodeContext,
    bases: std::sync::Mutex<BTreeMap<(Option<String>, String), EstimateBasis>>,
}

impl NodeDiskHistory {
    /// Estimates for `node` under any profile, with this machine and the
    /// speeds in `ctx`.
    pub fn new(node: impl Into<String>, ctx: history::NodeContext) -> Self {
        Self {
            node: node.into(),
            profile: None,
            ctx,
            bases: std::sync::Mutex::new(BTreeMap::new()),
        }
    }

    /// Estimate under participation profile `profile`: the node's runs
    /// under it count first ([`history::EstimateKey::with_profile`]).
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    /// The node estimated for.
    pub fn node(&self) -> &str {
        &self.node
    }

    /// The profile estimated under, when one is set.
    pub fn profile(&self) -> Option<&str> {
        self.profile.as_deref()
    }

    /// Set each node's [`NodeEstimate::basis`] in `estimate` from the
    /// estimates this history gave, `repos` naming each job's repository.
    pub fn annotate(&self, estimate: &mut QueueEstimate, repos: &BTreeMap<String, Option<String>>) {
        let bases = self.bases.lock().unwrap_or_else(|p| p.into_inner());
        for job in &mut estimate.jobs {
            let repo = repos.get(&job.job_id).cloned().flatten();
            for node in &mut job.nodes {
                node.basis = bases.get(&(repo.clone(), node.workload.clone())).copied();
            }
        }
    }
}

impl HistorySource for NodeDiskHistory {
    fn estimate(&self, key: &EstimateKey) -> Estimate {
        let mut key = key.clone().with_node(self.node.clone());
        if let Some(profile) = &self.profile {
            key = key.with_profile(profile.clone());
        }
        let detail = history::estimate_node_detail_with(&key, &self.ctx);
        if let Some(basis) = detail.basis {
            self.bases
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert((key.repo.clone(), key.workload.clone()), basis);
        }
        detail.estimate
    }
}

// ── the input ───────────────────────────────────────────────────────────

/// Where one node of a job stands.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum NodeState {
    /// Waits for its predecessors; it files a ticket when the last one
    /// finishes.
    Pending,
    /// Waiting for admission since `since_unix_ms`. A hold of kind
    /// [`HoldKind::Ambient`](blut_types::admission::HoldKind::Ambient) or
    /// [`HoldKind::Paused`](blut_types::admission::HoldKind::Paused) keeps it from starting;
    /// other holds are the ledger's own and are decided again.
    Waiting {
        /// When it filed its ticket (unix ms).
        since_unix_ms: u64,
        /// Why it waits.
        holds: Vec<HoldReason>,
    },
    /// Running since its admission.
    Running {
        /// When it was admitted (unix ms).
        admitted_unix_ms: u64,
    },
    /// Running but paused by `rule`: it keeps what it holds and does not
    /// finish while paused.
    Paused {
        /// The rule that holds it.
        rule: String,
    },
    /// Finished well (done or a cache hit): its dependants may run.
    Finished,
    /// Will not run or ran badly (failed, cancelled, not selected, under a
    /// failed predecessor): its dependants never run.
    Dead,
}

impl NodeState {
    /// Waiting since `since_unix_ms` for these reasons.
    pub fn waiting(since_unix_ms: u64, holds: Vec<HoldReason>) -> Self {
        NodeState::Waiting {
            since_unix_ms,
            holds,
        }
    }

    /// Running since `admitted_unix_ms`.
    pub fn running(admitted_unix_ms: u64) -> Self {
        NodeState::Running { admitted_unix_ms }
    }

    /// Running but paused by `rule`.
    pub fn paused(rule: impl Into<String>) -> Self {
        NodeState::Paused { rule: rule.into() }
    }

    fn is_open(&self) -> bool {
        !matches!(self, NodeState::Finished | NodeState::Dead)
    }
}

/// One node of a job, as the simulation sees it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct NodeProgress {
    /// Plan node index.
    pub idx: u32,
    /// What its duration is keyed on: its label, else its stage name.
    pub workload: String,
    /// What it asks the host for.
    pub needs: ResourceNeeds,
    /// The plan indices it waits for.
    pub preds: Vec<u32>,
    /// Where it stands.
    pub state: NodeState,
}

impl NodeProgress {
    /// Node `idx` of `workload` in `state`, with no needs and no
    /// predecessors.
    pub fn new(idx: u32, workload: impl Into<String>, state: NodeState) -> Self {
        Self {
            idx,
            workload: workload.into(),
            needs: ResourceNeeds::new(),
            preds: Vec::new(),
            state,
        }
    }

    /// Set what it asks the host for.
    pub fn with_needs(mut self, needs: ResourceNeeds) -> Self {
        self.needs = needs;
        self
    }

    /// Set the plan indices it waits for.
    pub fn with_preds(mut self, preds: Vec<u32>) -> Self {
        self.preds = preds;
        self
    }
}

/// One job, as the simulation sees it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct JobProgress {
    /// Job id.
    pub job_id: String,
    /// Queue class.
    pub class: QueueClass,
    /// The repository it was launched from, which estimates are keyed on.
    pub repo: Option<String>,
    /// Its nodes, in plan order.
    pub nodes: Vec<NodeProgress>,
}

impl JobProgress {
    /// A job with no repository and no nodes.
    pub fn new(job_id: impl Into<String>, class: QueueClass) -> Self {
        Self {
            job_id: job_id.into(),
            class,
            repo: None,
            nodes: Vec::new(),
        }
    }

    /// Set the repository.
    pub fn with_repo(mut self, repo: impl Into<String>) -> Self {
        self.repo = Some(repo.into());
        self
    }

    /// Add a node.
    pub fn with_node(mut self, node: NodeProgress) -> Self {
        self.nodes.push(node);
        self
    }
}

/// What the host can hand out.
#[derive(Debug, Clone, PartialEq)]
enum CapacitySource {
    /// No host queue: only the DAG orders nodes.
    Unlimited,
    /// A given capacity.
    Fixed(ResourceNeeds),
    /// `[queue.capacity]` overrides, else the host's probe (its RAM less
    /// `reserve`), plus pool slots.
    Host {
        over: CapacityConfig,
        pools: Vec<(String, u32)>,
        reserve: u64,
    },
}

impl CapacitySource {
    fn of(cfg: &BrokerConfig) -> Self {
        CapacitySource::Host {
            over: cfg.queue.capacity().clone(),
            pools: cfg
                .pools
                .iter()
                .map(|(name, pool)| (name.to_string(), pool.slots))
                .collect(),
            reserve: cfg.queue.admission().reserve,
        }
    }

    /// The capacity to simulate with; `None` is unlimited. The host is
    /// probed only when `needed` (some open node has a known duration):
    /// without one every node takes no time, so capacity changes nothing
    /// but refusals.
    fn resolve(&self, needed: bool) -> Option<ResourceNeeds> {
        match self {
            CapacitySource::Unlimited => None,
            CapacitySource::Fixed(capacity) => Some(capacity.clone()),
            CapacitySource::Host {
                over,
                pools,
                reserve,
            } => {
                let probe_free = over.ram_bytes.is_some() && over.gpu.is_some();
                (needed || probe_free).then(|| host_capacity(over, pools, *reserve))
            }
        }
    }
}

/// The capacity the ledger checks: `[queue.capacity]` overrides, else the
/// available parallelism, the probed RAM less `reserve` and the probed GPUs,
/// plus every pool's slots. It follows the ledger's own probe
/// (`ledger::HostCapacity`).
fn host_capacity(over: &CapacityConfig, pools: &[(String, u32)], reserve: u64) -> ResourceNeeds {
    let snapshot = (over.ram_bytes.is_none() || over.gpu.is_none())
        .then(super::probe::ResourceSnapshot::probe);
    let cpu_millis = over.cpu_millis.unwrap_or_else(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        u32::try_from(cores.saturating_mul(1000)).unwrap_or(u32::MAX)
    });
    let ram_bytes = super::mem_admit::ram_capacity(
        over.ram_bytes,
        snapshot
            .as_ref()
            .map_or(0, |s| (s.mem_total_gb * (1u64 << 30) as f64) as u64),
        reserve,
    );
    let (gpus, max_vram) = match over.gpu {
        Some(n) => (n, u64::MAX),
        None => {
            let vram: Vec<u64> = snapshot
                .as_ref()
                .map(|s| {
                    s.gpus
                        .iter()
                        .map(|g| match g.vram_total_mib {
                            0 => u64::MAX,
                            mib => mib,
                        })
                        .collect()
                })
                .unwrap_or_default();
            (
                u32::try_from(vram.len()).unwrap_or(u32::MAX),
                vram.iter().copied().max().unwrap_or(u64::MAX),
            )
        }
    };
    let mut capacity = ResourceNeeds::new()
        .with_cpu_millis(cpu_millis)
        .with_ram_bytes(ram_bytes)
        .with_gpu(gpus, max_vram);
    for (name, slots) in pools {
        capacity = capacity.with_pool(name.clone(), *slots);
    }
    capacity
}

/// The host queue as the simulation starts from it: capacity, the pool use
/// outside the ledger, the queue policy and every live job with its nodes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionState {
    capacity: CapacitySource,
    outside: Vec<ResourceNeeds>,
    policy: Policy,
    jobs: Vec<JobProgress>,
}

impl Default for AdmissionState {
    fn default() -> Self {
        Self::new()
    }
}

impl AdmissionState {
    /// No capacity limit (only the DAG orders nodes), the default queue
    /// policy (ageing every 300 s, backfill on, ram gated, cpu not) and
    /// no jobs.
    pub fn new() -> Self {
        Self {
            capacity: CapacitySource::Unlimited,
            outside: Vec::new(),
            // The policy of an empty `[queue]` table.
            policy: Policy {
                gates: super::queue_policy::Gates::RAM,
                ..Policy::legacy()
            },
            jobs: Vec::new(),
        }
    }

    /// Gate cpu and ram as `admission` says, for every class
    /// (`[queue.admission]`).
    pub fn with_admission(
        mut self,
        admission: crate::config::broker::policy::AdmissionConfig,
    ) -> Self {
        self.policy.gates = super::queue_policy::Gates::all(admission);
        self
    }

    /// Simulate the host queue with this capacity (pools as slot counts,
    /// `gpu.min_vram_mib` the largest device's VRAM).
    pub fn with_capacity(mut self, capacity: ResourceNeeds) -> Self {
        self.capacity = CapacitySource::Fixed(capacity);
        self
    }

    /// Add use outside the ledger (legacy pool slot holders), held for the
    /// whole simulation.
    pub fn with_outside(mut self, needs: ResourceNeeds) -> Self {
        self.outside.push(needs);
        self
    }

    /// One class rank of ageing per `ms` of waiting; `0` is no ageing.
    pub fn with_age_step_ms(mut self, ms: u64) -> Self {
        self.policy.age_step_ms = ms;
        self
    }

    /// Turn conservative backfill on or off.
    pub fn with_backfill(mut self, backfill: bool) -> Self {
        self.policy.backfill = blut_types::sched::BackfillMode::from_bool(backfill);
        self
    }

    /// Add a job.
    pub fn with_job(mut self, job: JobProgress) -> Self {
        self.jobs.push(job);
        self
    }

    /// The jobs, in the order they were added (job id order when read).
    pub fn jobs(&self) -> &[JobProgress] {
        &self.jobs
    }

    /// The state of `cfg`'s host queue with no jobs: its policy and its
    /// capacity (unlimited when `cfg` was read from no file).
    fn of_config(cfg: &BrokerConfig) -> Result<Self> {
        let mut state = Self::new();
        state.policy = Policy::from_config(&cfg.queue)
            .map_err(|e| TrainError::other(format!("[queue]: {e}")))?;
        if cfg.source.is_some() {
            state.capacity = CapacitySource::of(cfg);
        }
        Ok(state)
    }

    /// The live state of this host at `now_ms`: `broker.toml` (with none,
    /// capacity is unlimited), the ledger's tickets and leases, the legacy
    /// pool use, and every live job's `plan.json`, status log, class,
    /// repository and pause records. Read-only.
    pub fn read(now_ms: u64) -> Result<Self> {
        let cfg = crate::config::broker::load()?;
        let mut state = Self::of_config(&cfg)?;
        for pool in super::ledger::pool_usage()? {
            if pool.legacy_used > 0 {
                state
                    .outside
                    .push(ResourceNeeds::new().with_pool(pool.name, pool.legacy_used));
            }
        }
        let ledger: BTreeMap<(String, u32), LedgerNode> = super::ledger::queue_entries()?
            .iter()
            .filter_map(LedgerNode::of_entry)
            .collect();
        let jobs_dir = crate::paths::jobs_dir()?;
        for summary in crate::jobs::list_jobs()? {
            if !summary.state.is_live() {
                continue;
            }
            let job_dir = jobs_dir.join(&summary.id);
            let lines = crate::jobs::read_status_lines_at(&job_dir).unwrap_or_default();
            let paused = crate::pause::paused_nodes(&summary.id).unwrap_or_default();
            if let Some(job) = job_progress(&summary.id, &job_dir, &lines, &ledger, &paused, now_ms)
            {
                state.jobs.push(job);
            }
        }
        Ok(state)
    }

    /// The state a recorded queue was in at `at_ms`: `cfg`'s capacity and
    /// policy, the ledger's `events.jsonl` (and `events.jsonl.1`) under
    /// `admission_dir`, and every job under `jobs_dir` submitted by then,
    /// with its status log cut at `at_ms`. In the record, a node admitted and
    /// not yet released holds a lease; one held and not yet admitted waits
    /// since its first hold; ambient and pause holds come from the cut
    /// status log. Status lines without a time are left out. Read-only.
    pub fn replay(
        cfg: &BrokerConfig,
        admission_dir: &Path,
        jobs_dir: &Path,
        at_ms: u64,
    ) -> Result<Self> {
        let mut state = Self::of_config(cfg)?;
        state.capacity = CapacitySource::of(cfg);
        let ledger = replay_ledger(admission_dir, at_ms)?;
        let entries = std::fs::read_dir(jobs_dir).map_err(|source| TrainError::Io {
            path: jobs_dir.to_path_buf(),
            source,
        })?;
        let mut ids: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        ids.sort();
        for id in ids {
            let job_dir = jobs_dir.join(&id);
            let lines: Vec<String> = crate::jobs::read_status_lines_at(&job_dir)?
                .into_iter()
                .filter(|line| line_at_ms(line).is_some_and(|at| at <= at_ms))
                .collect();
            let submitted = submitted_from_id(&id).is_some_and(|at| at <= at_ms);
            if lines.is_empty() && !submitted {
                continue;
            }
            let Some(job) = job_progress(&id, &job_dir, &lines, &ledger, &[], at_ms) else {
                continue;
            };
            if job.nodes.iter().any(|n| n.state.is_open()) {
                state.jobs.push(job);
            }
        }
        Ok(state)
    }
}

// ── the output ──────────────────────────────────────────────────────────

/// When the queue's jobs are estimated to finish.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueueEstimate {
    /// The time the simulation starts at (unix ms).
    pub now_unix_ms: u64,
    /// One entry per job, in the order of the state.
    pub jobs: Vec<JobEstimate>,
}

impl QueueEstimate {
    /// An estimate at `now_unix_ms` with no jobs.
    pub fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            jobs: Vec::new(),
        }
    }
}

/// When one job is estimated to finish.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobEstimate {
    /// Job id.
    pub job_id: String,
    /// Queue class.
    pub class: QueueClass,
    /// When its last open node finishes with median durations (unix ms).
    /// `None` when a node is blocked or refused, when the simulation could
    /// not place a node, or when no open node has history.
    pub finish_unix_ms: Option<u64>,
    /// The same with 80th-percentile durations.
    pub finish_p80_unix_ms: Option<u64>,
    /// The finish leaves out nodes without history: the job may end later.
    pub is_lower_bound: bool,
    /// The rule that blocks one of its nodes.
    pub blocked_by: Option<String>,
    /// Its open nodes (not finished, and not under a failed predecessor).
    pub nodes: Vec<NodeEstimate>,
}

impl JobEstimate {
    /// A job with no estimate and no nodes.
    pub fn new(job_id: impl Into<String>, class: QueueClass) -> Self {
        Self {
            job_id: job_id.into(),
            class,
            finish_unix_ms: None,
            finish_p80_unix_ms: None,
            is_lower_bound: false,
            blocked_by: None,
            nodes: Vec::new(),
        }
    }
}

/// When one node is estimated to start and finish.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeEstimate {
    /// Plan node index.
    pub idx: u32,
    /// Its workload: its label, else its stage name.
    pub workload: String,
    /// Past runs of its workload on record.
    pub samples: u32,
    /// Its duration estimate. A blocked node with history shows
    /// [`Estimate::Blocked`]; one without keeps [`Estimate::NoHistory`].
    pub estimate: Estimate,
    /// When it starts, or started (unix ms).
    pub start_unix_ms: Option<u64>,
    /// When it finishes with median durations (unix ms).
    pub finish_unix_ms: Option<u64>,
    /// When it finishes with 80th-percentile durations (unix ms).
    pub finish_p80_unix_ms: Option<u64>,
    /// Its times leave out nodes without history (itself included).
    pub lower_bound: bool,
    /// The ambient or pause rule that blocks it, its own or a
    /// predecessor's; for a ticket that can never start because a blocked
    /// node keeps what it needs, the hold that keeps it waiting.
    pub blocked_by: Option<String>,
    /// Why the host refuses it: its needs can never fit.
    pub refused: Option<String>,
    /// Where its duration estimate came from, when it was estimated for
    /// one node (`blut queue estimate --node`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<EstimateBasis>,
}

impl NodeEstimate {
    /// Node `idx` of `workload` with this duration estimate and no times.
    pub fn new(idx: u32, workload: impl Into<String>, estimate: Estimate) -> Self {
        Self {
            idx,
            workload: workload.into(),
            samples: samples_of(&estimate),
            estimate,
            start_unix_ms: None,
            finish_unix_ms: None,
            finish_p80_unix_ms: None,
            lower_bound: false,
            blocked_by: None,
            refused: None,
            basis: None,
        }
    }
}

fn samples_of(estimate: &Estimate) -> u32 {
    match estimate {
        Estimate::NoHistory { samples, .. } | Estimate::Known { samples, .. } => *samples,
        _ => 0,
    }
}

// ── the queue view ──────────────────────────────────────────────────────

/// Fill the snapshot's finish estimates from `estimate`: each estimated
/// job's finish and lower-bound flag, and [`Estimate::Blocked`] in place of
/// a known duration for a blocked node. A node without history keeps its
/// [`Estimate::NoHistory`].
fn apply(snap: &mut QueueSnapshot, estimate: &QueueEstimate) {
    for job in &mut snap.jobs {
        let Some(je) = estimate.jobs.iter().find(|j| j.job_id == job.job_id) else {
            continue;
        };
        job.estimate_finish_unix_ms = je.finish_unix_ms;
        job.estimate_is_lower_bound = je.is_lower_bound;
        for node in &mut job.nodes {
            let Some(ne) = je.nodes.iter().find(|n| n.idx == node.idx) else {
                continue;
            };
            if let Some(rule) = &ne.blocked_by
                && matches!(node.estimate, Estimate::Known { .. })
            {
                node.estimate = Estimate::blocked(rule.clone());
            }
        }
    }
}

/// Fill `snap` from a simulation of every live job at `now_ms` (whichever
/// jobs the snapshot shows) with durations from `history`, so `blut queue
/// status` and `blut queue estimate` agree. Best effort: on an error it logs
/// and leaves the snapshot as it is.
pub(crate) fn fill_snapshot(snap: &mut QueueSnapshot, history: &dyn HistorySource, now_ms: u64) {
    match AdmissionState::read(now_ms) {
        Ok(state) => apply(snap, &estimate_queue(state, history, now_ms)),
        Err(e) => tracing::warn!("queue estimate: {e}"),
    }
}

#[cfg(test)]
mod tests;
