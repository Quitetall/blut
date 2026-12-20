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

use blut_types::admission::{HoldKind, HoldReason, NodeResources, QueueClass, ResourceNeeds};
use blut_types::history::{DurationSample, EstimateBasis};
use blut_types::queue::{Estimate, QueueEntry, QueueEntryState, QueueSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::fair_share::FairUsage;
use super::history::{self, EstimateKey};
use super::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};
use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::CapacityConfig;
use crate::error::{Result, TrainError};
use crate::framework::graph::{self, NodeObservation, NodeStatus, PlanGraph};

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
/// that node. It remembers where each estimate came from, for
/// [`NodeDiskHistory::annotate`].
#[derive(Debug)]
pub struct NodeDiskHistory {
    node: String,
    ctx: history::NodeContext,
    bases: std::sync::Mutex<BTreeMap<(Option<String>, String), EstimateBasis>>,
}

impl NodeDiskHistory {
    /// Estimates for `node`, with this machine and the speeds in `ctx`.
    pub fn new(node: impl Into<String>, ctx: history::NodeContext) -> Self {
        Self {
            node: node.into(),
            ctx,
            bases: std::sync::Mutex::new(BTreeMap::new()),
        }
    }

    /// The node estimated for.
    pub fn node(&self) -> &str {
        &self.node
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
        let key = key.clone().with_node(self.node.clone());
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
    /// [`HoldKind::Ambient`] or [`HoldKind::Paused`] keeps it from starting;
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
    /// `[queue.capacity]` overrides, else the host's probe, plus pool slots.
    Host {
        over: CapacityConfig,
        pools: Vec<(String, u32)>,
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
            CapacitySource::Host { over, pools } => {
                let probe_free = over.ram_bytes.is_some() && over.gpu.is_some();
                (needed || probe_free).then(|| host_capacity(over, pools))
            }
        }
    }
}

/// The capacity the ledger checks: `[queue.capacity]` overrides, else the
/// available parallelism and the probed RAM and GPUs, plus every pool's
/// slots. It follows the ledger's own probe (`ledger::HostCapacity`).
fn host_capacity(over: &CapacityConfig, pools: &[(String, u32)]) -> ResourceNeeds {
    let snapshot = (over.ram_bytes.is_none() || over.gpu.is_none())
        .then(super::probe::ResourceSnapshot::probe);
    let cpu_millis = over.cpu_millis.unwrap_or_else(|| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        u32::try_from(cores.saturating_mul(1000)).unwrap_or(u32::MAX)
    });
    let ram_bytes = over.ram_bytes.unwrap_or_else(|| {
        snapshot
            .as_ref()
            .map_or(0, |s| (s.mem_total_gb * (1u64 << 30) as f64) as u64)
    });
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
    /// policy (ageing every 300 s, backfill on, cpu and ram not gated) and
    /// no jobs.
    pub fn new() -> Self {
        Self {
            capacity: CapacitySource::Unlimited,
            outside: Vec::new(),
            // The policy of an empty `[queue]` table.
            policy: Policy {
                gates: super::queue_policy::Gates::OFF,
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

// ── reading jobs and the ledger ─────────────────────────────────────────

/// A node's entry in the ledger.
#[derive(Debug, Clone)]
enum LedgerNode {
    Waiting {
        enqueued_ms: u64,
        holds: Vec<HoldReason>,
        needs: Option<ResourceNeeds>,
    },
    Leased {
        admitted_ms: Option<u64>,
        needs: Option<ResourceNeeds>,
    },
}

impl LedgerNode {
    fn of_entry(entry: &QueueEntry) -> Option<((String, u32), Self)> {
        let node = match entry.state {
            QueueEntryState::Waiting => LedgerNode::Waiting {
                enqueued_ms: entry.enqueued_unix_ms,
                holds: entry.holds.clone(),
                needs: Some(entry.needs.clone()),
            },
            QueueEntryState::Leased => LedgerNode::Leased {
                admitted_ms: None,
                needs: Some(entry.needs.clone()),
            },
            _ => return None,
        };
        Some(((entry.job_id.clone(), entry.node_idx), node))
    }

    fn needs(&self) -> Option<&ResourceNeeds> {
        match self {
            LedgerNode::Waiting { needs, .. } | LedgerNode::Leased { needs, .. } => needs.as_ref(),
        }
    }
}

/// What the host granted, as needs (a grant names devices, not their VRAM).
fn grant_needs(grant: &NodeResources) -> ResourceNeeds {
    let devices = u32::try_from(grant.gpu_devices.len()).unwrap_or(u32::MAX);
    let mut needs = ResourceNeeds::new()
        .with_cpu_millis(grant.cpu_millis)
        .with_ram_bytes(grant.ram_bytes)
        .with_gpu(devices, 0);
    for (pool, slots) in &grant.pools {
        needs = needs.with_pool(pool.clone(), *slots);
    }
    needs
}

/// The ledger entries `events.jsonl` records as live at `at_ms`.
fn replay_ledger(dir: &Path, at_ms: u64) -> Result<BTreeMap<(String, u32), LedgerNode>> {
    let mut out: BTreeMap<(String, u32), LedgerNode> = BTreeMap::new();
    for name in ["events.jsonl.1", "events.jsonl"] {
        let path = dir.join(name);
        let body = match std::fs::read_to_string(&path) {
            Ok(body) => body,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => return Err(TrainError::Io { path, source }),
        };
        for line in body.lines() {
            let Ok(event) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let at = event.get("at_ms").and_then(Value::as_u64);
            let job = event.get("job_id").and_then(Value::as_str);
            let node = event
                .get("node_idx")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok());
            let (Some(at), Some(job), Some(node)) = (at, job, node) else {
                continue;
            };
            if at > at_ms {
                continue;
            }
            let key = (job.to_string(), node);
            match event.get("event").and_then(Value::as_str) {
                Some("hold") => {
                    out.entry(key).or_insert(LedgerNode::Waiting {
                        enqueued_ms: at,
                        holds: Vec::new(),
                        needs: None,
                    });
                }
                Some("admit") => {
                    let needs = event
                        .get("grant")
                        .cloned()
                        .and_then(|g| serde_json::from_value::<NodeResources>(g).ok())
                        .map(|g| grant_needs(&g));
                    out.insert(
                        key,
                        LedgerNode::Leased {
                            admitted_ms: Some(at),
                            needs,
                        },
                    );
                }
                Some("release") => {
                    out.remove(&key);
                }
                _ => {}
            }
        }
    }
    Ok(out)
}

/// The write time (`at_ms`) of one status line.
fn line_at_ms(line: &str) -> Option<u64> {
    serde_json::from_str::<Value>(line)
        .ok()?
        .get("at_ms")
        .and_then(Value::as_u64)
}

/// The submission time encoded in a `YYYYMMDD-HHMMSS-NNNNNNNNN` job id
/// (unix ms).
fn submitted_from_id(job_id: &str) -> Option<u64> {
    let secs = u64::try_from(crate::jobs::job_id_unix(job_id)?).ok()?;
    let millis = job_id
        .get(16..19)
        .and_then(|digits| digits.parse::<u64>().ok())
        .unwrap_or(0);
    Some(secs.saturating_mul(1000).saturating_add(millis))
}

/// The queue class `launch.json` records, read leniently.
fn launch_class(job_dir: &Path) -> Option<QueueClass> {
    #[derive(Deserialize)]
    struct Launch {
        #[serde(default)]
        class: Option<QueueClass>,
    }
    let body = std::fs::read(job_dir.join("launch.json")).ok()?;
    serde_json::from_slice::<Launch>(&body).ok()?.class
}

/// The ambient and pause holds among `holds`, one per rule.
fn external_holds<'a>(holds: impl IntoIterator<Item = &'a HoldReason>) -> Vec<HoldReason> {
    let mut out: Vec<HoldReason> = Vec::new();
    for hold in holds {
        if matches!(hold.kind, HoldKind::Ambient | HoldKind::Paused)
            && !out.iter().any(|h| h.rule == hold.rule)
        {
            out.push(hold.clone());
        }
    }
    out
}

/// Where a node stands, from its folded status, its ledger entry and
/// whether a pause record names it.
fn node_state(
    obs: &NodeObservation,
    entry: Option<&LedgerNode>,
    paused: bool,
    now_ms: u64,
) -> NodeState {
    let pause_hold = || HoldReason::new(PAUSED_RULE, HoldKind::Paused);
    let with_pause = |mut holds: Vec<HoldReason>| {
        if paused && !holds.iter().any(|h| h.kind == HoldKind::Paused) {
            holds.push(pause_hold());
        }
        holds
    };
    match obs.status {
        Some(NodeStatus::Done | NodeStatus::Skipped) => return NodeState::Finished,
        Some(
            NodeStatus::Failed
            | NodeStatus::Killed
            | NodeStatus::Pruned
            | NodeStatus::UpstreamFailed
            | NodeStatus::NotSelected,
        ) => return NodeState::Dead,
        Some(NodeStatus::Paused) => return NodeState::paused(PAUSED_RULE),
        _ => {}
    }
    let admitted = |ledger: Option<u64>| {
        obs.admit_at_ms
            .or(ledger)
            .or(obs.begin_at_ms)
            .unwrap_or(now_ms)
    };
    match entry {
        Some(LedgerNode::Leased { admitted_ms, .. }) => {
            return if paused {
                NodeState::paused(PAUSED_RULE)
            } else {
                NodeState::running(admitted(*admitted_ms))
            };
        }
        Some(LedgerNode::Waiting {
            enqueued_ms, holds, ..
        }) => {
            let holds = with_pause(external_holds(holds.iter().chain(&obs.holds)));
            return NodeState::waiting(*enqueued_ms, holds);
        }
        None => {}
    }
    match obs.status {
        Some(NodeStatus::Blocked) => NodeState::waiting(
            obs.begin_at_ms.unwrap_or(now_ms),
            with_pause(external_holds(&obs.holds)),
        ),
        Some(NodeStatus::Running) if paused => NodeState::paused(PAUSED_RULE),
        Some(NodeStatus::Running) => NodeState::running(admitted(None)),
        // Not started: it files a ticket when its predecessors finish, and a
        // pause record holds it then.
        _ if paused => NodeState::waiting(now_ms, vec![pause_hold()]),
        _ => NodeState::Pending,
    }
}

/// One job from its records. `None` when it has no `plan.json` (a training
/// job launched outside a plan has no nodes to estimate).
fn job_progress(
    job_id: &str,
    job_dir: &Path,
    lines: &[String],
    ledger: &BTreeMap<(String, u32), LedgerNode>,
    paused: &[u32],
    now_ms: u64,
) -> Option<JobProgress> {
    let plan = PlanGraph::read_from(job_dir)?;
    let mut job = JobProgress::new(job_id, launch_class(job_dir).unwrap_or_default());
    job.repo = crate::jobs::read_provenance_at(job_dir)
        .ok()
        .flatten()
        .and_then(|p| p.repo);
    let observed = graph::fold_job(&plan, lines);
    let mut preds: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let relations = plan
        .edges
        .iter()
        .map(|e| (e.from, e.to))
        .chain(plan.condition_gates.iter().map(|g| (g.condition, g.target)));
    for (from, to) in relations {
        if let Ok(from) = u32::try_from(from) {
            preds.entry(to).or_default().push(from);
        }
    }
    for node in &plan.nodes {
        let (Some(obs), Ok(idx)) = (observed.get(node.idx), u32::try_from(node.idx)) else {
            continue;
        };
        let entry = ledger.get(&(job_id.to_string(), idx));
        let needs = entry
            .and_then(LedgerNode::needs)
            .or(node.needs.as_ref())
            .cloned()
            .unwrap_or_default();
        let workload = node
            .label
            .clone()
            .unwrap_or_else(|| node.stage_name.clone());
        let mut node_preds = preds.remove(&node.idx).unwrap_or_default();
        node_preds.sort_unstable();
        node_preds.dedup();
        job.nodes.push(
            NodeProgress::new(
                idx,
                workload,
                node_state(obs, entry, paused.contains(&idx), now_ms),
            )
            .with_needs(needs)
            .with_preds(node_preds),
        );
    }
    Some(job)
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

// ── the simulation ──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Phase {
    /// Finished before the simulation began.
    Done,
    /// Never runs.
    Dead,
    /// Waits for its predecessors.
    Pending,
    /// A ticket; `held` keeps its place and reserves nothing.
    Ticket { enqueued: u64, held: bool },
    /// Holds its needs until `finish`; `None` never finishes (paused).
    Running { finish: Option<u64> },
    /// Finished in the simulation.
    Finished,
    /// Refused by the host.
    Refused,
}

#[derive(Debug, Clone)]
struct SimNode {
    /// `<job>-<node>`, the tail of its ticket id.
    tag: String,
    class: QueueClass,
    needs: ResourceNeeds,
    preds: Vec<usize>,
    /// `None` without history: it takes no time.
    duration: Option<u64>,
    phase: Phase,
    start: Option<u64>,
    finish: Option<u64>,
    lower_bound: bool,
    blocked_by: Option<String>,
    refused: Option<String>,
}

impl SimNode {
    fn admit(&mut self, t: u64) {
        self.start = Some(t);
        if self.duration.is_none() {
            self.lower_bound = true;
        }
        self.phase = Phase::Running {
            finish: Some(t.saturating_add(self.duration.unwrap_or(0))),
        };
    }

    /// Its lease as the policy sees it: its needs and class.
    fn lease(&self) -> LeaseView {
        LeaseView {
            class: Some(self.class),
            ..LeaseView::of_needs(self.needs.clone())
        }
    }

    /// Its ticket as the policy sees it, with the ledger's id form.
    fn waiting(&self) -> Option<Waiting> {
        let Phase::Ticket { enqueued, held } = self.phase else {
            return None;
        };
        Some(
            Waiting::new(
                format!("{enqueued:013}-{}", self.tag),
                self.class,
                self.needs.clone(),
                enqueued,
            )
            .with_held(held),
        )
    }
}

/// The simulation's nodes, all jobs flattened, with the durations `pick`
/// takes from each node's estimate.
fn sim_nodes(
    state: &AdmissionState,
    estimates: &[Vec<Estimate>],
    pick: fn(&Estimate) -> Option<u64>,
    now_ms: u64,
) -> Vec<SimNode> {
    let mut out = Vec::new();
    for (job, job_estimates) in state.jobs.iter().zip(estimates) {
        let base = out.len();
        let position: BTreeMap<u32, usize> = job
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.idx, base + i))
            .collect();
        for (node, estimate) in job.nodes.iter().zip(job_estimates) {
            let duration = pick(estimate);
            let mut sim = SimNode {
                tag: format!("{}-{}", job.job_id, node.idx),
                class: job.class,
                needs: node.needs.clone(),
                preds: node
                    .preds
                    .iter()
                    .filter_map(|p| position.get(p).copied())
                    .collect(),
                duration,
                phase: Phase::Pending,
                start: None,
                finish: None,
                lower_bound: false,
                blocked_by: None,
                refused: None,
            };
            sim.phase = match &node.state {
                NodeState::Finished => Phase::Done,
                NodeState::Dead => Phase::Dead,
                NodeState::Pending => Phase::Pending,
                NodeState::Waiting {
                    since_unix_ms,
                    holds,
                } => {
                    sim.blocked_by = external_holds(holds).first().map(|h| h.rule.clone());
                    Phase::Ticket {
                        enqueued: *since_unix_ms,
                        held: sim.blocked_by.is_some(),
                    }
                }
                NodeState::Running { admitted_unix_ms } => {
                    let end = admitted_unix_ms.saturating_add(duration.unwrap_or(0));
                    sim.start = Some(*admitted_unix_ms);
                    // Past its estimate it is taken to finish now; it may run on.
                    sim.lower_bound = duration.is_none() || end < now_ms;
                    Phase::Running {
                        finish: Some(end.max(now_ms)),
                    }
                }
                NodeState::Paused { rule } => {
                    sim.blocked_by = Some(rule.clone());
                    Phase::Running { finish: None }
                }
            };
            out.push(sim);
        }
    }
    out
}

/// Finish every running node due by `t`. A finished node whose time is a
/// lower bound may in fact still run: its needs join `phantoms`.
fn finish_due(nodes: &mut [SimNode], t: u64, phantoms: &mut Vec<LeaseView>) -> bool {
    let mut changed = false;
    for node in nodes.iter_mut() {
        if let Phase::Running { finish: Some(f) } = node.phase
            && f <= t
        {
            node.phase = Phase::Finished;
            node.finish = Some(f);
            if node.lower_bound {
                phantoms.push(node.lease());
            }
            changed = true;
        }
    }
    changed
}

/// File a ticket at `t` for every pending node whose predecessors have all
/// finished; a node under one that never runs never runs either.
fn file_ready(nodes: &mut [SimNode], t: u64) -> bool {
    let mut changed = false;
    for i in 0..nodes.len() {
        if nodes[i].phase != Phase::Pending {
            continue;
        }
        let preds = nodes[i].preds.clone();
        if preds
            .iter()
            .any(|&p| matches!(nodes[p].phase, Phase::Dead | Phase::Refused))
        {
            nodes[i].phase = Phase::Dead;
            changed = true;
        } else if preds
            .iter()
            .all(|&p| matches!(nodes[p].phase, Phase::Done | Phase::Finished))
        {
            let lower = preds.iter().any(|&p| nodes[p].lower_bound);
            nodes[i].lower_bound |= lower;
            nodes[i].phase = Phase::Ticket {
                enqueued: t,
                held: false,
            };
            changed = true;
        }
    }
    changed
}

/// The lease of every running node, plus the use outside the ledger.
fn leases(nodes: &[SimNode], outside: &[ResourceNeeds]) -> Vec<LeaseView> {
    nodes
        .iter()
        .filter(|n| matches!(n.phase, Phase::Running { .. }))
        .map(SimNode::lease)
        .chain(outside.iter().cloned().map(LeaseView::of_needs))
        .collect()
}

/// Admit (or refuse) the first ticket in queue order the policy lets start
/// at `t`. With unlimited capacity every unheld ticket starts.
fn admit_one(
    nodes: &mut [SimNode],
    capacity: Option<&ResourceNeeds>,
    outside: &[ResourceNeeds],
    phantoms: &[LeaseView],
    policy: &Policy,
    t: u64,
) -> bool {
    let tickets: Vec<(usize, Waiting)> = nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.waiting().map(|w| (i, w)))
        .collect();
    let Some(capacity) = capacity else {
        let mut changed = false;
        for (i, ticket) in &tickets {
            if !ticket.held {
                nodes[*i].admit(t);
                changed = true;
            }
        }
        return changed;
    };
    let index: BTreeMap<&str, usize> = tickets.iter().map(|(i, w)| (w.id.as_str(), *i)).collect();
    let waiting: Vec<Waiting> = tickets.iter().map(|(_, w)| w.clone()).collect();
    let leases = leases(nodes, outside);
    let no_fair = FairUsage::default();
    let ctx = OrderCtx {
        capacity,
        leases: &leases,
        waiting: &waiting,
        fair: &no_fair,
        now_ms: t,
    };
    for candidate in queue_policy::queue_order(&ctx, policy) {
        if candidate.held {
            continue;
        }
        let Some(&i) = index.get(candidate.id.as_str()) else {
            continue;
        };
        match queue_policy::decide(&ctx, candidate, policy) {
            Decision::Admit { .. } => {
                // Had the nodes that may still run held on, would it start?
                if !phantoms.is_empty() {
                    let mut held_on = leases.clone();
                    held_on.extend(phantoms.iter().cloned());
                    let held_ctx = OrderCtx {
                        leases: &held_on,
                        ..ctx
                    };
                    let decision = queue_policy::decide(&held_ctx, candidate, policy);
                    if !matches!(decision, Decision::Admit { .. }) {
                        nodes[i].lower_bound = true;
                    }
                }
                nodes[i].admit(t);
                return true;
            }
            Decision::Refuse(message) => {
                nodes[i].phase = Phase::Refused;
                nodes[i].refused = Some(message);
                return true;
            }
            Decision::Hold(_) => {}
        }
    }
    false
}

/// The next time after `t` at which anything can change: a finish, or a
/// waiting ticket moving up a class rank.
fn next_event(nodes: &[SimNode], policy: &Policy, t: u64) -> Option<u64> {
    let mut next: Option<u64> = None;
    let mut consider = |at: u64| {
        if at > t {
            next = Some(next.map_or(at, |n| n.min(at)));
        }
    };
    for node in nodes {
        match node.phase {
            Phase::Running { finish: Some(f) } => consider(f),
            Phase::Ticket {
                enqueued,
                held: false,
            } if policy.age_step_ms > 0 => {
                let step = policy.age_step_ms;
                let k = t.saturating_sub(enqueued) / step + 1;
                if k <= u64::from(node.class.rank()) {
                    consider(enqueued.saturating_add(k.saturating_mul(step)));
                }
            }
            _ => {}
        }
    }
    next
}

/// Run the queue forward from `now_ms` until nothing more can start, then
/// name what blocks the nodes that never start.
fn simulate(
    nodes: &mut [SimNode],
    capacity: Option<&ResourceNeeds>,
    outside: &[ResourceNeeds],
    policy: &Policy,
    now_ms: u64,
) {
    let mut t = now_ms;
    let mut phantoms: Vec<LeaseView> = Vec::new();
    let mut capped = true;
    for _ in 0..MAX_EVENTS {
        loop {
            let finished = finish_due(nodes, t, &mut phantoms);
            let filed = file_ready(nodes, t);
            let admitted = admit_one(nodes, capacity, outside, &phantoms, policy, t);
            if !(finished || filed || admitted) {
                break;
            }
        }
        match next_event(nodes, policy, t) {
            Some(next) => t = next,
            None => {
                capped = false;
                break;
            }
        }
    }
    if capped {
        tracing::warn!("queue estimate: stopped after {MAX_EVENTS} events");
        return;
    }
    // A ticket still waiting waits on what never finishes (a paused node,
    // use outside the ledger): name the hold.
    if let Some(capacity) = capacity {
        let waiting: Vec<Waiting> = nodes.iter().filter_map(SimNode::waiting).collect();
        let leases = leases(nodes, outside);
        let no_fair = FairUsage::default();
        let ctx = OrderCtx {
            capacity,
            leases: &leases,
            waiting: &waiting,
            fair: &no_fair,
            now_ms: t,
        };
        for node in nodes.iter_mut() {
            let Some(ticket) = node.waiting() else {
                continue;
            };
            if ticket.held {
                continue;
            }
            if let Decision::Hold(holds) = queue_policy::decide(&ctx, &ticket, policy) {
                node.blocked_by = holds.first().map(|h| h.rule.clone());
            }
        }
    }
    // A pending node under a blocked one is blocked by the same rule.
    loop {
        let mut changed = false;
        for i in 0..nodes.len() {
            if nodes[i].phase != Phase::Pending || nodes[i].blocked_by.is_some() {
                continue;
            }
            let inherited = nodes[i]
                .preds
                .iter()
                .find_map(|&p| nodes[p].blocked_by.clone());
            if inherited.is_some() {
                nodes[i].blocked_by = inherited;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn median_ms(estimate: &Estimate) -> Option<u64> {
    match estimate {
        Estimate::Known { median_ms, .. } => Some(*median_ms),
        _ => None,
    }
}

fn p80_ms(estimate: &Estimate) -> Option<u64> {
    match estimate {
        Estimate::Known { p80_ms, .. } => Some(*p80_ms),
        _ => None,
    }
}

/// Estimate when every job of `state` finishes, simulating the host queue
/// from `now_ms` with durations from `history` (see the module docs).
pub fn estimate_queue(
    state: AdmissionState,
    history: &dyn HistorySource,
    now_ms: u64,
) -> QueueEstimate {
    let estimates: Vec<Vec<Estimate>> = state
        .jobs
        .iter()
        .map(|job| {
            job.nodes
                .iter()
                .map(|n| history.estimate(&EstimateKey::new(job.repo.clone(), n.workload.clone())))
                .collect()
        })
        .collect();
    let any_known = state.jobs.iter().zip(&estimates).any(|(job, est)| {
        job.nodes
            .iter()
            .zip(est)
            .any(|(n, e)| n.state.is_open() && matches!(e, Estimate::Known { .. }))
    });
    let capacity = state.capacity.resolve(any_known);
    let mut point = sim_nodes(&state, &estimates, median_ms, now_ms);
    simulate(
        &mut point,
        capacity.as_ref(),
        &state.outside,
        &state.policy,
        now_ms,
    );
    let mut upper = sim_nodes(&state, &estimates, p80_ms, now_ms);
    simulate(
        &mut upper,
        capacity.as_ref(),
        &state.outside,
        &state.policy,
        now_ms,
    );

    let mut out = QueueEstimate::new(now_ms);
    let mut g = 0;
    for (job, job_estimates) in state.jobs.iter().zip(estimates) {
        let mut je = JobEstimate::new(job.job_id.clone(), job.class);
        let mut known_open = false;
        for (node, history_estimate) in job.nodes.iter().zip(job_estimates) {
            let (p, u) = (&point[g], &upper[g]);
            g += 1;
            if matches!(p.phase, Phase::Done | Phase::Dead) {
                continue;
            }
            known_open |= matches!(history_estimate, Estimate::Known { .. });
            let mut ne = NodeEstimate::new(node.idx, node.workload.clone(), history_estimate);
            if let Some(rule) = &p.blocked_by
                && matches!(ne.estimate, Estimate::Known { .. })
            {
                ne.estimate = Estimate::blocked(rule.clone());
            }
            ne.start_unix_ms = p.start;
            ne.finish_unix_ms = p.finish;
            ne.finish_p80_unix_ms = u.finish;
            ne.lower_bound = p.lower_bound && p.finish.is_some();
            ne.blocked_by = p.blocked_by.clone();
            ne.refused = p.refused.clone();
            je.nodes.push(ne);
        }
        je.blocked_by = je.nodes.iter().find_map(|n| n.blocked_by.clone());
        let placed = !je.nodes.is_empty()
            && je
                .nodes
                .iter()
                .all(|n| n.finish_unix_ms.is_some() && n.finish_p80_unix_ms.is_some());
        if known_open && placed {
            je.finish_unix_ms = je.nodes.iter().filter_map(|n| n.finish_unix_ms).max();
            je.finish_p80_unix_ms = je.nodes.iter().filter_map(|n| n.finish_p80_unix_ms).max();
            je.is_lower_bound = je.nodes.iter().any(|n| n.lower_bound);
        }
        out.jobs.push(je);
    }
    out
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
mod tests {
    use super::*;
    use blut_types::history::SampleOutcome;
    use blut_types::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode};

    /// [`AdmissionState::new`] with cpu and ram gated: these tests are about
    /// capacity holds, which are off by default since 2026-12-19.
    fn gated_state() -> AdmissionState {
        AdmissionState::new()
            .with_admission(crate::config::broker::policy::AdmissionConfig::gate_all())
    }

    const NOW: u64 = 1_000_000_000;
    const SEC: u64 = 1_000;

    /// For each `(workload, ms, n)`: `n` done samples `ms` long, the last
    /// one 25% longer when `n >= 4`, so the median is `ms`.
    fn history(entries: &[(&str, u64, usize)]) -> Vec<DurationSample> {
        let mut out = Vec::new();
        for (w, (workload, ms, n)) in entries.iter().enumerate() {
            for i in 0..*n {
                let long = i + 1 == *n && *n >= 4;
                let elapsed = if long { ms + ms / 4 } else { *ms };
                out.push(
                    DurationSample::new(
                        format!("old-{w}-{i}"),
                        0,
                        "command",
                        SampleOutcome::Done,
                        elapsed,
                        1 + i as u64,
                    )
                    .with_label(*workload),
                );
            }
        }
        out
    }

    fn capacity(cpu: u32, slots: u32) -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(cpu * 1000)
            .with_ram_bytes(64 << 30)
            .with_gpu(0, 0)
            .with_pool("p", slots)
    }

    fn pool(slots: u32) -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(1000)
            .with_pool("p", slots)
    }

    fn cpu(cores: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(cores * 1000)
    }

    fn one(job: &str, class: QueueClass, node: NodeProgress) -> JobProgress {
        JobProgress::new(job, class).with_node(node)
    }

    fn node<'a>(est: &'a QueueEstimate, job: &str, idx: u32) -> &'a NodeEstimate {
        est.jobs
            .iter()
            .find(|j| j.job_id == job)
            .and_then(|j| j.nodes.iter().find(|n| n.idx == idx))
            .unwrap_or_else(|| panic!("{job}/{idx} is estimated"))
    }

    fn job<'a>(est: &'a QueueEstimate, id: &str) -> &'a JobEstimate {
        est.jobs
            .iter()
            .find(|j| j.job_id == id)
            .unwrap_or_else(|| panic!("{id} is estimated"))
    }

    fn ambient(rule: &str) -> HoldReason {
        HoldReason::new(rule, HoldKind::Ambient)
    }

    /// A lease on the one pool slot for 100 s, an interactive pool ticket
    /// at the head of the queue and a small batch CPU ticket behind it.
    fn head_and_small(backfill: bool) -> QueueEstimate {
        let samples = history(&[
            ("lease", 100 * SEC, 3),
            ("head", 50 * SEC, 3),
            ("small", 10 * SEC, 3),
        ]);
        let state = gated_state()
            .with_capacity(capacity(8, 1))
            .with_backfill(backfill)
            .with_job(one(
                "a",
                QueueClass::Batch,
                NodeProgress::new(0, "lease", NodeState::running(NOW)).with_needs(pool(1)),
            ))
            .with_job(one(
                "b",
                QueueClass::Interactive,
                NodeProgress::new(0, "head", NodeState::waiting(NOW - 20 * SEC, vec![]))
                    .with_needs(pool(1)),
            ))
            .with_job(one(
                "c",
                QueueClass::Batch,
                NodeProgress::new(0, "small", NodeState::waiting(NOW - 10 * SEC, vec![]))
                    .with_needs(cpu(1)),
            ));
        estimate_queue(state, &samples, NOW)
    }

    #[test]
    fn backfill_starts_a_small_ticket_behind_a_pool_held_head_now() {
        let on = head_and_small(true);
        assert_eq!(node(&on, "b", 0).start_unix_ms, Some(NOW + 100 * SEC));
        assert_eq!(node(&on, "b", 0).finish_unix_ms, Some(NOW + 150 * SEC));
        assert_eq!(node(&on, "c", 0).start_unix_ms, Some(NOW), "backfilled");
        assert_eq!(node(&on, "c", 0).finish_unix_ms, Some(NOW + 10 * SEC));

        let off = head_and_small(false);
        assert_eq!(
            node(&off, "c", 0).start_unix_ms,
            Some(NOW + 100 * SEC),
            "without backfill it waits until the head is admitted"
        );
        for est in [&on, &off] {
            assert!(est.jobs.iter().all(|j| !j.is_lower_bound));
            assert_eq!(job(est, "a").finish_unix_ms, Some(NOW + 100 * SEC));
        }
    }

    /// The one pool slot is busy for 100 s; an old batch ticket and a new
    /// interactive one wait for it.
    fn class_race(age_step_ms: u64) -> QueueEstimate {
        let samples = history(&[
            ("lease", 100 * SEC, 3),
            ("x", 10 * SEC, 3),
            ("y", 10 * SEC, 3),
        ]);
        let state = gated_state()
            .with_capacity(capacity(8, 1))
            .with_age_step_ms(age_step_ms)
            .with_job(one(
                "lease",
                QueueClass::Batch,
                NodeProgress::new(0, "lease", NodeState::running(NOW)).with_needs(pool(1)),
            ))
            .with_job(one(
                "x",
                QueueClass::Batch,
                NodeProgress::new(0, "x", NodeState::waiting(NOW - 500 * SEC, vec![]))
                    .with_needs(pool(1)),
            ))
            .with_job(one(
                "y",
                QueueClass::Interactive,
                NodeProgress::new(0, "y", NodeState::waiting(NOW, vec![])).with_needs(pool(1)),
            ));
        estimate_queue(state, &samples, NOW)
    }

    #[test]
    fn class_order_puts_interactive_first_and_ageing_lifts_an_old_batch_ticket() {
        let no_ageing = class_race(0);
        assert_eq!(
            node(&no_ageing, "y", 0).start_unix_ms,
            Some(NOW + 100 * SEC)
        );
        assert_eq!(
            node(&no_ageing, "x", 0).start_unix_ms,
            Some(NOW + 110 * SEC)
        );
        // 600 s waited at 200 s a step: up to rank 0, level with the
        // interactive ticket and filed earlier, so first.
        let ageing = class_race(200 * SEC);
        assert_eq!(node(&ageing, "x", 0).start_unix_ms, Some(NOW + 100 * SEC));
        assert_eq!(node(&ageing, "y", 0).start_unix_ms, Some(NOW + 110 * SEC));
    }

    #[test]
    fn an_ageing_step_alone_can_start_a_ticket() {
        // Four cores, two leased for 1000 s. The interactive x (three
        // cores) cannot start, and backfill keeps the batch y (two cores)
        // behind x's reservation. At 100 s a step, y (filed 1 s before x)
        // reaches rank 0 at NOW + 199 s, is then ahead of x, and starts.
        let samples = history(&[
            ("lease", 1_000 * SEC, 3),
            ("x", 10 * SEC, 3),
            ("y", 10 * SEC, 3),
        ]);
        let state = gated_state()
            .with_capacity(capacity(4, 2))
            .with_age_step_ms(100 * SEC)
            .with_job(one(
                "lease",
                QueueClass::Batch,
                NodeProgress::new(0, "lease", NodeState::running(NOW)).with_needs(cpu(2)),
            ))
            .with_job(one(
                "x",
                QueueClass::Interactive,
                NodeProgress::new(0, "x", NodeState::waiting(NOW, vec![])).with_needs(cpu(3)),
            ))
            .with_job(one(
                "y",
                QueueClass::Batch,
                NodeProgress::new(0, "y", NodeState::waiting(NOW - SEC, vec![])).with_needs(cpu(2)),
            ));
        let est = estimate_queue(state, &samples, NOW);
        assert_eq!(node(&est, "y", 0).start_unix_ms, Some(NOW + 199 * SEC));
        assert_eq!(node(&est, "x", 0).start_unix_ms, Some(NOW + 1_000 * SEC));
    }

    #[test]
    fn an_ambient_hold_blocks_the_node_and_its_dependants() {
        let samples = history(&[("suite", 60 * SEC, 4), ("report", 5 * SEC, 3)]);
        let held = JobProgress::new("ci", QueueClass::Ci)
            .with_node(NodeProgress::new(
                0,
                "suite",
                NodeState::waiting(NOW - 30 * SEC, vec![ambient("load-high")]),
            ))
            .with_node(NodeProgress::new(1, "report", NodeState::Pending).with_preds(vec![0]))
            .with_node(NodeProgress::new(2, "unknown", NodeState::Pending).with_preds(vec![1]));
        let state = gated_state().with_capacity(capacity(8, 1)).with_job(held);
        let est = estimate_queue(state, &samples, NOW);
        for idx in [0, 1] {
            let n = node(&est, "ci", idx);
            assert_eq!(n.estimate, Estimate::blocked("load-high"), "{idx}");
            assert_eq!(n.blocked_by.as_deref(), Some("load-high"));
            assert_eq!((n.start_unix_ms, n.finish_unix_ms), (None, None));
            assert!(n.samples >= 3, "the count survives the block");
        }
        let unknown = node(&est, "ci", 2);
        assert_eq!(
            unknown.estimate,
            Estimate::no_history(0, 3),
            "no history stays no history while blocked"
        );
        assert_eq!(unknown.blocked_by.as_deref(), Some("load-high"));
        let j = job(&est, "ci");
        assert_eq!(j.finish_unix_ms, None);
        assert!(!j.is_lower_bound);
        assert_eq!(j.blocked_by.as_deref(), Some("load-high"));
    }

    #[test]
    fn a_paused_node_keeps_its_slot_and_blocks_its_dependants() {
        let samples = history(&[
            ("train", 100 * SEC, 3),
            ("eval", 10 * SEC, 3),
            ("other", 10 * SEC, 3),
        ]);
        let paused = JobProgress::new("p", QueueClass::Batch)
            .with_node(
                NodeProgress::new(0, "train", NodeState::paused("paused")).with_needs(pool(1)),
            )
            .with_node(NodeProgress::new(1, "eval", NodeState::Pending).with_preds(vec![0]));
        let waiting_on_slot = one(
            "w",
            QueueClass::Interactive,
            NodeProgress::new(0, "other", NodeState::waiting(NOW, vec![])).with_needs(pool(1)),
        );
        let held_before_start = one(
            "h",
            QueueClass::Batch,
            NodeProgress::new(
                0,
                "other",
                NodeState::waiting(NOW, vec![HoldReason::new("paused", HoldKind::Paused)]),
            ),
        );
        let state = gated_state()
            .with_capacity(capacity(8, 1))
            .with_job(paused)
            .with_job(waiting_on_slot)
            .with_job(held_before_start);
        let est = estimate_queue(state, &samples, NOW);
        for idx in [0, 1] {
            let n = node(&est, "p", idx);
            assert_eq!(n.estimate, Estimate::blocked("paused"), "{idx}");
            assert_eq!(n.finish_unix_ms, None);
        }
        assert_eq!(node(&est, "h", 0).estimate, Estimate::blocked("paused"));
        let w = node(&est, "w", 0);
        assert_eq!(w.start_unix_ms, None, "the paused node keeps the slot");
        assert_eq!(w.blocked_by.as_deref(), Some("pool.p"));
        assert_eq!(job(&est, "w").finish_unix_ms, None);
    }

    #[test]
    fn no_history_makes_times_a_lower_bound() {
        let samples = history(&[("build", 100 * SEC, 3), ("deploy", 20 * SEC, 3)]);
        let chain = JobProgress::new("j", QueueClass::Batch)
            .with_node(NodeProgress::new(
                0,
                "build",
                NodeState::running(NOW - 40 * SEC),
            ))
            .with_node(NodeProgress::new(1, "test", NodeState::Pending).with_preds(vec![0]))
            .with_node(NodeProgress::new(2, "deploy", NodeState::Pending).with_preds(vec![1]));
        // A node without history holds the one slot; the known ticket
        // behind it starts when that node is taken to end, which may be
        // later.
        let unknown_lease = one(
            "u",
            QueueClass::Batch,
            NodeProgress::new(0, "mystery", NodeState::running(NOW)).with_needs(pool(1)),
        );
        let behind = one(
            "k",
            QueueClass::Batch,
            NodeProgress::new(0, "deploy", NodeState::waiting(NOW, vec![])).with_needs(pool(1)),
        );
        let state = gated_state()
            .with_capacity(capacity(8, 1))
            .with_job(chain)
            .with_job(unknown_lease)
            .with_job(behind);
        let est = estimate_queue(state, &samples, NOW);
        let build = node(&est, "j", 0);
        assert_eq!(build.finish_unix_ms, Some(NOW + 60 * SEC));
        assert!(!build.lower_bound);
        let test = node(&est, "j", 1);
        assert_eq!(test.estimate, Estimate::no_history(0, 3));
        assert_eq!(test.start_unix_ms, Some(NOW + 60 * SEC));
        assert!(test.lower_bound);
        let deploy = node(&est, "j", 2);
        assert_eq!(deploy.finish_unix_ms, Some(NOW + 80 * SEC));
        assert!(deploy.lower_bound, "after a node without history");
        let j = job(&est, "j");
        assert_eq!(j.finish_unix_ms, Some(NOW + 80 * SEC));
        assert!(j.is_lower_bound);

        let k = node(&est, "k", 0);
        assert_eq!(k.start_unix_ms, Some(NOW));
        assert!(k.lower_bound, "the unknown lease may still hold the slot");
        let u = job(&est, "u");
        assert_eq!(
            u.finish_unix_ms, None,
            "a job with no known open node gets no finish"
        );
        assert!(!u.is_lower_bound);
    }

    #[test]
    fn p80_finishes_are_never_before_median_ones() {
        let samples = history(&[("a", 100 * SEC, 5), ("b", 30 * SEC, 4), ("c", 70 * SEC, 6)]);
        let mut state = gated_state().with_capacity(capacity(8, 1));
        for (i, w) in ["a", "b", "c", "a", "b", "c"].iter().enumerate() {
            state = state.with_job(one(
                &format!("j{i}"),
                QueueClass::Batch,
                NodeProgress::new(0, *w, NodeState::waiting(NOW - 10 * SEC + i as u64, vec![]))
                    .with_needs(pool(1)),
            ));
        }
        let est = estimate_queue(state, &samples, NOW);
        let mut checked = 0;
        for j in &est.jobs {
            let (Some(median), Some(p80)) = (j.finish_unix_ms, j.finish_p80_unix_ms) else {
                panic!("{} has both finishes", j.job_id);
            };
            assert!(p80 >= median, "{}: {p80} < {median}", j.job_id);
            checked += 1;
        }
        assert_eq!(checked, 6);
        assert!(job(&est, "j5").finish_p80_unix_ms > job(&est, "j5").finish_unix_ms);
    }

    #[test]
    fn a_node_that_can_never_fit_is_refused_and_gets_no_time() {
        let samples = history(&[("huge", 10 * SEC, 3), ("after", 10 * SEC, 3)]);
        let refused = JobProgress::new("r", QueueClass::Batch)
            .with_node(
                NodeProgress::new(0, "huge", NodeState::waiting(NOW, vec![])).with_needs(cpu(100)),
            )
            .with_node(NodeProgress::new(1, "after", NodeState::Pending).with_preds(vec![0]));
        let state = gated_state()
            .with_capacity(capacity(8, 1))
            .with_job(refused);
        let est = estimate_queue(state, &samples, NOW);
        let j = job(&est, "r");
        assert_eq!(j.nodes.len(), 1, "a node under a refused one never runs");
        let huge = &j.nodes[0];
        assert!(
            huge.refused
                .as_deref()
                .is_some_and(|m| m.contains("can never fit")),
            "{huge:?}"
        );
        assert_eq!((huge.start_unix_ms, huge.finish_unix_ms), (None, None));
        assert_eq!(j.finish_unix_ms, None);
    }

    #[test]
    fn unlimited_capacity_simulates_only_the_dag() {
        let samples = history(&[("a", 10 * SEC, 3), ("b", 20 * SEC, 3)]);
        let mut state = gated_state();
        for i in 0..3 {
            state = state.with_job(
                JobProgress::new(format!("j{i}"), QueueClass::Batch)
                    .with_node(
                        NodeProgress::new(0, "a", NodeState::waiting(NOW, vec![]))
                            .with_needs(pool(1)),
                    )
                    .with_node(NodeProgress::new(1, "b", NodeState::Pending).with_preds(vec![0]))
                    .with_node(NodeProgress::new(2, "done", NodeState::Finished)),
            );
        }
        let est = estimate_queue(state, &samples, NOW);
        for j in &est.jobs {
            assert_eq!(j.nodes.len(), 2, "finished nodes are left out");
            assert_eq!(j.finish_unix_ms, Some(NOW + 30 * SEC), "{}", j.job_id);
        }
    }

    #[test]
    fn a_node_past_its_estimate_finishes_now_as_a_lower_bound() {
        let samples = history(&[("slow", 10 * SEC, 3)]);
        let state = gated_state().with_job(one(
            "s",
            QueueClass::Batch,
            NodeProgress::new(0, "slow", NodeState::running(NOW - 60 * SEC)),
        ));
        let est = estimate_queue(state, &samples, NOW);
        let n = node(&est, "s", 0);
        assert_eq!(n.start_unix_ms, Some(NOW - 60 * SEC));
        assert_eq!(n.finish_unix_ms, Some(NOW));
        assert!(n.lower_bound);
    }

    fn snapshot_job(id: &str, nodes: Vec<QueueNode>) -> QueueJob {
        let mut job = QueueJob::new(id, QueueClass::Batch, JobQueueState::Queued);
        job.nodes = nodes;
        job
    }

    #[test]
    fn the_snapshot_fill_sets_finishes_and_blocks_and_leaves_unknown_jobs_alone() {
        let samples = history(&[("suite", 60 * SEC, 3), ("build", 100 * SEC, 3)]);
        let state = gated_state()
            .with_job(one(
                "unknown",
                QueueClass::Batch,
                NodeProgress::new(
                    0,
                    "mystery",
                    NodeState::waiting(NOW, vec![ambient("load-high")]),
                ),
            ))
            .with_job(one(
                "held",
                QueueClass::Ci,
                NodeProgress::new(
                    0,
                    "suite",
                    NodeState::waiting(NOW, vec![ambient("load-high")]),
                ),
            ))
            .with_job(one(
                "known",
                QueueClass::Batch,
                NodeProgress::new(0, "build", NodeState::running(NOW)),
            ));
        let est = estimate_queue(state, &samples, NOW);

        let mut held_node = QueueNode::new(0, "command", NodeQueueState::Held);
        held_node.estimate = Estimate::known(3, 60 * SEC, 60 * SEC, None);
        let mut unknown_node = QueueNode::new(0, "command", NodeQueueState::Held);
        unknown_node.estimate = Estimate::no_history(0, 3);
        let mut running = QueueNode::new(0, "command", NodeQueueState::Running);
        running.estimate = Estimate::known(3, 100 * SEC, 100 * SEC, Some(100 * SEC));
        let mut snap = QueueSnapshot::empty("box", NOW)
            .with_job(snapshot_job("unknown", vec![unknown_node.clone()]))
            .with_job(snapshot_job("held", vec![held_node]))
            .with_job(snapshot_job("known", vec![running.clone()]))
            .with_job(snapshot_job("gone", vec![]));
        let before = snap.clone();
        apply(&mut snap, &est);

        assert_eq!(
            snap.jobs[0], before.jobs[0],
            "an all-no-history job is untouched"
        );
        assert_eq!(snap.jobs[0].nodes[0], unknown_node);
        assert_eq!(
            snap.jobs[1].nodes[0].estimate,
            Estimate::blocked("load-high")
        );
        assert_eq!(snap.jobs[1].estimate_finish_unix_ms, None);
        assert_eq!(snap.jobs[2].estimate_finish_unix_ms, Some(NOW + 100 * SEC));
        assert!(!snap.jobs[2].estimate_is_lower_bound);
        assert_eq!(snap.jobs[2].nodes[0], running, "a known estimate stays");
        assert_eq!(snap.jobs[3], before.jobs[3], "a job the estimate lacks");
    }

    #[test]
    fn node_states_come_from_the_status_fold_the_ledger_and_pause_records() {
        let obs = |status: Option<NodeStatus>| NodeObservation {
            status,
            begin_at_ms: Some(10),
            ..NodeObservation::default()
        };
        let at = |status: Option<NodeStatus>, entry: Option<&LedgerNode>, paused: bool| {
            node_state(&obs(status), entry, paused, NOW)
        };
        assert_eq!(at(Some(NodeStatus::Done), None, false), NodeState::Finished);
        assert_eq!(
            at(Some(NodeStatus::NotSelected), None, false),
            NodeState::Dead
        );
        assert_eq!(at(None, None, false), NodeState::Pending);
        assert_eq!(
            at(None, None, true),
            NodeState::waiting(NOW, vec![HoldReason::new("paused", HoldKind::Paused)])
        );
        assert_eq!(
            at(Some(NodeStatus::Running), None, false),
            NodeState::running(10)
        );
        let lease = LedgerNode::Leased {
            admitted_ms: Some(20),
            needs: None,
        };
        assert_eq!(
            at(Some(NodeStatus::Running), Some(&lease), false),
            NodeState::running(20)
        );
        assert_eq!(
            at(Some(NodeStatus::Paused), Some(&lease), false),
            NodeState::paused("paused")
        );
        let ticket = LedgerNode::Waiting {
            enqueued_ms: 15,
            holds: vec![
                HoldReason::new("queue.order", HoldKind::Queue),
                ambient("load-high"),
            ],
            needs: None,
        };
        assert_eq!(
            at(Some(NodeStatus::Blocked), Some(&ticket), false),
            NodeState::waiting(15, vec![ambient("load-high")]),
            "only ambient and pause holds stay"
        );
    }
}
