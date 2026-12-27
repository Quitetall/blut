// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue simulation (0.4 scheduling track, docs/HOST_SCHEDULING.md, section
//! S3-sim): replay a queue trace (`blut_types::trace::Trace`) under a policy
//! and measure the schedule (`blut queue simulate`, schema
//! `blut_types::trace::SIM_SCHEMA`).
//!
//! A discrete-event simulation of one host ledger:
//! - **events**: a job's arrival (its root nodes file tickets), a node's end
//!   (its lease is released through the ledger's own release hooks,
//!   `fair_share::on_release` and `backfill::on_release`, then its
//!   successors file), a capacity step of the trace's `capacity_profile`,
//!   an ageing step or starvation bound of a waiting ticket, and optional
//!   poll ticks every `poll_ms` while tickets wait;
//! - **decisions**: at each event time the waiting tickets are taken in
//!   queue order (`queue_policy::queue_order`) and each is put to the real
//!   `queue_policy::decide`, with an `OrderCtx` built from the simulated
//!   leases, tickets and fair-share usage, until a pass admits nothing. A
//!   ticket whose needs do not fit what the leases leave free is skipped
//!   without asking, since `decide` holds every such ticket;
//! - **memory** is admitted as the ledger admits it (docs/PARTICIPATION.md
//!   P14) from footprints alone: a node is billed its declared `ram=`, or
//!   `[queue.admission] default_ram` when it declares none, against the
//!   trace's capacity. A trace holds no reading of what was in use outside
//!   BLUT, so none is counted;
//! - **durations** come from the record; a cache hit costs nothing and
//!   files no ticket. A failed node stops its job (`fail_fast`: waiting
//!   tickets are withdrawn, running nodes cancelled) or only its
//!   dependants (`keep_going`);
//! - **estimates** the policy sees are `causal` (`history::estimate_from`
//!   over the trace's history seed and the samples of nodes the simulation
//!   has already ended), `oracle` (the recorded duration) or `none`. Each
//!   job's estimates and critical paths are frozen when it arrives, as the
//!   executor freezes them on its tickets (`broker::sched`);
//! - **supersede**: `supersede::victims` runs on each arrival over the live
//!   tickets and leases; `enforce` withdraws the victims' tickets and, with
//!   `cancel_running`, cancels their running nodes;
//! - **`--after`**: a ticket is held (an external hold) until every job it
//!   names has ended, and refused when one of them failed. A job the trace
//!   does not have ended before it.
//!
//! The run's figures (`blut_types::trace::SimRun`) end in a sha256 digest of
//! the schedule, so two policies, or two runs of one, compare exactly.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::path::Path;

use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::history::{DurationSample, SampleOutcome};
use blut_types::queue::{Estimate, QueueEntry, QueueEntryState};
use blut_types::trace::{
    DimUse, OnFailure, SimOps, SimRun, StarvationCheck, SupersedeUse, TimeStats, Trace,
    TraceOutcome, WaitGroup,
};
use sha2::{Digest, Sha256};

use super::fair_share;
use super::history::{self, EstimateKey};
use super::ledger::LeaseRelease;
use super::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};
use super::supersede;
use crate::config::broker::policy::{SupersedeConfig, SupersedeMode};
use crate::config::broker::pools::QueueConfig;

/// Which estimates the policy sees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Estimates {
    /// From the history: the seed and the nodes ended before the decision.
    #[default]
    Causal,
    /// The recorded durations.
    Oracle,
    /// None.
    None,
}

impl Estimates {
    /// The name `--estimates` takes.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Estimates::Causal => "causal",
            Estimates::Oracle => "oracle",
            Estimates::None => "none",
        }
    }
}

impl std::str::FromStr for Estimates {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "causal" => Ok(Estimates::Causal),
            "oracle" => Ok(Estimates::Oracle),
            "none" => Ok(Estimates::None),
            other => Err(format!(
                "unknown estimate source `{other}` (causal, oracle or none)"
            )),
        }
    }
}

/// How to replay a trace.
#[derive(Debug, Clone)]
pub(crate) struct SimOptions {
    /// The `[queue]` table to decide with.
    pub(crate) queue: QueueConfig,
    /// The estimates the policy sees.
    pub(crate) estimates: Estimates,
    /// Decide every this many ms while tickets wait, besides at every event;
    /// 0 decides only at events.
    pub(crate) poll_ms: u64,
}

/// One node's place in a simulated schedule.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Scheduled {
    pub(crate) job_id: String,
    pub(crate) idx: u32,
    /// When it filed its ticket.
    pub(crate) filed_ms: Option<u64>,
    /// When the host admitted it.
    pub(crate) admit_ms: Option<u64>,
    /// When it ended.
    pub(crate) end_ms: Option<u64>,
    /// How it ended (`done`, `failed`, `cached`, `withdrawn`, ...).
    pub(crate) outcome: &'static str,
}

/// A simulated schedule and its figures.
#[derive(Debug, Clone)]
pub(crate) struct SimOutcome {
    pub(crate) run: SimRun,
    pub(crate) schedule: Vec<Scheduled>,
}

/// Replay `trace` under `opts`. Only a `[queue]` table this build refuses
/// (`Policy::from_config`) or a scratch directory that cannot be made is an
/// error. The scratch directory holds what the release hooks write
/// (`fairshare.json`, `events.jsonl`) and goes when the replay ends.
pub(crate) fn simulate(trace: &Trace, opts: &SimOptions) -> anyhow::Result<SimOutcome> {
    let policy = Policy::from_config(&opts.queue).map_err(|e| anyhow::anyhow!("[queue]: {e}"))?;
    let scratch = tempfile::Builder::new()
        .prefix("blut-queue-sim-")
        .tempdir()
        .map_err(|e| anyhow::anyhow!("queue simulate: scratch directory: {e}"))?;
    let mut sim = Sim::new(trace, opts, policy, scratch.path());
    sim.run();
    let schedule = sim.schedule();
    let run = sim.report(&schedule);
    Ok(SimOutcome { run, schedule })
}

// ── the state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Waits for its predecessors (or its job's arrival).
    Pending,
    /// Holds a ticket.
    Waiting,
    /// Holds a lease.
    Running,
    /// Ran and succeeded.
    Done,
    /// Ran and failed.
    Failed,
    /// A cache hit.
    Cached,
    /// A node it depends on failed.
    UpstreamFailed,
    /// Its job stopped (failed fast or superseded) before it ran.
    Withdrawn,
    /// Refused: needs above the capacity, or a `--after` job failed.
    Refused,
    /// Cancelled while it ran.
    Cancelled,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Phase::Pending => "never_filed",
            Phase::Waiting => "never_admitted",
            Phase::Running => "running",
            Phase::Done => "done",
            Phase::Failed => "failed",
            Phase::Cached => "cached",
            Phase::UpstreamFailed => "upstream_failed",
            Phase::Withdrawn => "withdrawn",
            Phase::Refused => "refused",
            Phase::Cancelled => "cancelled",
        }
    }

    fn succeeded(self) -> bool {
        matches!(self, Phase::Done | Phase::Cached)
    }

    fn ended(self) -> bool {
        !matches!(self, Phase::Pending | Phase::Waiting | Phase::Running)
    }
}

#[derive(Debug, Clone)]
struct Node {
    job: usize,
    idx: u32,
    workload: String,
    needs: ResourceNeeds,
    preds: Vec<usize>,
    succs: Vec<usize>,
    duration_ms: u64,
    timeout_ms: Option<u64>,
    outcome: TraceOutcome,
    /// When the record admitted it.
    recorded_admit: Option<u64>,
    phase: Phase,
    filed: Option<u64>,
    admit: Option<u64>,
    end: Option<u64>,
    backfilled: bool,
    estimate: Option<Estimate>,
    cp_ms: Option<u64>,
    /// Its position in `Sim::waiting` while it waits.
    wpos: usize,
    /// Its position in `Sim::leases` while it runs.
    lpos: usize,
}

#[derive(Debug, Clone)]
struct Job {
    id: String,
    submit: u64,
    class: QueueClass,
    meta: blut_types::sched::TicketMeta,
    repo: Option<String>,
    on_failure: OnFailure,
    nodes: Vec<usize>,
    /// Nodes not ended yet.
    open: usize,
    /// Failed fast or superseded: nothing more files.
    stopped: bool,
    /// Some node failed, was refused, withdrawn or cancelled.
    failed: bool,
    /// The trace jobs its `--after` names.
    after: Vec<usize>,
}

/// A dimension the figures are kept in.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Dim {
    Cpu,
    Ram,
    Gpu,
    Pool(String),
}

impl Dim {
    fn get(&self, needs: &ResourceNeeds) -> u64 {
        match self {
            Dim::Cpu => u64::from(needs.cpu_millis),
            Dim::Ram => needs.ram_bytes,
            Dim::Gpu => u64::from(needs.gpu.count),
            Dim::Pool(name) => u64::from(needs.pools.get(name).copied().unwrap_or(0)),
        }
    }

    fn name(&self) -> String {
        match self {
            Dim::Cpu => "cpu".into(),
            Dim::Ram => "ram".into(),
            Dim::Gpu => "gpu".into(),
            Dim::Pool(name) => format!("pool.{name}"),
        }
    }

    /// Raw amount per reported unit (millicores per core, bytes per GiB).
    fn per_unit(&self) -> f64 {
        match self {
            Dim::Cpu => 1000.0,
            Dim::Ram => (1u64 << 30) as f64,
            Dim::Gpu | Dim::Pool(_) => 1.0,
        }
    }
}

/// Amount × ms accumulated per dimension.
#[derive(Debug, Clone, Copy, Default)]
struct DimTotals {
    used: u128,
    avail: u128,
    backlog_used: u128,
    backlog_avail: u128,
    stranded: u128,
}

struct Sim<'a> {
    policy: Policy,
    queue: &'a QueueConfig,
    supersede: &'a SupersedeConfig,
    estimates: Estimates,
    poll_ms: u64,
    dir: &'a Path,
    jobs: Vec<Job>,
    nodes: Vec<Node>,
    /// Waiting tickets, in no order, and the node of each.
    waiting: Vec<Waiting>,
    waiting_node: Vec<usize>,
    /// Live leases, and the node of each.
    leases: Vec<LeaseView>,
    lease_node: Vec<usize>,
    by_ticket: HashMap<String, usize>,
    /// Ends of running nodes: `(end, node)`.
    ends: BinaryHeap<Reverse<(u64, usize)>>,
    /// Times to decide again at: ageing steps, starvation bounds, polls.
    timers: BinaryHeap<Reverse<u64>>,
    /// The next job to arrive.
    next_job: usize,
    /// The capacity steps, sorted, and the next one to apply.
    steps: Vec<(u64, ResourceNeeds)>,
    next_step: usize,
    capacity: ResourceNeeds,
    /// History samples, sorted by their end.
    samples: Vec<DurationSample>,
    dims: Vec<Dim>,
    totals: Vec<DimTotals>,
    ops: SimOps,
    supersede_use: SupersedeUse,
    backfills: u64,
    leases_made: u64,
}

impl<'a> Sim<'a> {
    fn new(trace: &Trace, opts: &'a SimOptions, policy: Policy, dir: &'a Path) -> Self {
        let mut jobs = Vec::with_capacity(trace.jobs.len());
        let mut nodes = Vec::new();
        let ids: HashMap<&str, usize> = trace
            .jobs
            .iter()
            .enumerate()
            .map(|(i, j)| (j.job_id.as_str(), i))
            .collect();
        for (j, tj) in trace.jobs.iter().enumerate() {
            let base = nodes.len();
            let position: BTreeMap<u32, usize> = tj
                .nodes
                .iter()
                .enumerate()
                .map(|(i, n)| (n.idx, base + i))
                .collect();
            for tn in &tj.nodes {
                // Billed as the ledger bills it (P14): a node with no RAM
                // need gets `[queue.admission] default_ram`, at most the
                // host's RAM. A trace has no measured peaks, so its declared
                // need is the footprint.
                let mut needs = tn.needs.clone();
                needs.ram_bytes = super::mem_admit::billed_ram(
                    needs.ram_bytes,
                    None,
                    policy.default_ram(),
                    trace.header.capacity.ram_bytes,
                );
                nodes.push(Node {
                    job: j,
                    idx: tn.idx,
                    workload: tn.workload.clone(),
                    needs,
                    preds: tn
                        .preds
                        .iter()
                        .filter_map(|p| position.get(p).copied())
                        .collect(),
                    succs: Vec::new(),
                    duration_ms: tn.duration_ms,
                    timeout_ms: tn.timeout_ms,
                    outcome: tn.outcome,
                    recorded_admit: tn.admit_ms,
                    phase: Phase::Pending,
                    filed: None,
                    admit: None,
                    end: None,
                    backfilled: false,
                    estimate: None,
                    cp_ms: None,
                    wpos: usize::MAX,
                    lpos: usize::MAX,
                });
            }
            jobs.push(Job {
                id: tj.job_id.clone(),
                submit: tj.submit_ms,
                class: tj.class,
                meta: tj.meta.clone(),
                repo: tj.repo.clone(),
                on_failure: tj.on_failure,
                nodes: (base..nodes.len()).collect(),
                open: tj.nodes.len(),
                stopped: false,
                failed: false,
                after: tj
                    .meta
                    .after
                    .iter()
                    .filter_map(|id| ids.get(id.as_str()).copied())
                    .filter(|&a| a != j)
                    .collect(),
            });
        }
        for i in 0..nodes.len() {
            for p in nodes[i].preds.clone() {
                nodes[p].succs.push(i);
            }
        }
        let mut steps: Vec<(u64, ResourceNeeds)> = trace
            .header
            .capacity_profile
            .iter()
            .map(|s| (s.from_ms, s.capacity.clone()))
            .collect();
        steps.sort_by_key(|(at, _)| *at);
        let mut samples = trace.header.history_seed.clone();
        samples.sort_by_key(|s| s.finished_unix_ms);
        let mut pools: Vec<String> = std::iter::once(&trace.header.capacity)
            .chain(steps.iter().map(|(_, c)| c))
            .chain(nodes.iter().map(|n| &n.needs))
            .flat_map(|n| n.pools.keys().cloned())
            .collect();
        pools.sort();
        pools.dedup();
        let mut dims = vec![Dim::Cpu, Dim::Ram, Dim::Gpu];
        dims.extend(pools.into_iter().map(Dim::Pool));
        let totals = vec![DimTotals::default(); dims.len()];
        Self {
            policy,
            queue: &opts.queue,
            supersede: opts.queue.supersede(),
            estimates: opts.estimates,
            poll_ms: opts.poll_ms,
            dir,
            jobs,
            nodes,
            waiting: Vec::new(),
            waiting_node: Vec::new(),
            leases: Vec::new(),
            lease_node: Vec::new(),
            by_ticket: HashMap::new(),
            ends: BinaryHeap::new(),
            timers: BinaryHeap::new(),
            next_job: 0,
            steps,
            next_step: 0,
            capacity: trace.header.capacity.clone(),
            samples,
            dims,
            totals,
            ops: SimOps::default(),
            supersede_use: SupersedeUse::default(),
            backfills: 0,
            leases_made: 0,
        }
    }

    // ── the event loop ──────────────────────────────────────────────────

    fn run(&mut self) {
        let Some(mut t) = self.next_time() else {
            return;
        };
        loop {
            self.ops.events += 1;
            self.at(t);
            let Some(next) = self.next_time() else {
                break;
            };
            self.integrate(next.saturating_sub(t));
            t = next;
        }
    }

    /// Whether anything is left to happen.
    fn busy(&self) -> bool {
        self.next_job < self.jobs.len() || !self.waiting.is_empty() || !self.leases.is_empty()
    }

    /// The next event time: an arrival, an end, and while anything is left
    /// to happen, a capacity step; while tickets wait, a timer.
    fn next_time(&self) -> Option<u64> {
        let mut next: Option<u64> = None;
        let mut consider = |at: u64| next = Some(next.map_or(at, |n: u64| n.min(at)));
        if let Some(job) = self.jobs.get(self.next_job) {
            consider(job.submit);
        }
        if let Some(Reverse((end, _))) = self.ends.peek() {
            consider(*end);
        }
        if self.busy()
            && let Some((at, _)) = self.steps.get(self.next_step)
        {
            consider(*at);
        }
        if !self.waiting.is_empty()
            && let Some(Reverse(at)) = self.timers.peek()
        {
            consider(*at);
        }
        next
    }

    /// Everything that happens at `t`, then the decision pass.
    fn at(&mut self, t: u64) {
        while let Some((at, capacity)) = self.steps.get(self.next_step) {
            if *at > t {
                break;
            }
            self.capacity = capacity.clone();
            self.next_step += 1;
        }
        while let Some(&Reverse((end, node))) = self.ends.peek() {
            if end > t {
                break;
            }
            self.ends.pop();
            // A node cancelled before its end leaves a stale entry.
            if self.nodes[node].phase == Phase::Running && self.nodes[node].end == Some(end) {
                self.finish(node, end);
            }
        }
        while let Some(job) = self.jobs.get(self.next_job) {
            if job.submit > t {
                break;
            }
            let j = self.next_job;
            self.next_job += 1;
            self.arrive(j, t);
        }
        while let Some(&Reverse(at)) = self.timers.peek() {
            if at > t {
                break;
            }
            self.timers.pop();
        }
        self.pass(t);
        // Poll while tickets wait and something can still change; a ticket
        // left waiting with nothing running and nothing to come never starts.
        let pending = self.next_job < self.jobs.len()
            || !self.leases.is_empty()
            || self.next_step < self.steps.len();
        if self.poll_ms > 0 && !self.waiting.is_empty() && pending {
            let next = (t / self.poll_ms)
                .saturating_add(1)
                .saturating_mul(self.poll_ms);
            self.timers.push(Reverse(next));
        }
    }

    // ── arrivals and filing ─────────────────────────────────────────────

    fn arrive(&mut self, j: usize, t: u64) {
        self.freeze_facts(j, t);
        self.supersede_on_arrival(j, t);
        let roots: Vec<usize> = self.jobs[j]
            .nodes
            .iter()
            .copied()
            .filter(|&n| self.nodes[n].preds.is_empty())
            .collect();
        for n in roots {
            self.ready(n, t);
        }
    }

    /// The job's estimates and critical paths, as the executor freezes them
    /// on its tickets when it launches (`broker::sched`).
    fn freeze_facts(&mut self, j: usize, t: u64) {
        let nodes = self.jobs[j].nodes.clone();
        let estimates: Vec<Option<Estimate>> = match self.estimates {
            Estimates::None => vec![None; nodes.len()],
            Estimates::Oracle => nodes
                .iter()
                .map(|&n| {
                    let d = self.nodes[n].duration_ms;
                    Some(Estimate::known(1, d, d, None))
                })
                .collect(),
            Estimates::Causal => self.causal_estimates(j, &nodes, t),
        };
        let cp = (self.estimates != Estimates::None).then(|| {
            let unknown = self.policy.unknown_estimate_ms;
            let durations: Vec<u64> = estimates
                .iter()
                .map(|e| match e {
                    Some(Estimate::Known { median_ms, .. }) => *median_ms,
                    _ => unknown,
                })
                .collect();
            self.upward_ranks(&nodes, &durations)
        });
        for (i, &n) in nodes.iter().enumerate() {
            self.nodes[n].estimate = estimates[i].clone();
            self.nodes[n].cp_ms = cp.as_ref().map(|cp| cp[i]);
        }
    }

    /// Estimates from the samples that ended by `t` (one lookup per
    /// workload), counting every sample read and every one read that ended
    /// after `t`.
    fn causal_estimates(&mut self, j: usize, nodes: &[usize], t: u64) -> Vec<Option<Estimate>> {
        let seen = self.samples.partition_point(|s| s.finished_unix_ms <= t);
        let samples = &self.samples[..seen];
        let repo = self.jobs[j].repo.clone();
        let mut by_workload: BTreeMap<&str, Estimate> = BTreeMap::new();
        let mut reads = 0u64;
        let mut late = 0u64;
        let mut out = Vec::with_capacity(nodes.len());
        for &n in nodes {
            let workload = self.nodes[n].workload.as_str();
            let estimate = by_workload.entry(workload).or_insert_with(|| {
                reads += samples.len() as u64;
                late += samples.iter().filter(|s| s.finished_unix_ms > t).count() as u64;
                history::estimate_from(samples, &EstimateKey::new(repo.clone(), workload))
            });
            out.push(Some(estimate.clone()));
        }
        self.ops.causal_reads += reads;
        self.ops.causal_violations += late;
        out
    }

    /// For each of `nodes` (one job's): its duration plus the largest rank
    /// among its successors in the job, the upward rank `broker::sched`
    /// gives a plan. A cycle stops after `len` sweeps.
    fn upward_ranks(&self, nodes: &[usize], durations: &[u64]) -> Vec<u64> {
        let local: HashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        let mut rank = durations.to_vec();
        for _ in 0..nodes.len().max(1) {
            let mut changed = false;
            for i in (0..nodes.len()).rev() {
                let longest = self.nodes[nodes[i]]
                    .succs
                    .iter()
                    .filter_map(|s| local.get(s))
                    .map(|&s| rank[s])
                    .max()
                    .unwrap_or(0);
                let r = durations[i].saturating_add(longest);
                if r > rank[i] {
                    rank[i] = r;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        rank
    }

    /// `n`'s predecessors have all ended: file it, serve it from the cache,
    /// or mark it as never running.
    fn ready(&mut self, n: usize, t: u64) {
        if self.nodes[n].phase != Phase::Pending {
            return;
        }
        let j = self.nodes[n].job;
        if self.jobs[j].stopped {
            self.end_node(n, Phase::Withdrawn, None);
            return;
        }
        if self.nodes[n]
            .preds
            .iter()
            .any(|&p| !self.nodes[p].phase.succeeded())
        {
            self.end_node(n, Phase::UpstreamFailed, None);
            self.cascade_upstream(n);
            return;
        }
        match self.nodes[n].outcome {
            TraceOutcome::Cached => {
                self.nodes[n].filed = Some(t);
                self.end_node(n, Phase::Cached, Some(t));
                self.successors_ready(n, t);
            }
            TraceOutcome::UpstreamFailed => {
                self.end_node(n, Phase::UpstreamFailed, None);
                self.cascade_upstream(n);
            }
            _ => self.file(n, t),
        }
    }

    fn successors_ready(&mut self, n: usize, t: u64) {
        for s in self.nodes[n].succs.clone() {
            if self.nodes[s]
                .preds
                .iter()
                .all(|&p| self.nodes[p].phase.ended())
            {
                self.ready(s, t);
            }
        }
    }

    /// Every pending node below `n` will never run.
    fn cascade_upstream(&mut self, n: usize) {
        let mut stack = self.nodes[n].succs.clone();
        while let Some(s) = stack.pop() {
            if self.nodes[s].phase == Phase::Pending {
                self.end_node(s, Phase::UpstreamFailed, None);
                stack.extend(self.nodes[s].succs.iter().copied());
            }
        }
    }

    fn file(&mut self, n: usize, t: u64) {
        let j = self.nodes[n].job;
        let job = &self.jobs[j];
        let node = &self.nodes[n];
        // The ledger's ticket id: enqueue time, job and node.
        let id = format!("{t:013}-{}-{}", job.id, node.idx);
        let ticket = Waiting::new(id.clone(), job.class, node.needs.clone(), t)
            .with_meta(job.meta.clone())
            .with_estimate(node.estimate.clone())
            .with_cp_ms(node.cp_ms)
            .with_timeout_ms(node.timeout_ms);
        let class = job.class;
        self.nodes[n].phase = Phase::Waiting;
        self.nodes[n].filed = Some(t);
        self.nodes[n].wpos = self.waiting.len();
        self.waiting.push(ticket);
        self.waiting_node.push(n);
        self.by_ticket.insert(id, n);
        // It moves up a class rank every age step, and starves at its bound.
        let step = self.policy.age_step_ms;
        if step > 0 {
            for k in 1..=u64::from(class.rank()) {
                self.timers
                    .push(Reverse(t.saturating_add(k.saturating_mul(step))));
            }
        }
        if let Some(bound) = self.policy.max_wait_ms(class) {
            self.timers.push(Reverse(t.saturating_add(bound)));
        }
    }

    fn unfile(&mut self, n: usize) {
        let pos = self.nodes[n].wpos;
        let ticket = self.waiting.swap_remove(pos);
        self.waiting_node.swap_remove(pos);
        if let Some(&moved) = self.waiting_node.get(pos) {
            self.nodes[moved].wpos = pos;
        }
        self.nodes[n].wpos = usize::MAX;
        self.by_ticket.remove(&ticket.id);
    }

    // ── admission, ends and failures ────────────────────────────────────

    fn admit(&mut self, n: usize, t: u64, backfilled: bool) {
        self.unfile(n);
        let j = self.nodes[n].job;
        let p80 = match &self.nodes[n].estimate {
            Some(Estimate::Known { p80_ms, .. }) => Some(*p80_ms),
            _ => None,
        };
        let node = &mut self.nodes[n];
        node.phase = Phase::Running;
        node.admit = Some(t);
        node.backfilled = backfilled;
        let end = t.saturating_add(node.duration_ms);
        node.end = Some(end);
        node.lpos = self.leases.len();
        let mut lease = LeaseView::of_needs(node.needs.clone());
        lease.class = Some(self.jobs[j].class);
        lease.project = self.jobs[j].meta.project.clone();
        lease.admitted_ms = Some(t);
        lease.p80_ms = p80;
        lease.timeout_ms = node.timeout_ms;
        self.leases.push(lease);
        self.lease_node.push(n);
        self.ends.push(Reverse((end, n)));
        self.leases_made += 1;
        if backfilled {
            self.backfills += 1;
        }
    }

    /// Release `n`'s lease at `t` through the ledger's release hooks.
    fn release(&mut self, n: usize, t: u64) {
        let pos = self.nodes[n].lpos;
        let lease = self.leases.swap_remove(pos);
        self.lease_node.swap_remove(pos);
        if let Some(&moved) = self.lease_node.get(pos) {
            self.nodes[moved].lpos = pos;
        }
        self.nodes[n].lpos = usize::MAX;
        let node = &self.nodes[n];
        let job = &self.jobs[node.job];
        let rel = LeaseRelease {
            job_id: job.id.clone(),
            node_idx: node.idx,
            lease_id: format!("sim-{}-{}", job.id, node.idx),
            class: job.class,
            needs: lease.needs,
            meta: job.meta.clone(),
            admitted_ms: node.admit.unwrap_or(t),
            released_ms: t,
            p80_ms: lease.p80_ms,
            timeout_ms: lease.timeout_ms,
            backfilled: node.backfilled,
            capacity: self.capacity.clone(),
            parent: None,
        };
        fair_share::on_release(self.dir, &rel);
        super::backfill::on_release(self.dir, &rel);
    }

    /// `n` ran to its recorded end at `t`.
    fn finish(&mut self, n: usize, t: u64) {
        self.release(n, t);
        let (phase, outcome) = match self.nodes[n].outcome {
            TraceOutcome::Failed => (Phase::Failed, SampleOutcome::Failed),
            TraceOutcome::Cancelled => (Phase::Failed, SampleOutcome::Cancelled),
            _ => (Phase::Done, SampleOutcome::Done),
        };
        let node = &self.nodes[n];
        let job = &self.jobs[node.job];
        let mut sample = DurationSample::new(
            job.id.clone(),
            node.idx,
            node.workload.clone(),
            outcome,
            node.duration_ms,
            t,
        )
        .with_class(job.class);
        if let Some(repo) = &job.repo {
            sample = sample.with_repo(repo.clone());
        }
        self.samples.push(sample);
        self.end_node(n, phase, Some(t));
        if phase == Phase::Failed {
            self.fail(n, t);
        } else {
            self.successors_ready(n, t);
        }
    }

    fn end_node(&mut self, n: usize, phase: Phase, at: Option<u64>) {
        let was_open = !self.nodes[n].phase.ended();
        self.nodes[n].phase = phase;
        if at.is_some() {
            self.nodes[n].end = at;
        }
        let j = self.nodes[n].job;
        if was_open {
            self.jobs[j].open = self.jobs[j].open.saturating_sub(1);
        }
        if matches!(
            phase,
            Phase::Failed | Phase::Refused | Phase::Cancelled | Phase::Withdrawn
        ) {
            self.jobs[j].failed = true;
        }
    }

    /// `n` failed (or was refused) at `t`: its dependants never run, and a
    /// fail-fast job stops.
    fn fail(&mut self, n: usize, t: u64) {
        self.cascade_upstream(n);
        let j = self.nodes[n].job;
        if self.jobs[j].on_failure == OnFailure::FailFast {
            self.stop_job(j, t, true);
        }
    }

    /// Stop job `j` at `t`: withdraw its tickets and pending nodes, and
    /// cancel its running ones when `cancel_running`. Returns the recorded
    /// run time that never ran and the run time spent on cancelled nodes.
    fn stop_job(&mut self, j: usize, t: u64, cancel_running: bool) -> (u64, u64) {
        self.jobs[j].stopped = true;
        let mut saved = 0u64;
        let mut wasted = 0u64;
        for n in self.jobs[j].nodes.clone() {
            let runs = !matches!(
                self.nodes[n].outcome,
                TraceOutcome::Cached | TraceOutcome::UpstreamFailed
            );
            match self.nodes[n].phase {
                Phase::Waiting | Phase::Pending => {
                    if self.nodes[n].phase == Phase::Waiting {
                        self.unfile(n);
                    }
                    self.end_node(n, Phase::Withdrawn, None);
                    if runs {
                        saved = saved.saturating_add(self.nodes[n].duration_ms);
                    }
                }
                Phase::Running if cancel_running => {
                    self.release(n, t);
                    let ran = t.saturating_sub(self.nodes[n].admit.unwrap_or(t));
                    wasted = wasted.saturating_add(ran);
                    saved = saved.saturating_add(self.nodes[n].duration_ms.saturating_sub(ran));
                    self.end_node(n, Phase::Cancelled, Some(t));
                }
                _ => {}
            }
        }
        (saved, wasted)
    }

    fn supersede_on_arrival(&mut self, j: usize, t: u64) {
        let Some(tag) = self.jobs[j].meta.supersede.clone() else {
            return;
        };
        if self.supersede.mode == SupersedeMode::Off {
            return;
        }
        let entries: Vec<QueueEntry> = self
            .waiting_node
            .iter()
            .map(|&n| (n, QueueEntryState::Waiting))
            .chain(
                self.lease_node
                    .iter()
                    .map(|&n| (n, QueueEntryState::Leased)),
            )
            .filter(|&(n, _)| self.nodes[n].job != j)
            .map(|(n, state)| {
                let node = &self.nodes[n];
                let job = &self.jobs[node.job];
                let mut entry = QueueEntry::new(
                    job.id.clone(),
                    node.idx,
                    job.class,
                    node.needs.clone(),
                    node.filed.unwrap_or(t),
                );
                entry.state = state;
                entry.meta = Some(job.meta.clone());
                entry
            })
            .collect();
        let index: HashMap<&str, usize> = self
            .jobs
            .iter()
            .enumerate()
            .map(|(i, job)| (job.id.as_str(), i))
            .collect();
        let victims: Vec<usize> = supersede::victims(&entries, &tag, self.supersede)
            .iter()
            .filter_map(|id| index.get(id.as_str()).copied())
            .collect();
        self.supersede_use.victims += victims.len() as u64;
        if self.supersede.mode != SupersedeMode::Enforce {
            return;
        }
        for v in victims {
            let (saved, wasted) = self.stop_job(v, t, self.supersede.cancel_running);
            self.supersede_use.saved_ms = self.supersede_use.saved_ms.saturating_add(saved);
            self.supersede_use.wasted_ms = self.supersede_use.wasted_ms.saturating_add(wasted);
        }
    }

    // ── the decision pass ───────────────────────────────────────────────

    /// `--after`: hold a ticket while a job it names has not ended; refuse
    /// it when one failed.
    fn after_holds(&mut self, t: u64) {
        let mut refused = Vec::new();
        for pos in 0..self.waiting.len() {
            let j = self.nodes[self.waiting_node[pos]].job;
            let mut held = false;
            for &a in &self.jobs[j].after {
                if self.jobs[a].open > 0 || self.jobs[a].submit > t {
                    held = true;
                } else if self.jobs[a].failed {
                    refused.push(self.waiting_node[pos]);
                    break;
                }
            }
            self.waiting[pos].held = held;
        }
        for n in refused {
            if self.nodes[n].phase == Phase::Waiting {
                self.unfile(n);
                self.end_node(n, Phase::Refused, Some(t));
                self.fail(n, t);
            }
        }
    }

    /// Whether `needs`, of a node of `class`, fits what the leases leave of
    /// the capacity, in every dimension `decide` checks (GPU count, pools,
    /// and cpu and ram where `[queue.admission]` gates them for the class).
    /// `decide` holds a ticket that does not.
    fn fits_free(&self, class: QueueClass, needs: &ResourceNeeds) -> bool {
        let needs = self.policy.gated(Some(class), needs);
        let needs = needs.as_ref();
        let used = |get: &dyn Fn(&ResourceNeeds) -> u64| {
            self.leases
                .iter()
                .fold(0u64, |acc, l| acc.saturating_add(get(&self.policy.held(l))))
        };
        let fits = |need: u64, cap: u64, get: &dyn Fn(&ResourceNeeds) -> u64| {
            need == 0 || used(get).saturating_add(need) <= cap
        };
        let cap = &self.capacity;
        fits(
            u64::from(needs.cpu_millis),
            u64::from(cap.cpu_millis),
            &|n| u64::from(n.cpu_millis),
        ) && fits(needs.ram_bytes, cap.ram_bytes, &|n| n.ram_bytes)
            && fits(u64::from(needs.gpu.count), u64::from(cap.gpu.count), &|n| {
                u64::from(n.gpu.count)
            })
            && needs.pools.iter().all(|(name, &slots)| {
                fits(
                    u64::from(slots),
                    u64::from(cap.pools.get(name).copied().unwrap_or(0)),
                    &|n| u64::from(n.pools.get(name).copied().unwrap_or(0)),
                )
            })
    }

    /// Admit tickets in queue order until a pass admits nothing.
    fn pass(&mut self, t: u64) {
        self.after_holds(t);
        loop {
            self.ops.passes += 1;
            let fair = fair_share::usage(self.dir, self.queue.fair_share(), &self.leases, t);
            let order: Vec<usize> = {
                let ctx = OrderCtx {
                    capacity: &self.capacity,
                    leases: &self.leases,
                    waiting: &self.waiting,
                    fair: &fair,
                    now_ms: t,
                };
                queue_policy::queue_order(&ctx, &self.policy)
                    .into_iter()
                    .filter(|w| !w.held)
                    .filter_map(|w| self.by_ticket.get(&w.id).copied())
                    .collect()
            };
            let mut admitted = false;
            for n in order {
                if self.nodes[n].phase != Phase::Waiting {
                    continue;
                }
                let needs = &self.nodes[n].needs;
                let class = self.waiting[self.nodes[n].wpos].class;
                if self
                    .policy
                    .gated(Some(class), needs)
                    .fits_within(&self.capacity)
                    .is_ok()
                    && !self.fits_free(class, needs)
                {
                    continue;
                }
                self.ops.decide_calls += 1;
                let decision = {
                    let ctx = OrderCtx {
                        capacity: &self.capacity,
                        leases: &self.leases,
                        waiting: &self.waiting,
                        fair: &fair,
                        now_ms: t,
                    };
                    queue_policy::decide(&ctx, &self.waiting[self.nodes[n].wpos], &self.policy)
                };
                match decision {
                    Decision::Admit { backfilled, .. } => {
                        self.admit(n, t, backfilled);
                        admitted = true;
                    }
                    Decision::Refuse(_) => {
                        self.unfile(n);
                        self.end_node(n, Phase::Refused, Some(t));
                        self.fail(n, t);
                    }
                    Decision::Hold(_) => {}
                }
            }
            if !admitted {
                break;
            }
        }
    }

    // ── figures ─────────────────────────────────────────────────────────

    /// Accumulate `dt` ms of the current use.
    fn integrate(&mut self, dt: u64) {
        if dt == 0 || !self.busy() {
            return;
        }
        let backlog = self.waiting.iter().any(|w| !w.held);
        let dt = u128::from(dt);
        for (dim, total) in self.dims.iter().zip(self.totals.iter_mut()) {
            let used = self
                .leases
                .iter()
                .fold(0u64, |acc, l| acc.saturating_add(dim.get(&l.needs)));
            let cap = dim.get(&self.capacity);
            total.used += u128::from(used) * dt;
            total.avail += u128::from(cap) * dt;
            if backlog {
                total.backlog_used += u128::from(used) * dt;
                total.backlog_avail += u128::from(cap) * dt;
                total.stranded += u128::from(cap.saturating_sub(used)) * dt;
            }
        }
    }

    fn schedule(&self) -> Vec<Scheduled> {
        self.nodes
            .iter()
            .map(|n| Scheduled {
                job_id: self.jobs[n.job].id.clone(),
                idx: n.idx,
                filed_ms: n.filed,
                admit_ms: n.admit,
                end_ms: if n.phase.ended() { n.end } else { None },
                outcome: n.phase.name(),
            })
            .collect()
    }

    fn report(&self, schedule: &[Scheduled]) -> SimRun {
        let mut by_class: BTreeMap<QueueClass, Vec<u64>> = BTreeMap::new();
        let mut by_project: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for n in &self.nodes {
            let (Some(filed), Some(admit)) = (n.filed, n.admit) else {
                continue;
            };
            let job = &self.jobs[n.job];
            let wait = admit.saturating_sub(filed);
            by_class.entry(job.class).or_default().push(wait);
            by_project
                .entry(job.meta.project.clone().unwrap_or_default())
                .or_default()
                .push(wait);
        }
        let group = |by: &str, name: String, waits: &[u64]| {
            let mut g = WaitGroup::default();
            g.by = by.to_string();
            g.name = name;
            g.wait = stats(waits.to_vec());
            g
        };
        let mut waits: Vec<WaitGroup> = by_class
            .iter()
            .map(|(class, w)| group("class", class.as_str().to_string(), w))
            .collect();
        waits.extend(
            by_project
                .iter()
                .map(|(project, w)| group("project", project.clone(), w)),
        );

        // Flow, slowdown and makespan over the jobs that ended.
        let mut flows = Vec::new();
        let mut slowdowns: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let first = self.jobs.iter().map(|j| j.submit).min();
        let mut last: Option<u64> = None;
        for job in self.jobs.iter().filter(|j| j.open == 0) {
            let end = job
                .nodes
                .iter()
                .filter_map(|&n| self.nodes[n].end)
                .max()
                .unwrap_or(job.submit)
                .max(job.submit);
            last = Some(last.map_or(end, |l| l.max(end)));
            let flow = end - job.submit;
            flows.push(flow);
            let durations: Vec<u64> = job
                .nodes
                .iter()
                .map(|&n| {
                    let node = &self.nodes[n];
                    if node.admit.is_some() {
                        node.duration_ms
                    } else {
                        0
                    }
                })
                .collect();
            let service = self
                .upward_ranks(&job.nodes, &durations)
                .into_iter()
                .max()
                .unwrap_or(0)
                .max(1);
            slowdowns
                .entry(job.meta.project.clone().unwrap_or_default())
                .or_default()
                .push(flow as f64 / service as f64);
        }
        let means: Vec<f64> = slowdowns
            .values()
            .map(|s| s.iter().sum::<f64>() / s.len() as f64)
            .collect();
        let sum: f64 = means.iter().sum();
        let sum_sq: f64 = means.iter().map(|x| x * x).sum();
        let jain = if means.is_empty() || sum_sq == 0.0 {
            1.0
        } else {
            sum * sum / (means.len() as f64 * sum_sq)
        };

        let resources = self
            .dims
            .iter()
            .zip(&self.totals)
            .map(|(dim, total)| {
                let unit_hours = |v: u128| v as f64 / dim.per_unit() / 3_600_000.0;
                let ratio = |a: u128, b: u128| {
                    if b == 0 { 0.0 } else { a as f64 / b as f64 }
                };
                let mut d = DimUse::default();
                d.dim = dim.name();
                d.resource_hours = unit_hours(total.used);
                d.utilisation = ratio(total.used, total.avail);
                d.backlog_utilisation = ratio(total.backlog_used, total.backlog_avail);
                d.stranded_hours = unit_hours(total.stranded);
                d
            })
            .collect();

        let starvation = by_class
            .iter()
            .map(|(class, w)| {
                let max = w.iter().copied().max().unwrap_or(0);
                let bound = self.policy.max_wait_ms(*class);
                let mut c = StarvationCheck::default();
                c.class = *class;
                c.max_wait_ms = max;
                c.bound_ms = bound;
                c.within = bound.is_none_or(|b| max <= b);
                c
            })
            .collect();

        let mut errors = Vec::new();
        let mut unmatched = 0u64;
        let mut recorded_any = false;
        for n in &self.nodes {
            recorded_any |= n.recorded_admit.is_some();
            match (n.recorded_admit, n.admit) {
                (Some(r), Some(s)) => errors.push(r.abs_diff(s)),
                (None, None) => {}
                _ => unmatched += 1,
            }
        }

        let mut run = SimRun::default();
        if recorded_any {
            run.admit_error = Some(stats(errors));
            run.admit_unmatched = unmatched;
        }
        run.policy = self.policy.objective.as_str().to_string();
        run.backfill = self.policy.backfill.as_str().to_string();
        run.jobs = self.jobs.len() as u64;
        run.nodes = self.nodes.len() as u64;
        run.admitted = self.leases_made;
        run.refused = self
            .nodes
            .iter()
            .filter(|n| n.phase == Phase::Refused)
            .count() as u64;
        run.waits = waits;
        run.flow = stats(flows);
        run.makespan_ms = match (first, last) {
            (Some(f), Some(l)) => l.saturating_sub(f),
            _ => 0,
        };
        run.resources = resources;
        run.supersede = self.supersede_use;
        run.backfill_use.count = self.backfills;
        run.backfill_use.overruns = overruns(self.dir);
        run.jain_fairness = jain;
        run.starvation = starvation;
        run.ops = self.ops;
        run.digest = digest(schedule);
        run
    }
}

/// Nearest-rank order statistics of `values`.
fn stats(mut values: Vec<u64>) -> TimeStats {
    let mut out = TimeStats::default();
    if values.is_empty() {
        return out;
    }
    values.sort_unstable();
    let n = values.len();
    let rank = |pct: usize| values[(pct * n).div_ceil(100).saturating_sub(1).min(n - 1)];
    let sum: u128 = values.iter().map(|&v| u128::from(v)).sum();
    out.count = n as u64;
    out.p50_ms = rank(50);
    out.p95_ms = rank(95);
    out.max_ms = values[n - 1];
    out.mean_ms = u64::try_from(sum / n as u128).unwrap_or(u64::MAX);
    out
}

/// The `backfill_overrun` records `backfill::on_release` wrote under `dir`.
fn overruns(dir: &Path) -> u64 {
    let Ok(text) = std::fs::read_to_string(dir.join("events.jsonl")) else {
        return 0;
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|e| e["event"] == blut_types::sched::EVENT_BACKFILL_OVERRUN)
        .count() as u64
}

/// sha256 (hex) of the schedule: one line per node, in trace order.
fn digest(schedule: &[Scheduled]) -> String {
    let mut hasher = Sha256::new();
    let opt = |v: Option<u64>| v.map_or_else(|| "-".to_string(), |v| v.to_string());
    for s in schedule {
        hasher.update(
            format!(
                "{}\t{}\t{}\t{}\t{}\t{}\n",
                s.job_id,
                s.idx,
                opt(s.filed_ms),
                opt(s.admit_ms),
                opt(s.end_ms),
                s.outcome
            )
            .as_bytes(),
        );
    }
    faster_hex::hex_string(&hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::sched::{BackfillMode, QueuePolicyName, SupersedeTag, TicketMeta};
    use blut_types::trace::{CapacityStep, TraceHeader, TraceJob, TraceNode};

    fn cpu(cores: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(cores * 1000)
    }

    fn header(cores: u32) -> TraceHeader {
        TraceHeader::new("sim-host", cpu(cores), 0, 1_000_000)
    }

    fn opts(queue: QueueConfig, estimates: Estimates) -> SimOptions {
        SimOptions {
            // These tests are about capacity holds: cpu and ram gated, as
            // before 2026-12-19 (cpu off by default since), on declared
            // needs only (no default footprint, P14).
            queue: queue.with_admission(
                crate::config::broker::policy::AdmissionConfig::gate_all().with_default_ram(0),
            ),
            estimates,
            poll_ms: 0,
        }
    }

    fn run(trace: &Trace, queue: QueueConfig) -> SimOutcome {
        simulate(trace, &opts(queue, Estimates::Causal)).unwrap()
    }

    fn at(out: &SimOutcome, job: &str, idx: u32) -> Scheduled {
        out.schedule
            .iter()
            .find(|s| s.job_id == job && s.idx == idx)
            .cloned()
            .unwrap()
    }

    fn single(job: &str, submit: u64, class: QueueClass, cores: u32, ms: u64) -> TraceJob {
        TraceJob::new(job, submit, class).with_node(TraceNode::new(0, "work", cpu(cores), ms))
    }

    #[test]
    fn a_fifo_queue_runs_in_arrival_order_on_free_slots() {
        let jobs = (0..5)
            .map(|i| single(&format!("j{i}"), i * 10, QueueClass::Batch, 1, 100))
            .collect();
        let out = run(&Trace::new(header(2), jobs), QueueConfig::new());
        let admits: Vec<Option<u64>> = (0..5)
            .map(|i| at(&out, &format!("j{i}"), 0).admit_ms)
            .collect();
        assert_eq!(admits, [Some(0), Some(10), Some(100), Some(110), Some(200)]);
        assert_eq!(out.run.admitted, 5);
        assert_eq!(out.run.makespan_ms, 300);
        assert_eq!(out.run.ops.causal_violations, 0);
    }

    #[test]
    fn a_dag_files_successors_at_their_predecessors_end() {
        let job = TraceJob::new("d", 0, QueueClass::Ci)
            .with_node(TraceNode::new(0, "build", cpu(1), 50))
            .with_node(TraceNode::new(1, "unit", cpu(1), 20).with_preds(vec![0]))
            .with_node(TraceNode::new(2, "lint", cpu(1), 5).with_preds(vec![0]))
            .with_node(
                TraceNode::new(3, "cached", cpu(1), 99)
                    .with_preds(vec![1, 2])
                    .with_outcome(TraceOutcome::Cached),
            );
        let out = run(&Trace::new(header(4), vec![job]), QueueConfig::new());
        assert_eq!(at(&out, "d", 1).filed_ms, Some(50));
        assert_eq!(at(&out, "d", 2).admit_ms, Some(50));
        let cached = at(&out, "d", 3);
        assert_eq!((cached.admit_ms, cached.end_ms), (None, Some(70)));
        assert_eq!(cached.outcome, "cached");
        assert_eq!(out.run.flow.max_ms, 70);
    }

    #[test]
    fn fail_fast_stops_the_job_and_keep_going_only_the_dependants() {
        let job = |id: &str, on_failure| {
            TraceJob::new(id, 0, QueueClass::Batch)
                .with_on_failure(on_failure)
                .with_node(TraceNode::new(0, "bad", cpu(1), 10).with_outcome(TraceOutcome::Failed))
                .with_node(TraceNode::new(1, "after", cpu(1), 10).with_preds(vec![0]))
                .with_node(TraceNode::new(2, "long", cpu(1), 100))
        };
        let out = run(
            &Trace::new(
                header(4),
                vec![
                    job("ff", OnFailure::FailFast),
                    job("kg", OnFailure::KeepGoing),
                ],
            ),
            QueueConfig::new(),
        );
        assert_eq!(at(&out, "ff", 1).outcome, "upstream_failed");
        assert_eq!(at(&out, "ff", 2).outcome, "cancelled");
        assert_eq!(at(&out, "ff", 2).end_ms, Some(10));
        assert_eq!(at(&out, "kg", 1).outcome, "upstream_failed");
        assert_eq!(at(&out, "kg", 2).outcome, "done");
        assert_eq!(at(&out, "kg", 2).end_ms, Some(100));
    }

    #[test]
    fn needs_above_the_capacity_are_refused_and_a_capacity_step_applies() {
        let h = header(2).with_capacity_step(CapacityStep::new(150, cpu(4)));
        let jobs = vec![
            single("big", 0, QueueClass::Batch, 8, 10),
            single("wide", 0, QueueClass::Batch, 2, 100),
            single("wide2", 0, QueueClass::Batch, 2, 100),
            single("wide3", 0, QueueClass::Batch, 2, 100),
        ];
        let out = run(&Trace::new(h, jobs), QueueConfig::new());
        assert_eq!(at(&out, "big", 0).outcome, "refused");
        assert_eq!(out.run.refused, 1);
        assert_eq!(at(&out, "wide", 0).admit_ms, Some(0));
        assert_eq!(at(&out, "wide2", 0).admit_ms, Some(100));
        // Four cores from 150: the third starts beside the second.
        assert_eq!(at(&out, "wide3", 0).admit_ms, Some(150));
    }

    /// P14: a node that declares no ram= is billed `default_ram`, as the
    /// ledger bills it, and waits until that fits; one that declares more is
    /// billed what it declares; one beyond the RAM capacity is refused. CPU
    /// is not gated by default, so only memory orders these.
    #[test]
    fn memory_is_admitted_from_footprints_with_a_default_for_the_undeclared() {
        const G: u64 = 1 << 30;
        let h = TraceHeader::new("sim-host", cpu(64).with_ram_bytes(5 * G), 0, 1_000_000);
        let node = |ram: u64| TraceNode::new(0, "work", cpu(1).with_ram_bytes(ram), 100);
        let jobs = vec![
            TraceJob::new("a", 0, QueueClass::Batch).with_node(node(0)),
            TraceJob::new("b", 0, QueueClass::Batch).with_node(node(0)),
            TraceJob::new("c", 0, QueueClass::Batch).with_node(node(0)),
            // After c, so the order among them is arrival, not name.
            TraceJob::new("big", 1, QueueClass::Batch).with_node(node(4 * G)),
            TraceJob::new("never", 1, QueueClass::Batch).with_node(node(6 * G)),
        ];
        // The default policy: ram gated, cpu not, 2G for an undeclared node.
        let defaults = SimOptions {
            queue: QueueConfig::new(),
            estimates: Estimates::Causal,
            poll_ms: 0,
        };
        let out = simulate(&Trace::new(h.clone(), jobs.clone()), &defaults).unwrap();
        // Two 2G nodes fit 5G; the third waits for one to end; the 4G node
        // waits for room after it, and 6G never fits.
        assert_eq!(at(&out, "a", 0).admit_ms, Some(0));
        assert_eq!(at(&out, "b", 0).admit_ms, Some(0));
        assert_eq!(at(&out, "c", 0).admit_ms, Some(100));
        assert!(at(&out, "big", 0).admit_ms.unwrap() >= 100);
        assert_eq!(at(&out, "never", 0).outcome, "refused");
        // ram = false: memory is not admitted, and all but nothing waits.
        let off = SimOptions {
            queue: QueueConfig::new().with_admission(
                crate::config::broker::policy::AdmissionConfig::new().with_ram(false),
            ),
            estimates: Estimates::Causal,
            poll_ms: 0,
        };
        let out = simulate(&Trace::new(h, jobs), &off).unwrap();
        for job in ["a", "b", "c"] {
            assert_eq!(at(&out, job, 0).admit_ms, Some(0), "{job}");
        }
        for job in ["big", "never"] {
            assert_eq!(at(&out, job, 0).admit_ms, Some(1), "{job}");
        }
    }

    #[test]
    fn a_higher_class_runs_first() {
        let jobs = vec![
            single("busy", 0, QueueClass::Batch, 1, 1000),
            single("batch", 1, QueueClass::Batch, 1, 10),
            single("ci", 2, QueueClass::Ci, 1, 10),
        ];
        let out = run(&Trace::new(header(1), jobs), QueueConfig::new());
        assert_eq!(at(&out, "ci", 0).admit_ms, Some(1000));
        assert_eq!(at(&out, "batch", 0).admit_ms, Some(1010));
    }

    #[test]
    fn causal_estimates_read_only_finished_samples() {
        // Two waves of one workload: the second arrives after the first
        // ended, so its estimates may read it.
        let jobs: Vec<TraceJob> = (0..8)
            .map(|i| {
                single(
                    &format!("w{i}"),
                    (i / 4) * 1000,
                    QueueClass::Batch,
                    1,
                    100 + i,
                )
            })
            .collect();
        let trace = Trace::new(header(4), jobs);
        let causal = simulate(&trace, &opts(QueueConfig::new(), Estimates::Causal)).unwrap();
        // Each of the four second-wave jobs read the four first-wave samples.
        assert_eq!(causal.run.ops.causal_reads, 16);
        assert_eq!(causal.run.ops.causal_violations, 0);
        let oracle = simulate(&trace, &opts(QueueConfig::new(), Estimates::Oracle)).unwrap();
        assert_eq!(oracle.run.ops.causal_reads, 0);
        // fifo reads no estimate: the schedules agree.
        assert_eq!(causal.run.digest, oracle.run.digest);
    }

    #[test]
    fn wspt_with_oracle_estimates_runs_the_short_job_first() {
        let jobs = vec![
            single("busy", 0, QueueClass::Batch, 1, 50),
            single("long", 1, QueueClass::Batch, 1, 10_000),
            single("short", 2, QueueClass::Batch, 1, 10),
        ];
        let trace = Trace::new(header(1), jobs);
        let queue = QueueConfig::new().with_policy(QueuePolicyName::Wspt);
        let out = simulate(&trace, &opts(queue, Estimates::Oracle)).unwrap();
        assert_eq!(out.run.policy, "wspt");
        assert_eq!(at(&out, "short", 0).admit_ms, Some(50));
        assert_eq!(at(&out, "long", 0).admit_ms, Some(60));
        let fifo = run(&trace, QueueConfig::new());
        assert_eq!(at(&fifo, "long", 0).admit_ms, Some(50));
    }

    #[test]
    fn after_holds_until_the_named_job_ends_and_refuses_when_it_failed() {
        let first = single("first", 0, QueueClass::Batch, 1, 100);
        let bad = TraceJob::new("bad", 0, QueueClass::Batch)
            .with_node(TraceNode::new(0, "x", cpu(1), 10).with_outcome(TraceOutcome::Failed));
        let meta = |id: &str| TicketMeta::new().with_after(vec![id.to_string()]);
        let second = single("second", 1, QueueClass::Batch, 1, 10).with_meta(meta("first"));
        let third = single("third", 1, QueueClass::Batch, 1, 10).with_meta(meta("bad"));
        let gone = single("gone", 1, QueueClass::Batch, 1, 10).with_meta(meta("not-in-trace"));
        let out = run(
            &Trace::new(header(8), vec![first, bad, second, third, gone]),
            QueueConfig::new(),
        );
        assert_eq!(at(&out, "second", 0).admit_ms, Some(100));
        assert_eq!(at(&out, "third", 0).outcome, "refused");
        assert_eq!(at(&out, "gone", 0).admit_ms, Some(1));
    }

    #[test]
    fn enforced_supersede_withdraws_and_cancels_the_older_generation() {
        let queue: QueueConfig =
            toml::from_str("[supersede]\nmode = \"enforce\"\nclasses = [\"ci\"]\nprotect = []\n")
                .unwrap();
        let tagged = |id: &str, submit: u64, generation: u64| {
            TraceJob::new(id, submit, QueueClass::Ci)
                .with_meta(TicketMeta::new().with_supersede(
                    SupersedeTag::new("p:ci@topic", generation).with_ref_name("topic"),
                ))
                .with_node(TraceNode::new(0, "suite", cpu(1), 100))
                .with_node(TraceNode::new(1, "report", cpu(1), 10).with_preds(vec![0]))
        };
        let trace = Trace::new(header(1), vec![tagged("old", 0, 1), tagged("new", 40, 2)]);
        let out = run(&trace, queue);
        assert_eq!(at(&out, "old", 0).outcome, "cancelled");
        assert_eq!(at(&out, "old", 1).outcome, "withdrawn");
        assert_eq!(at(&out, "new", 0).admit_ms, Some(40));
        assert_eq!(out.run.supersede.victims, 1);
        assert_eq!(out.run.supersede.wasted_ms, 40);
        assert_eq!(out.run.supersede.saved_ms, 60 + 10);
        // Off by default: nothing is superseded.
        let off = run(&trace, QueueConfig::new());
        assert_eq!(off.run.supersede.victims, 0);
        assert_eq!(at(&off, "old", 1).outcome, "done");
    }

    #[test]
    fn easy_backfill_is_counted_and_an_overrun_comes_from_the_release_hook() {
        // A wide ticket waits for the long lease; a short one, whose
        // timeout it overruns, starts ahead of it.
        let jobs = vec![
            single("long", 0, QueueClass::Batch, 1, 1000),
            single("wide", 1, QueueClass::Batch, 2, 10),
            TraceJob::new("short", 2, QueueClass::Batch)
                .with_node(TraceNode::new(0, "short", cpu(1), 500).with_timeout_ms(100)),
        ];
        let queue = QueueConfig::new().with_backfill_mode(BackfillMode::Easy);
        let out = simulate(
            &Trace::new(header(2), jobs),
            &opts(queue, Estimates::Oracle),
        )
        .unwrap();
        assert_eq!(out.run.backfill, "easy");
        assert_eq!(at(&out, "short", 0).admit_ms, Some(2));
        assert_eq!(out.run.backfill_use.count, 1);
        assert_eq!(out.run.backfill_use.overruns, 1);
    }

    #[test]
    fn figures_add_up() {
        let hour = 3_600_000;
        let jobs = vec![
            single("a", 0, QueueClass::Batch, 1, hour),
            single("b", 0, QueueClass::Batch, 1, hour),
            single("c", 0, QueueClass::Batch, 2, hour),
        ];
        let out = run(&Trace::new(header(2), jobs), QueueConfig::new());
        let cpu_use = out.run.resources.iter().find(|d| d.dim == "cpu").unwrap();
        assert!((cpu_use.resource_hours - 4.0).abs() < 1e-9, "{cpu_use:?}");
        assert!((cpu_use.utilisation - 1.0).abs() < 1e-9, "{cpu_use:?}");
        assert_eq!(cpu_use.stranded_hours, 0.0);
        let batch = &out.run.waits[0];
        assert_eq!((batch.by.as_str(), batch.wait.max_ms), ("class", hour));
        assert_eq!(out.run.starvation[0].bound_ms, None);
        assert!(out.run.starvation[0].within);
        assert!((out.run.jain_fairness - 1.0).abs() < 1e-9);
        assert_eq!(out.run.flow.p50_ms, hour);
        assert_eq!(out.run.flow.max_ms, 2 * hour);
    }

    #[test]
    fn the_digest_is_stable_and_changes_with_the_schedule() {
        let jobs = |d: u64| {
            (0..6)
                .map(|i| single(&format!("j{i}"), i, QueueClass::Batch, 1, d + i))
                .collect::<Vec<_>>()
        };
        let a = run(&Trace::new(header(2), jobs(100)), QueueConfig::new());
        let b = run(&Trace::new(header(2), jobs(100)), QueueConfig::new());
        let c = run(&Trace::new(header(2), jobs(101)), QueueConfig::new());
        assert_eq!(a.run.digest, b.run.digest);
        assert_ne!(a.run.digest, c.run.digest);
        assert_eq!(a.run.digest.len(), 64);
    }

    #[test]
    fn recorded_admissions_are_compared() {
        let job = |id: &str, submit: u64, admit: u64| {
            let mut node = TraceNode::new(0, "work", cpu(1), 100);
            node.admit_ms = Some(admit);
            TraceJob::new(id, submit, QueueClass::Batch).with_node(node)
        };
        let trace = Trace::new(header(1), vec![job("a", 0, 0), job("b", 0, 130)]);
        let out = run(&trace, QueueConfig::new());
        let error = out.run.admit_error.unwrap();
        assert_eq!((error.count, error.max_ms), (2, 30));
        assert_eq!(out.run.admit_unmatched, 0);
        let plain = run(
            &Trace::new(header(1), vec![single("a", 0, QueueClass::Batch, 1, 1)]),
            QueueConfig::new(),
        );
        assert_eq!(plain.run.admit_error, None);
    }

    #[test]
    fn estimates_parse() {
        for e in [Estimates::Causal, Estimates::Oracle, Estimates::None] {
            assert_eq!(e.as_str().parse::<Estimates>().unwrap(), e);
        }
        assert!("psychic".parse::<Estimates>().is_err());
    }
}
