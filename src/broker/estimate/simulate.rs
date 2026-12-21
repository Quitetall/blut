// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The discrete-event simulation behind [`estimate_queue`].

use super::replay::external_holds;
use super::{
    AdmissionState, HistorySource, JobEstimate, MAX_EVENTS, NodeEstimate, NodeState, QueueEstimate,
};
use crate::broker::fair_share::FairUsage;
use crate::broker::history::EstimateKey;
use crate::broker::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::queue::Estimate;
use std::collections::BTreeMap;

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
