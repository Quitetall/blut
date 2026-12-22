// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reading jobs and the ledger: the live and replayed node states the
//! estimate starts from.

use super::{JobProgress, NodeProgress, NodeState, PAUSED_RULE};
use crate::error::{Result, TrainError};
use crate::framework::graph::{self, NodeObservation, NodeStatus, PlanGraph};
use blut_types::admission::{HoldKind, HoldReason, NodeResources, QueueClass, ResourceNeeds};
use blut_types::queue::{QueueEntry, QueueEntryState};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

// ── reading jobs and the ledger ─────────────────────────────────────────

/// A node's entry in the ledger.
#[derive(Debug, Clone)]
pub(super) enum LedgerNode {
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
    pub(super) fn of_entry(entry: &QueueEntry) -> Option<((String, u32), Self)> {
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
pub(super) fn replay_ledger(dir: &Path, at_ms: u64) -> Result<BTreeMap<(String, u32), LedgerNode>> {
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
pub(super) fn line_at_ms(line: &str) -> Option<u64> {
    serde_json::from_str::<Value>(line)
        .ok()?
        .get("at_ms")
        .and_then(Value::as_u64)
}

/// The submission time encoded in a `YYYYMMDD-HHMMSS-NNNNNNNNN` job id
/// (unix ms).
pub(super) fn submitted_from_id(job_id: &str) -> Option<u64> {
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
pub(super) fn external_holds<'a>(
    holds: impl IntoIterator<Item = &'a HoldReason>,
) -> Vec<HoldReason> {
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
pub(super) fn node_state(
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
pub(super) fn job_progress(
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
