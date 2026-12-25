// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! DAG-graph backend (v0.20).
//!
//! A queryable snapshot of a job's plan graph — the structure (persisted at
//! launch as `<job_dir>/plan.json`) joined with the live node status folded from
//! the durable `status.jsonl` event stream. No daemon, no HTTP: `blut dag <job>
//! [--json]` reads it on demand, and a future TUI polls the same builder.
//!
//! Node indices are TOPO POSITIONS — identical to the `node_idx` the executor
//! stamps on every `StageEvent`, so the status fold attributes events to plan
//! nodes directly. For an HPO run the (optional) `hpo.json` manifest layers each
//! node's owning trial + its overlay on top.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The persisted plan STRUCTURE (`<job_dir>/plan.json`): nodes in topo order
/// (so `idx` == the executor's `node_idx`) + edges in those same topo indices.
/// Written once at launch; immutable for the life of the job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanGraph {
    pub name: String,
    pub nodes: Vec<PlanGraphNode>,
    pub edges: Vec<PlanGraphEdge>,
    /// Control-flow relations kept separate from artifact/data dependencies.
    /// Indices are topological positions, matching [`PlanGraphEdge`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub condition_gates: Vec<PlanGraphConditionGate>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanGraphNode {
    /// Topo position == the executor's `node_idx`.
    pub idx: usize,
    pub stage_name: String,
    /// A compact one-line digest of the node's args (top-level scalars).
    pub args_summary: String,
    /// The stage's human label for this node (`Stage::node_label`), when it
    /// gives one. Omitted when unset, so a legacy plan.json is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// The node's declared host needs (general runner, #138). Omitted when
    /// unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<blut_types::admission::ResourceNeeds>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanGraphEdge {
    pub from: usize,
    pub to: usize,
}

/// A conditional control-flow relation in persisted topological indices.
///
/// `target` is eligible only when the `condition` node's branch decision
/// equals `when`. This is intentionally not a [`PlanGraphEdge`]: condition
/// gates do not carry artifacts and must not alter data-dependency semantics.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanGraphConditionGate {
    pub condition: usize,
    pub target: usize,
    pub when: bool,
}

impl PlanGraph {
    pub fn write_to(&self, job_dir: &std::path::Path) -> std::io::Result<()> {
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = job_dir.join("plan.json.tmp");
        std::fs::write(&tmp, body)?;
        std::fs::rename(tmp, job_dir.join("plan.json"))
    }

    pub fn read_from(job_dir: &std::path::Path) -> Option<PlanGraph> {
        let path = job_dir.join("plan.json");
        let body = std::fs::read_to_string(&path).ok()?;
        match serde_json::from_str(&body) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("warning: corrupt plan graph {}: {e}", path.display());
                None
            }
        }
    }
}

/// A compact one-line digest of a node's args: top-level scalar key=value pairs
/// (nested objects/arrays elided), capped so a row stays readable.
pub fn summarize_args(args: &Value) -> String {
    let Some(obj) = args.as_object() else {
        return String::new();
    };
    let mut parts: Vec<String> = Vec::new();
    for (k, v) in obj {
        let rendered = match v {
            Value::Object(_) | Value::Array(_) => continue,
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        parts.push(format!("{k}={rendered}"));
        if parts.len() >= 8 {
            parts.push("…".into());
            break;
        }
    }
    let s = parts.join(" ");
    if s.len() > 120 {
        format!(
            "{}…",
            &s[..s.char_indices().nth(120).map(|(i, _)| i).unwrap_or(s.len())]
        )
    } else {
        s
    }
}

/// A node's runtime status, derived from the status stream + graph topology.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NodeStatus {
    /// Has an upstream dependency that has not finished.
    Pending,
    /// All upstream deps finished; eligible to run but not started.
    Ready,
    /// Entered its run body (begin/step/retry observed).
    Running,
    /// Waiting on a resource semaphore (e.g. the GPU).
    Blocked,
    /// Produced output.
    Done,
    /// Terminal crash (OOM/code/timeout).
    Failed,
    /// Cache hit — output reused without running.
    Skipped,
    /// Stopped by the scheduler (HPO early-stop) or a plan cancel.
    Killed,
    /// Intentionally did not run because a boolean condition chose another path.
    NotSelected,
    /// Never ran because an upstream node was killed/failed.
    Pruned,
    /// Paused (general runner, #142). Not terminal.
    Paused,
    /// Will not run because an upstream node failed under `--keep-going`
    /// (general runner, #137). Terminal.
    UpstreamFailed,
}

impl NodeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            NodeStatus::Pending => "pending",
            NodeStatus::Ready => "ready",
            NodeStatus::Running => "running",
            NodeStatus::Blocked => "blocked",
            NodeStatus::Done => "done",
            NodeStatus::Failed => "failed",
            NodeStatus::Skipped => "skipped",
            NodeStatus::Killed => "killed",
            NodeStatus::NotSelected => "not_selected",
            NodeStatus::Pruned => "pruned",
            NodeStatus::Paused => "paused",
            NodeStatus::UpstreamFailed => "upstream_failed",
        }
    }
    fn is_terminal_good(self) -> bool {
        matches!(self, NodeStatus::Done | NodeStatus::Skipped)
    }
    fn is_terminal_bad(self) -> bool {
        matches!(
            self,
            NodeStatus::Killed
                | NodeStatus::Failed
                | NodeStatus::Pruned
                | NodeStatus::UpstreamFailed
        )
    }

    pub(crate) fn is_terminal(self) -> bool {
        self.is_terminal_good() || self.is_terminal_bad() || self == NodeStatus::NotSelected
    }
}

/// The HPO attribution for a node (only present for HPO runs).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HpoNodeInfo {
    pub trial_id: u32,
    /// The trial's sampled overlay rendered as `key=value` pairs.
    pub overlay: Vec<(String, Value)>,
}

/// One node in a built snapshot: structure + derived status + observed metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphNode {
    pub idx: usize,
    pub stage_name: String,
    pub status: NodeStatus,
    pub args_summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_secs: Option<f64>,
    pub cache_hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hpo: Option<HpoNodeInfo>,
    /// Why the node is held: the first hold reason's text (general runner).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_by: Option<String>,
    /// The host the node was placed on (general runner, #144).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
}

/// The full job graph snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GraphSnapshot {
    pub job: String,
    pub name: String,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<PlanGraphEdge>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub condition_gates: Vec<PlanGraphConditionGate>,
}

/// What the status stream says about one node, folded by [`fold_job`].
#[derive(Default, Clone, Debug)]
pub(crate) struct NodeObservation {
    /// Live status; `None` when no event names the node yet.
    pub status: Option<NodeStatus>,
    pub input_hash: Option<String>,
    pub output_hash: Option<String>,
    pub elapsed_secs: Option<f64>,
    pub cache_hit: bool,
    /// Current hold reasons (replaced by each `stage_held`, cleared on
    /// `stage_admitted`).
    pub holds: Vec<blut_types::admission::HoldReason>,
    /// Host from the last `stage_placed`.
    pub host: Option<String>,
    /// Node identity from the last `stage_placed` that names one.
    pub node: Option<String>,
    /// Write time (`at_ms`) of the last `stage_begin`.
    pub begin_at_ms: Option<u64>,
    /// Write time of the last `stage_admitted`.
    pub admit_at_ms: Option<u64>,
    /// Write time of the terminal `stage_end` / `stage_failed` / `stage_skipped`.
    pub end_at_ms: Option<u64>,
    /// Grant from the last `stage_admitted`.
    pub grant: Option<blut_types::admission::NodeResources>,
    /// The last progress payload: a `stage_step` update, or a `telemetry`
    /// line that names the node. A line marked restricted, or forwarding an
    /// update marked so, is none ([`blut_types::trust::line_marked_restricted`]).
    pub last_telemetry: Option<Value>,
}

fn dur_secs(v: &Value) -> Option<f64> {
    // serde's Duration → {"secs":N,"nanos":N}; tolerate a bare number too.
    if let Some(n) = v.as_f64() {
        return Some(n);
    }
    let secs = v.get("secs")?.as_f64()?;
    let nanos = v.get("nanos").and_then(|n| n.as_f64()).unwrap_or(0.0);
    Some(secs + nanos / 1e9)
}

/// Fold a job's status.jsonl lines into one [`NodeObservation`] per plan node.
///
/// The arms follow the executor's real event order: `stage_begin` is emitted
/// before host admission, so a held node has already begun (`Running`), then
/// reads `Blocked` while `stage_held`, and `Running` again on `stage_admitted`.
pub(crate) fn fold_job(plan: &PlanGraph, lines: &[String]) -> Vec<NodeObservation> {
    fold_status(lines, plan.nodes.len())
}

/// Fold the raw status.jsonl lines into a per-node observation table. Each line
/// is a `StageEvent` JSON object keyed by topo `node_idx`. Last-write-wins for
/// the live status; terminal states are never downgraded by a later event.
fn fold_status(lines: &[String], n_nodes: usize) -> Vec<NodeObservation> {
    let mut obs = vec![NodeObservation::default(); n_nodes];
    for line in lines {
        let Ok(ev) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let kind = ev.get("kind").and_then(|k| k.as_str()).unwrap_or("");
        let Some(idx) = ev.get("node_idx").and_then(|v| v.as_u64()) else {
            continue;
        };
        let idx = idx as usize;
        let Some(o) = obs.get_mut(idx) else {
            continue;
        };
        // A terminal state is final — a stray later event can't revive it —
        // with one exception: a FAILED or KILLED node is reopened by a later
        // attempt. `plan resume` appends a new run of the plan to the same
        // status.jsonl, so a node that failed and was then re-run to
        // completion must read as done, not as the failure it recovered from.
        // A new attempt announces itself with `stage_begin` (re-executed) or
        // `stage_skipped` (served from cache); a stray `stage_step` does not.
        let terminal = o.status.map(NodeStatus::is_terminal).unwrap_or(false);
        let reattempt = matches!(kind, "stage_begin" | "stage_skipped")
            && matches!(o.status, Some(NodeStatus::Failed | NodeStatus::Killed));
        let terminal = terminal && !reattempt;
        let at_ms = ev.get("at_ms").and_then(Value::as_u64);
        match kind {
            "stage_begin" => {
                if let Some(h) = ev.get("input_hash").and_then(|v| v.as_str()) {
                    o.input_hash = Some(h.to_string());
                }
                if !terminal {
                    o.status = Some(NodeStatus::Running);
                    o.begin_at_ms = at_ms.or(o.begin_at_ms);
                }
            }
            "stage_step" | "stage_retrying" => {
                if !terminal {
                    o.status = Some(NodeStatus::Running);
                }
                // A usage sample is drawn from no line marked restricted
                // (G2): the queue's observed usage leaves the box.
                if kind == "stage_step"
                    && !blut_types::trust::line_marked_restricted(&ev)
                    && let Some(update) = ev.get("update")
                {
                    o.last_telemetry = Some(update.clone());
                }
            }
            "telemetry" => {
                if !blut_types::trust::line_marked_restricted(&ev) {
                    o.last_telemetry = Some(ev.clone());
                }
            }
            "stage_held" => {
                if !terminal {
                    o.status = Some(NodeStatus::Blocked);
                    o.holds = ev
                        .get("hold")
                        .cloned()
                        .and_then(|h| serde_json::from_value(h).ok())
                        .unwrap_or_default();
                }
            }
            "stage_admitted" => {
                if !terminal {
                    o.status = Some(NodeStatus::Running);
                    o.holds.clear();
                    o.grant = ev
                        .get("grant")
                        .cloned()
                        .and_then(|g| serde_json::from_value(g).ok());
                    o.admit_at_ms = at_ms;
                }
            }
            "stage_paused" => {
                if !terminal {
                    o.status = Some(NodeStatus::Paused);
                }
            }
            "stage_resumed" => {
                if !terminal {
                    o.status = Some(NodeStatus::Running);
                }
            }
            "stage_upstream_failed" if !terminal => {
                o.status = Some(NodeStatus::UpstreamFailed);
                o.end_at_ms = at_ms;
            }
            "stage_placed" => {
                if let Some(host) = ev.get("host").and_then(Value::as_str) {
                    o.host = Some(host.to_string());
                }
                if let Some(node) = ev.get("node").and_then(Value::as_str) {
                    o.node = Some(node.to_string());
                }
            }
            "stage_blocked" => {
                if !terminal {
                    o.status = Some(NodeStatus::Blocked);
                }
            }
            // The terminal arms are ALSO `!terminal`-guarded → FIRST terminal
            // wins; a duplicate/late terminal event (log replay, rotation) can't
            // downgrade a node (e.g. a stray stage_skipped flipping Done→Skipped).
            "stage_end" if !terminal => {
                o.status = Some(NodeStatus::Done);
                o.end_at_ms = at_ms;
                if let Some(h) = ev.get("content_id").and_then(|v| v.as_str()) {
                    o.output_hash = Some(h.to_string());
                }
                if let Some(d) = ev.get("elapsed").and_then(dur_secs) {
                    o.elapsed_secs = Some(d);
                }
            }
            "stage_skipped" if !terminal => {
                o.status = Some(NodeStatus::Skipped);
                o.cache_hit = true;
                o.end_at_ms = at_ms;
                if let Some(h) = ev.get("content_id").and_then(|v| v.as_str()) {
                    o.output_hash = Some(h.to_string());
                }
            }
            "stage_failed" if !terminal => {
                // Same split as the HPO leaderboard: a control-kill / plan-cancel
                // carries a "cancelled…" string; anything else is a real crash.
                let err = ev.get("error").and_then(|e| e.as_str()).unwrap_or("");
                o.status = Some(if err.to_ascii_lowercase().contains("cancel") {
                    NodeStatus::Killed
                } else {
                    NodeStatus::Failed
                });
                o.end_at_ms = at_ms;
            }
            "stage_pruned" if !terminal => {
                o.status = Some(NodeStatus::NotSelected);
            }
            _ => {}
        }
    }
    obs
}

/// Build the graph snapshot for `job_id`: read `plan.json` (structure),
/// `status.jsonl` (status), and `hpo.json` (optional trial attribution).
pub fn graph_snapshot(job_id: &str) -> Result<GraphSnapshot, String> {
    let job_dir = crate::paths::job_dir(job_id).map_err(|e| format!("job dir: {e}"))?;
    let plan = PlanGraph::read_from(&job_dir)
        .ok_or_else(|| format!("job '{job_id}' has no plan.json (pre-v0.20 run?)"))?;
    let n = plan.nodes.len();
    let lines = crate::jobs::read_status_lines(job_id).unwrap_or_default();
    let obs = fold_job(&plan, &lines);

    // Optional HPO attribution: trial-of-topo → overlay per node. Index the
    // trials by id ONCE (O(trials)) so the per-node lookup is O(1) — a linear
    // scan per node would be O(nodes × trials), a cliff for large sweeps.
    let hpo = crate::hpo::HpoManifest::read_from(&job_dir);
    let trial_index: std::collections::HashMap<u32, &crate::hpo::TrialRec> = hpo
        .as_ref()
        .map(|m| m.trials.iter().map(|r| (r.trial_id, r)).collect())
        .unwrap_or_default();
    let hpo_for = |idx: usize| -> Option<HpoNodeInfo> {
        let m = hpo.as_ref()?;
        let t = (*m.trial_of_topo.get(idx)?)?;
        let rec = trial_index.get(&t)?;
        Some(HpoNodeInfo {
            trial_id: t,
            overlay: rec.overlay.clone(),
        })
    };

    // Predecessor adjacency in topo indices (idx == topo position).
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &plan.edges {
        if e.to < n && e.from < n {
            preds[e.to].push(e.from);
        }
    }
    for gate in &plan.condition_gates {
        if gate.target < n && gate.condition < n {
            preds[gate.target].push(gate.condition);
        }
    }

    // Derive a concrete status for every node. plan.nodes are in topo order
    // (ascending idx), so a node's predecessors are resolved before it — the
    // Ready/Pending/Pruned derivation can read already-decided predecessors.
    let mut status: Vec<NodeStatus> = vec![NodeStatus::Pending; n];
    for node in &plan.nodes {
        let i = node.idx;
        if i >= n {
            continue;
        }
        status[i] = match obs[i].status {
            Some(s) => s,
            None => {
                // Unobserved: a bad predecessor prunes it; all-good preds make it
                // Ready; otherwise it is still waiting (Pending). A root with no
                // preds and no events is Ready (it simply hasn't started).
                if preds[i].iter().any(|&p| status[p].is_terminal_bad()) {
                    NodeStatus::Pruned
                } else if preds[i]
                    .iter()
                    .any(|&p| status[p] == NodeStatus::NotSelected)
                {
                    NodeStatus::NotSelected
                } else if preds[i].iter().all(|&p| status[p].is_terminal_good()) {
                    NodeStatus::Ready
                } else {
                    NodeStatus::Pending
                }
            }
        };
    }

    let nodes = plan
        .nodes
        .iter()
        .map(|pn| {
            let i = pn.idx;
            let o = obs.get(i).cloned().unwrap_or_default();
            GraphNode {
                idx: i,
                stage_name: pn.stage_name.clone(),
                status: status[i],
                args_summary: pn.args_summary.clone(),
                input_hash: o.input_hash,
                output_hash: o.output_hash,
                elapsed_secs: o.elapsed_secs,
                cache_hit: o.cache_hit,
                hpo: hpo_for(i),
                held_by: o.holds.first().map(ToString::to_string),
                host: o.host,
            }
        })
        .collect();

    Ok(GraphSnapshot {
        job: job_id.to_string(),
        name: plan.name,
        nodes,
        edges: plan.edges,
        condition_gates: plan.condition_gates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lines(evs: &[Value]) -> Vec<String> {
        evs.iter().map(|v| v.to_string()).collect()
    }

    /// One status line exactly as the writer emits it, stamped at `at_ms`.
    fn written(event: crate::framework::status::StageEvent, at_ms: u64) -> String {
        serde_json::to_string(
            &crate::framework::status::HostedEvent::new(None, event).with_at_ms(at_ms),
        )
        .unwrap()
    }

    #[test]
    fn fold_follows_begin_held_admitted_end() {
        use crate::framework::status::StageEvent;
        use blut_types::admission::{HoldKind, HoldReason, NodeResources};
        let hold = vec![
            HoldReason::new("load", HoldKind::Ambient)
                .with_current(9.0)
                .with_limit("<=", 4.0),
        ];
        let begin = written(
            StageEvent::StageBegin {
                node_idx: 0,
                stage_name: "a".into(),
                input_hash: crate::framework::artifact::ContentHash::of_bytes(b""),
                input_content_ids: Vec::new(),
            },
            10,
        );
        let held = written(
            StageEvent::StageHeld {
                node_idx: 0,
                stage_name: "a".into(),
                hold: hold.clone(),
            },
            11,
        );
        let admitted = written(
            StageEvent::StageAdmitted {
                node_idx: 0,
                stage_name: "a".into(),
                waited_ms: 5,
                grant: Some(NodeResources::new().with_gpu_devices(vec![1])),
                profile: None,
            },
            16,
        );

        let o = fold_status(std::slice::from_ref(&begin), 1);
        assert_eq!(o[0].status, Some(NodeStatus::Running), "a begun node runs");
        assert_eq!(o[0].begin_at_ms, Some(10));

        let o = fold_status(&[begin.clone(), held.clone()], 1);
        assert_eq!(o[0].status, Some(NodeStatus::Blocked));
        assert_eq!(o[0].holds, hold);
        assert_eq!(o[0].begin_at_ms, Some(10), "a hold keeps the begin time");

        let o = fold_status(&[begin.clone(), held.clone(), admitted.clone()], 1);
        assert_eq!(o[0].status, Some(NodeStatus::Running));
        assert!(o[0].holds.is_empty(), "admission clears the holds");
        assert_eq!(o[0].admit_at_ms, Some(16));
        assert_eq!(
            o[0].grant.as_ref().map(|g| g.gpu_devices.clone()),
            Some(vec![1])
        );

        let end = lines(&[
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","content_id":"bb","elapsed":{"secs":1,"nanos":0},"at_ms":20}),
        ]);
        let mut all = vec![begin, held, admitted];
        all.extend(end);
        let o = fold_status(&all, 1);
        assert_eq!(o[0].status, Some(NodeStatus::Done));
        assert_eq!(o[0].end_at_ms, Some(20));
    }

    #[test]
    fn fold_pause_upstream_failed_and_placement_arms() {
        use crate::framework::status::StageEvent;
        let paused = written(
            StageEvent::StagePaused {
                node_idx: 0,
                stage_name: "a".into(),
                reason: Some("by hand".into()),
            },
            1,
        );
        let resumed = written(
            StageEvent::StageResumed {
                node_idx: 0,
                stage_name: "a".into(),
                paused_ms: 4,
            },
            5,
        );
        let upstream_failed = written(
            StageEvent::StageUpstreamFailed {
                node_idx: 1,
                stage_name: "b".into(),
                upstream_idx: 0,
            },
            7,
        );
        let placed = written(
            StageEvent::StagePlaced {
                node_idx: 2,
                stage_name: "c".into(),
                target: "ssh".into(),
                host: Some("worker-1".into()),
                node: None,
                profile: None,
            },
            8,
        );

        let o = fold_status(std::slice::from_ref(&paused), 3);
        assert_eq!(o[0].status, Some(NodeStatus::Paused));
        let o = fold_status(&[paused, resumed], 3);
        assert_eq!(o[0].status, Some(NodeStatus::Running));

        let late_begin = lines(&[json!({"kind":"stage_begin","node_idx":1,"stage_name":"b"})]);
        let o = fold_status(&[vec![upstream_failed], late_begin].concat(), 3);
        assert_eq!(o[1].status, Some(NodeStatus::UpstreamFailed), "terminal");
        assert_eq!(o[1].end_at_ms, Some(7));

        let o = fold_status(&[placed], 3);
        assert_eq!(o[2].host.as_deref(), Some("worker-1"));
        assert_eq!(o[2].status, None, "placement alone is no status");
    }

    #[test]
    fn fold_reads_lines_without_at_ms() {
        let l = lines(&[
            json!({"kind":"stage_begin","node_idx":0,"stage_name":"a"}),
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","content_id":"bb"}),
        ]);
        let o = fold_status(&l, 1);
        assert_eq!(o[0].status, Some(NodeStatus::Done));
        assert_eq!(o[0].begin_at_ms, None);
        assert_eq!(o[0].end_at_ms, None);
    }

    /// G2: a node's last usage sample (the queue's observed usage, which
    /// `/api/queue` shows) is drawn from no line marked restricted, nor from
    /// a `stage_step` forwarding an update marked so; the open sample
    /// before them stands.
    #[test]
    fn a_usage_sample_is_drawn_from_no_restricted_line() {
        let open = json!({"kind":"telemetry","telemetry":"gauge","name":"rss_bytes",
                          "value":2048.0,"node_idx":0,"at_ms":7});
        for marked in [
            json!({"kind":"telemetry","telemetry":"gauge","name":"rss_bytes",
                   "value":9999.0,"node_idx":0,"at_ms":8,"data_class":"restricted"}),
            json!({"kind":"stage_step","node_idx":0,"stage_name":"a",
                   "update":{"kind":"gpu_gauge","gpu_mem_mib":18000.0,"data_class":"restricted"}}),
            json!({"kind":"stage_step","node_idx":0,"stage_name":"a","data_class":1,
                   "update":{"kind":"gpu_gauge","gpu_mem_mib":18000.0}}),
        ] {
            let o = fold_status(&lines(&[open.clone(), marked.clone()]), 1);
            assert_eq!(o[0].last_telemetry.as_ref(), Some(&open), "{marked}");
        }
        let step = json!({"kind":"stage_step","node_idx":0,"stage_name":"a","data_class":"internal",
                          "update":{"kind":"gpu_gauge","gpu_mem_mib":18000.0}});
        let o = fold_status(&lines(&[open, step.clone()]), 1);
        assert_eq!(o[0].last_telemetry.as_ref(), step.get("update"));
    }

    #[test]
    fn fold_assigns_terminal_states() {
        let l = lines(&[
            json!({"kind":"stage_begin","node_idx":0,"stage_name":"a","input_hash":"aa"}),
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","content_id":"bb","elapsed":{"secs":3,"nanos":500000000}}),
            json!({"kind":"stage_skipped","node_idx":1,"stage_name":"b","invocation_key":"cc","content_id":"dd"}),
            json!({"kind":"stage_failed","node_idx":2,"stage_name":"c","error":"cancelled during stage"}),
            json!({"kind":"stage_failed","node_idx":3,"stage_name":"d","error":"Out of memory: Killed process 9"}),
            json!({"kind":"stage_pruned","node_idx":4,"stage_name":"e","reason":"condition false"}),
        ]);
        let o = fold_status(&l, 5);
        assert_eq!(o[0].status, Some(NodeStatus::Done));
        assert_eq!(o[0].output_hash.as_deref(), Some("bb"));
        assert_eq!(o[0].elapsed_secs, Some(3.5));
        assert_eq!(o[1].status, Some(NodeStatus::Skipped));
        assert!(o[1].cache_hit);
        assert_eq!(o[2].status, Some(NodeStatus::Killed), "cancel → killed");
        assert_eq!(o[3].status, Some(NodeStatus::Failed), "OOM-killer → failed");
        assert_eq!(o[4].status, Some(NodeStatus::NotSelected));
    }

    #[test]
    fn terminal_state_not_revived() {
        // A stray stage_step after stage_end must not flip Done back to Running.
        let l = lines(&[
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","output_hash":"x","elapsed":{"secs":1,"nanos":0}}),
            json!({"kind":"stage_step","node_idx":0,"stage_name":"a","update":{"loss":0.1}}),
        ]);
        let o = fold_status(&l, 1);
        assert_eq!(o[0].status, Some(NodeStatus::Done));
    }

    #[test]
    fn control_prune_is_terminal_and_not_revived() {
        let l = lines(&[
            json!({"kind":"stage_pruned","node_idx":0,"stage_name":"a","reason":"condition false"}),
            json!({"kind":"stage_begin","node_idx":0,"stage_name":"a","input_hash":"late"}),
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","output_hash":"late","elapsed":{"secs":1,"nanos":0}}),
        ]);
        let o = fold_status(&l, 1);
        assert_eq!(o[0].status, Some(NodeStatus::NotSelected));
        assert!(o[0].output_hash.is_none());
    }

    #[test]
    fn first_terminal_wins_over_later_terminal() {
        // A duplicate/late terminal event (log replay/rotation) must not
        // downgrade the node: FIRST terminal wins, metadata preserved.
        let l = lines(&[
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","content_id":"good","elapsed":{"secs":2,"nanos":0}}),
            json!({"kind":"stage_skipped","node_idx":0,"stage_name":"a","invocation_key":"zz"}),
            json!({"kind":"stage_failed","node_idx":0,"stage_name":"a","error":"boom"}),
        ]);
        let o = fold_status(&l, 1);
        assert_eq!(
            o[0].status,
            Some(NodeStatus::Done),
            "first terminal (Done) wins"
        );
        assert_eq!(o[0].output_hash.as_deref(), Some("good"));
        assert_eq!(o[0].elapsed_secs, Some(2.0));
        assert!(
            !o[0].cache_hit,
            "late stage_skipped must not flip cache_hit"
        );
    }

    /// `plan resume` appends a second attempt to the same status.jsonl. A
    /// node that failed and was then re-run to completion was shown as
    /// `failed` by `blut dag`, because the first terminal event won.
    #[test]
    fn a_resumed_node_that_succeeds_reads_done_not_failed() {
        let l = lines(&[
            json!({"kind":"stage_begin","node_idx":0,"stage_name":"a","input_hash":"i0"}),
            json!({"kind":"stage_end","node_idx":0,"stage_name":"a","content_id":"c0","elapsed":{"secs":1,"nanos":0}}),
            json!({"kind":"stage_begin","node_idx":1,"stage_name":"b","input_hash":"i1"}),
            json!({"kind":"stage_failed","node_idx":1,"stage_name":"b","error":"boom"}),
            // the resume: node 0 is a cache hit, node 1 re-runs and succeeds
            json!({"kind":"stage_skipped","node_idx":0,"stage_name":"a","invocation_key":"k0"}),
            json!({"kind":"stage_begin","node_idx":1,"stage_name":"b","input_hash":"i1"}),
            json!({"kind":"stage_end","node_idx":1,"stage_name":"b","content_id":"c1","elapsed":{"secs":2,"nanos":0}}),
            // a stray duplicate failure after success still cannot downgrade
            json!({"kind":"stage_failed","node_idx":1,"stage_name":"b","error":"late"}),
        ]);
        let o = fold_status(&l, 2);
        assert_eq!(o[0].status, Some(NodeStatus::Done), "first success kept");
        assert_eq!(o[1].status, Some(NodeStatus::Done), "recovered node");
        assert_eq!(o[1].output_hash.as_deref(), Some("c1"));
        // A resume served from cache also reopens the failed node.
        let cached = lines(&[
            json!({"kind":"stage_failed","node_idx":0,"stage_name":"a","error":"boom"}),
            json!({"kind":"stage_skipped","node_idx":0,"stage_name":"a","invocation_key":"k"}),
        ]);
        assert_eq!(fold_status(&cached, 1)[0].status, Some(NodeStatus::Skipped));
        // A stray step after a failure is not a new attempt.
        let stray = lines(&[
            json!({"kind":"stage_failed","node_idx":0,"stage_name":"a","error":"boom"}),
            json!({"kind":"stage_step","node_idx":0,"stage_name":"a","update":{"loss":1.0}}),
        ]);
        assert_eq!(fold_status(&stray, 1)[0].status, Some(NodeStatus::Failed));
    }

    #[test]
    fn legacy_logical_hash_is_not_reported_as_content_identity() {
        let l = lines(&[json!({
            "kind":"stage_end",
            "node_idx":0,
            "stage_name":"legacy",
            "output_hash":"logical-only",
            "elapsed":{"secs":1,"nanos":0}
        })]);
        let o = fold_status(&l, 1);
        assert_eq!(o[0].status, Some(NodeStatus::Done));
        assert!(o[0].output_hash.is_none());
    }

    #[test]
    fn legacy_skipped_invocation_is_not_reported_as_content_identity() {
        let l = lines(&[json!({
            "kind":"stage_skipped",
            "node_idx":0,
            "stage_name":"legacy_cached",
            "cache_key":"invocation-only"
        })]);
        let o = fold_status(&l, 1);
        assert_eq!(o[0].status, Some(NodeStatus::Skipped));
        assert!(o[0].cache_hit);
        assert!(o[0].output_hash.is_none());
    }

    #[test]
    fn summarize_args_compacts_scalars_only() {
        let s = summarize_args(&json!({"lr":0.1,"epochs":10,"nested":{"x":1},"tag":"run"}));
        assert!(s.contains("lr=0.1"));
        assert!(s.contains("epochs=10"));
        assert!(s.contains("tag=run"));
        assert!(!s.contains("nested"), "nested objects elided");
    }

    #[test]
    fn plan_graph_condition_gates_are_backward_compatible() {
        let old = json!({
            "name": "old",
            "nodes": [],
            "edges": []
        });
        let graph: PlanGraph = serde_json::from_value(old).unwrap();
        assert!(graph.condition_gates.is_empty());
        assert!(
            serde_json::to_value(graph)
                .unwrap()
                .get("condition_gates")
                .is_none(),
            "empty condition metadata stays absent from the persisted format"
        );
    }

    #[test]
    fn plan_graph_condition_gates_round_trip_separately_from_data_edges() {
        let graph = PlanGraph {
            name: "conditional".into(),
            nodes: Vec::new(),
            edges: vec![PlanGraphEdge { from: 0, to: 1 }],
            condition_gates: vec![PlanGraphConditionGate {
                condition: 1,
                target: 2,
                when: true,
            }],
        };

        let value = serde_json::to_value(&graph).unwrap();
        assert_eq!(value["edges"], json!([{"from": 0, "to": 1}]));
        assert_eq!(
            value["condition_gates"],
            json!([{"condition": 1, "target": 2, "when": true}])
        );
        let decoded: PlanGraph = serde_json::from_value(value).unwrap();
        assert_eq!(decoded.condition_gates, graph.condition_gates);
    }

    #[test]
    fn graph_snapshot_condition_gates_are_backward_compatible() {
        let old = json!({
            "job": "job-1",
            "name": "old",
            "nodes": [],
            "edges": []
        });
        let snapshot: GraphSnapshot = serde_json::from_value(old).unwrap();
        assert!(snapshot.condition_gates.is_empty());
        assert!(
            serde_json::to_value(snapshot)
                .unwrap()
                .get("condition_gates")
                .is_none()
        );
    }
}
