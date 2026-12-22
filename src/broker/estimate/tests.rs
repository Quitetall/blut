// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
use super::*;
use crate::framework::graph::{NodeObservation, NodeStatus};
use blut_types::admission::HoldKind;

use super::replay::node_state;
use blut_types::history::SampleOutcome;
use blut_types::queue::{JobQueueState, NodeQueueState, QueueJob, QueueNode};

/// [`AdmissionState::new`] with cpu and ram gated: these tests are about
/// capacity holds, which are off by default since 2026-12-19.
fn gated_state() -> AdmissionState {
    AdmissionState::new().with_admission(crate::config::broker::policy::AdmissionConfig::gate_all())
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
        .with_node(NodeProgress::new(0, "train", NodeState::paused("paused")).with_needs(pool(1)))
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
                    NodeProgress::new(0, "a", NodeState::waiting(NOW, vec![])).with_needs(pool(1)),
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
