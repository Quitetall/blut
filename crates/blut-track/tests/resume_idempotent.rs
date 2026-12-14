// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! No point is sent twice: a crash between a batch and its cursor, a lost
//! state, and a `plan resume` attempt that continues the same tracker run.
#![cfg(unix)]

mod support;

use std::collections::BTreeMap;

use serde_json::json;
use support::{Fixture, Stub};

const JOB: &str = "20261210-120000-1";

fn route_all() -> &'static str {
    "\n[[track.route]]\nname = \"all\"\nsinks = [\"lab\"]\n"
}

/// Each (key, step) the stub holds, with how often.
fn counts(stub: &Stub) -> BTreeMap<(String, i64), usize> {
    let mut out = BTreeMap::new();
    for run in &stub.lock().runs {
        for p in &run.metrics {
            *out.entry((p.key.clone(), p.step)).or_insert(0) += 1;
        }
    }
    out
}

#[test]
fn a_crash_between_a_batch_and_its_cursor_sends_no_duplicates() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    for seq in 1..=1500u64 {
        fx.point(JOB, seq, seq as i64, json!({"loss": 1.0, "acc": 0.5}));
    }
    let config = fx.config(&[("lab", &stub.url)], route_all());
    // The process dies right after the sink accepted the first metric batch.
    let mut seen = 0;
    let mut crashing = fx.poller(config.clone()).after_send(Box::new(move |_| {
        seen += 1;
        // The hook runs for track-file batches: this is the first one.
        if seen == 1 {
            Err("crash".into())
        } else {
            Ok(())
        }
    }));
    let err = crashing
        .poll_once(&blut_track::PollOptions::new())
        .unwrap_err();
    assert_eq!(err, "crash");
    drop(crashing);
    let landed: usize = stub.lock().runs[0].metrics.len();
    assert!(landed > 0 && landed < 3000, "{landed}");

    // A new process: same state, cursor before the batch that landed.
    let mut poller = fx.poller(config);
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let counts = counts(&stub);
    assert_eq!(counts.len(), 3000, "every (key, step) once");
    assert!(counts.values().all(|n| *n == 1), "no duplicates");
    assert_eq!(stub.lock().runs.len(), 1);
    assert_eq!(fx.links().len(), 1);
}

#[test]
fn a_lost_state_resumes_from_the_tracker() {
    let stub = Stub::start();
    let fx = Fixture::new();
    fx.ledger(&fx.started(JOB, "research", json!({})));
    fx.params(JOB, json!({"lr": 0.1}));
    for seq in 1..=10u64 {
        fx.point(JOB, seq, seq as i64, json!({"loss": 1.0}));
    }
    let config = fx.config(&[("lab", &stub.url)], route_all());
    fx.poll(&mut fx.poller(config.clone()));
    // The link the stub blut "recorded" is in the experiment ledger.
    fx.exp_ledger(&json!({
        "kind": "tracker_linked", "schema": "blut.exp-ledger/v1", "tenant": "research",
        "at_unix": 1, "run_uid": JOB, "root_run_uid": JOB, "sink": "lab",
        "sink_kind": "mlflow", "external_id": "run1",
    }));
    std::fs::remove_dir_all(&fx.state).unwrap();
    for seq in 11..=12u64 {
        fx.point(JOB, seq, seq as i64, json!({"loss": 1.0}));
    }
    let report = fx.poll(&mut fx.poller(config));
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let counts = counts(&stub);
    assert_eq!(counts.len(), 12);
    assert!(counts.values().all(|n| *n == 1));
    let s = stub.lock();
    assert_eq!(s.runs.len(), 1);
    assert_eq!(s.count("runs/create"), 1);
    assert_eq!(s.runs[0].params.len(), 1, "params are not sent again");
}

#[test]
fn a_resumed_attempt_continues_the_same_mlflow_run() {
    let stub = Stub::start();
    let fx = Fixture::new();
    let config = fx.config(&[("lab", &stub.url)], route_all());
    let mut poller = fx.poller(config);
    fx.ledger(&fx.started(JOB, "research", json!({})));
    for seq in 1..=5u64 {
        fx.point(JOB, seq, seq as i64 * 100, json!({"loss": 1.0}));
    }
    fx.ledger(&fx.ended(JOB, "failed"));
    fx.poll(&mut poller);
    assert_eq!(stub.lock().runs[0].status, "FAILED");

    // `plan resume`: attempt 2 of the same job, from the step-300 checkpoint.
    let a2 = format!("{JOB}~a2");
    fx.ledger(&fx.resumed(JOB, 2));
    for (seq, step) in [(6u64, 300i64), (7, 400), (8, 500), (9, 600), (10, 700)] {
        fx.point(JOB, seq, step, json!({"loss": 0.5}));
    }
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    {
        let s = stub.lock();
        assert_eq!(s.runs.len(), 1, "one tracker run for every attempt");
        let run = &s.runs[0];
        assert_eq!(run.status, "RUNNING");
        assert_eq!(run.tags["blut.attempt_run_uid"], a2);
        assert_eq!(run.tags["blut.attempt"], "2");
    }
    fx.ledger(&fx.ended(&a2, "completed"));
    fx.poll(&mut poller);
    let s = stub.lock();
    let run = &s.runs[0];
    assert_eq!(run.statuses, vec!["FAILED", "RUNNING", "FINISHED"]);
    let steps: Vec<i64> = run.metrics.iter().map(|p| p.step).collect();
    assert_eq!(
        steps,
        vec![100, 200, 300, 400, 500, 600, 700],
        "steps at or below the tracker's latest are skipped"
    );
    assert_eq!(s.count("runs/create"), 1);
    drop(s);
    // The link was recorded once, by the first attempt.
    assert_eq!(fx.links().len(), 1);
}
