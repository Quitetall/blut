// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Custody: a clinical, restricted or unparseable tenant never reaches a
//! remote sink, and is not even linked to one; a loopback sink is allowed.
#![cfg(unix)]

mod support;

use blut_track::sinks::{Boundary, Custody, DeliverError, deliver};
use serde_json::json;
use support::{Fixture, Stub};

/// An off-box URL. TEST-NET-1: nothing is ever there, and custody refuses
/// before any connection is tried.
const REMOTE: &str = "http://192.0.2.1:9";

fn config(fx: &Fixture, stub: &Stub) -> blut_track::TrackConfig {
    fx.config(
        &[("remote", REMOTE), ("local", &stub.url)],
        "\n[[track.route]]\nname = \"all\"\nsinks = [\"remote\", \"local\"]\n",
    )
}

#[test]
fn restricted_and_unparseable_tenants_never_reach_a_remote_sink() {
    let stub = Stub::start();
    let fx = Fixture::new();
    for (job, tenant) in [
        ("J-clinical", "clinical/prod"),
        ("J-restricted", "Restricted"),
        ("J-unparseable", "a/b/c"),
        ("J-spaced", " research"),
    ] {
        fx.ledger(&fx.started(job, tenant, json!({})));
        fx.point(job, 1, 1, json!({"loss": 1.0}));
    }
    let mut poller = fx.poller(config(&fx, &stub));
    let started = std::time::Instant::now();
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.refused, 4, "every remote pair refused");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "no connection to the remote sink was tried"
    );
    // Loopback is allowed: each run reached the local stub.
    assert_eq!(stub.lock().runs.len(), 4);
    // Links name only the local sink.
    let links = fx.links();
    assert_eq!(links.len(), 4);
    assert!(
        links.iter().all(|l| l.contains("--sink local ")),
        "{links:?}"
    );
    // The refusal is remembered, and polls again stay refused.
    let report = fx.poll(&mut poller);
    assert_eq!(report.refused, 4);
    let state = blut_track::state::State::load(&fx.state).unwrap().unwrap();
    let refused: Vec<_> = state
        .entries
        .values()
        .filter(|e| e.refused.is_some())
        .map(|e| (e.sink.as_str(), e.external_id.is_none()))
        .collect();
    assert_eq!(refused, vec![("remote", true); 4]);
}

/// A research run whose launch read restricted data: the engine recorded a
/// Restricted custody in its job directory, and the remote sink gets
/// nothing, its tenant notwithstanding; the loopback sink still does.
#[test]
fn a_restricted_custody_marker_keeps_a_research_run_off_a_remote_sink() {
    let stub = Stub::start();
    let fx = Fixture::new();
    for (job, marker) in [("J-tainted", "restricted"), ("J-garbled", "bogus")] {
        fx.ledger(&fx.started(job, "research", json!({})));
        fx.point(job, 1, 1, json!({"loss": 1.0}));
        std::fs::write(
            fx.jobs.join(job).join(blut_types::trust::CUSTODY_MARKER),
            marker,
        )
        .unwrap();
    }
    let mut poller = fx.poller(config(&fx, &stub));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.refused, 2, "both remote pairs refused");
    assert_eq!(stub.lock().runs.len(), 2, "the loopback sink still mirrors");
}

/// A run whose job directory has no custody marker was mirrored off the
/// box: a missing marker read as Internal, for a job minted after the marker
/// cutover (hpo and k8s launches wrote none) and for every job minted before
/// it, whatever it read. So was a run whose job directory names another
/// tenant than its ledger. A legacy run whose custody the engine recorded
/// is mirrored.
#[test]
fn a_run_missing_a_custody_marker_stays_off_a_remote_sink() {
    use blut_types::trust::{CUSTODY_MARKER, TENANT_MARKER};
    let fx = Fixture::new();
    let new = "20261223-120000-000000001";
    let other = "20261223-130000-000000001";
    let old = "20261201-120000-000000001";
    let judged = "20261201-130000-000000001";
    for job in [new, other, old, judged] {
        fx.ledger(&fx.started(job, "research", json!({})));
        fx.point(job, 1, 1, json!({"loss": 1.0}));
    }
    std::fs::remove_file(fx.jobs.join(new).join(CUSTODY_MARKER)).unwrap();
    std::fs::remove_file(fx.jobs.join(old).join(CUSTODY_MARKER)).unwrap();
    std::fs::write(fx.jobs.join(other).join(TENANT_MARKER), "shared").unwrap();
    let mut poller = fx.poller(fx.config(
        &[("remote", "http://blut-track-test.invalid")],
        "\n[[track.route]]\nname = \"all\"\nsinks = [\"remote\"]\n",
    ));
    let report = fx.poll(&mut poller);
    assert_eq!(report.refused, 3, "{:?}", report.errors);
    // The judged legacy run passed custody: it tried, and the host does not
    // exist.
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert!(report.errors[0].starts_with(judged), "{:?}", report.errors);
}

#[test]
fn a_research_tenant_passes_custody_for_a_remote_sink() {
    let fx = Fixture::new();
    fx.ledger(&fx.started("J", "research", json!({})));
    let mut poller = fx.poller(fx.config(
        &[("remote", "http://blut-track-test.invalid")],
        "\n[[track.route]]\nname = \"all\"\nsinks = [\"remote\"]\n",
    ));
    let report = fx.poll(&mut poller);
    assert_eq!(report.refused, 0);
    assert_eq!(
        report.errors.len(),
        1,
        "it tried, and the host does not exist"
    );
    assert!(!report.errors[0].contains("custody"), "{:?}", report.errors);
}

/// The chokepoint itself: a refused call never runs.
#[test]
fn deliver_refuses_before_the_sink_is_called() {
    let mut sink =
        blut_track::sinks::mlflow::MlflowSink::new("remote", REMOTE, None, "blut").unwrap();
    assert_eq!(blut_track::sinks::Sink::boundary(&sink), Boundary::OffBox);
    let mut called = false;
    let result: Result<(), DeliverError> =
        deliver(&mut sink, &Custody::of_tenant("clinical"), |_, _| {
            called = true;
            Ok(())
        });
    assert_eq!(result, Err(DeliverError::Refused));
    assert!(!called);
    let mut local =
        blut_track::sinks::mlflow::MlflowSink::new("local", "http://127.0.0.1:1", None, "blut")
            .unwrap();
    let result: Result<(), DeliverError> =
        deliver(&mut local, &Custody::of_tenant("clinical"), |_, _| {
            called = true;
            Ok(())
        });
    assert_eq!(result, Ok(()));
    assert!(called, "loopback is allowed");
}
