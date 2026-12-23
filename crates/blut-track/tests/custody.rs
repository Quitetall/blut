// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Custody: a run reaches a remote sink only when its job's v2 record is
//! Open by `JobCustody::of_record`. A clinical, restricted or unparseable
//! tenant, a restricted record and a job without a v2 record never reach a
//! remote sink, and are not even linked to one; a loopback sink is allowed.
#![cfg(unix)]

mod support;

use blut_track::sinks::{Boundary, Custody, DeliverError, RunStatus, deliver_status};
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
/// Restricted v2 record, or revoked it later, and the remote sink gets
/// nothing, its tenant notwithstanding; the loopback sink still does.
#[test]
fn a_restricted_record_keeps_a_research_run_off_a_remote_sink() {
    use blut_types::trust::VerdictWord;
    let stub = Stub::start();
    let fx = Fixture::new();
    for job in ["J-tainted", "J-revoked"] {
        fx.ledger(&fx.started(job, "research", json!({})));
        fx.point(job, 1, 1, json!({"loss": 1.0}));
    }
    fx.custody("J-tainted", "research", VerdictWord::Restricted);
    let revoked = serde_json::to_string(&blut_types::trust::LogEntry::Revoked {
        at_unix: 2,
        epoch: 2,
        reasons: vec![blut_types::trust::Reason {
            code: blut_types::trust::ReasonCode::RestrictedRecord,
            origin: None,
            pointer: String::new(),
        }],
    })
    .unwrap();
    std::fs::write(
        fx.jobs
            .join("J-revoked")
            .join(blut_types::trust::CUSTODY_LOG),
        format!("{revoked}\n"),
    )
    .unwrap();
    let mut poller = fx.poller(config(&fx, &stub));
    let report = fx.poll(&mut poller);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    assert_eq!(report.refused, 2, "both remote pairs refused");
    assert_eq!(stub.lock().runs.len(), 2, "the loopback sink still mirrors");
}

/// A run whose job directory has no v2 custody record was mirrored off the
/// box: a missing marker read as Internal, for a job minted after the marker
/// cutover (hpo and k8s launches wrote none) and for every job minted before
/// it, whatever it read; and the word `internal` sufficed. So was a run
/// whose job directory names another tenant than its ledger. Only a run
/// whose job's v2 record is Open passes.
#[test]
fn a_run_without_a_v2_record_stays_off_a_remote_sink() {
    use blut_types::trust::{CUSTODY_MARKER, CUSTODY_RECORD, TENANT_MARKER};
    let fx = Fixture::new();
    let new = "20261223-120000-000000001";
    let other = "20261223-130000-000000001";
    let old = "20261201-120000-000000001";
    let worded = "20261201-130000-000000001";
    let open = "20261223-140000-000000001";
    for job in [new, other, old, worded, open] {
        fx.ledger(&fx.started(job, "research", json!({})));
        fx.point(job, 1, 1, json!({"loss": 1.0}));
    }
    for job in [new, old, worded] {
        std::fs::remove_file(fx.jobs.join(job).join(CUSTODY_RECORD)).unwrap();
    }
    std::fs::remove_file(fx.jobs.join(old).join(CUSTODY_MARKER)).unwrap();
    std::fs::write(fx.jobs.join(worded).join(CUSTODY_MARKER), "internal").unwrap();
    std::fs::write(fx.jobs.join(other).join(TENANT_MARKER), "shared").unwrap();
    let mut poller = fx.poller(fx.config(
        &[("remote", "http://blut-track-test.invalid")],
        "\n[[track.route]]\nname = \"all\"\nsinks = [\"remote\"]\n",
    ));
    let report = fx.poll(&mut poller);
    assert_eq!(report.refused, 4, "{:?}", report.errors);
    // The Open run passed custody: it tried, and the host does not exist.
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert!(report.errors[0].starts_with(open), "{:?}", report.errors);
    // No held run ran the sweep: the validation is fresh.
    assert!(fx.links().is_empty(), "{:?}", fx.links());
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
    let started = std::time::Instant::now();
    let result = deliver_status(
        &mut sink,
        &Custody::held(),
        "run1",
        RunStatus::Running,
        None,
    );
    assert_eq!(result, Err(DeliverError::Refused));
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "no connection to the remote sink was tried"
    );
}
