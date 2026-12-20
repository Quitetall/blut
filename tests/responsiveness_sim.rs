// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Presence end to end, simulated (S2c-tick-freeze, docs/HOST_SCHEDULING.md):
//! readings flip mid-run through the `loginctl` stand-in and PSI files, the
//! presence tick (`blut queue tick`) writes `presence.json`, and the ledger's
//! envelope and the freezer follow. Shares tests/fixtures/presence_tick/.
//! Linux only: shims, flock and PSI.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use blut_types::admission::{HoldKind, QueueClass};
use blut_types::sched::TicketMeta;
use harness::{Sandbox, broker, now_ms, tick};

/// The present profile caps batch work at one GPU; away caps nothing. The
/// GPU is the envelope's only admission cap since PT-CAP (CPU and RAM are
/// participation caps on BLUT's slice, tests/participation_caps.rs).
const PROFILES: &str = "[presence.profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n";

/// A batch ticket needing `gpu`, preemptible (PT-GPU): the profiles cap GPUs
/// while present only, so GPU work that cannot checkpoint would be refused.
fn gpu_query(job: &str, gpu: &str) -> blut::broker::host_admission::AdmissionQuery {
    harness::query(job, QueueClass::Batch, gpu, false)
        .with_meta(TicketMeta::new().with_preemptible(true))
}

/// The sandbox's broker.toml with two GPUs of capacity and `PROFILES`.
fn with_profiles() -> String {
    let text = broker(&[("classes", "[]")], PROFILES);
    let cpu_only = "capacity = { cpu = 32, ram = \"64G\" }";
    assert!(text.contains(cpu_only), "{text}");
    text.replace(
        cpu_only,
        "capacity = { cpu = 32, ram = \"64G\", gpu = 2 }\nlegacy_gpu_lock = false",
    )
}

fn presence_held(
    ledger: &std::sync::Arc<dyn blut::broker::host_admission::HostAdmission>,
    q: &blut::broker::host_admission::AdmissionQuery,
) -> Option<blut::broker::host_admission::HostLease> {
    match harness::poll(ledger, q) {
        Ok(lease) => Some(lease),
        Err(_) => {
            let entries = blut::broker::ledger::queue_entries().unwrap();
            let ticket = entries.iter().find(|e| e.job_id == q.job_id).unwrap();
            assert!(
                ticket.holds.iter().any(|h| h.kind == HoldKind::Presence),
                "held, but not by presence: {:?}",
                ticket.holds
            );
            None
        }
    }
}

/// The owner leaves mid-run: within two polls after the next tick, the
/// held batch ticket gets the away profile's capacity; when they come back
/// the next one is held again.
#[test]
fn a_mid_run_readings_flip_moves_capacity_between_profiles_within_two_polls() {
    let sb = Sandbox::new(&with_profiles());
    tick();
    assert_eq!(sb.presence()["state"], "present");
    let ledger = sb.ledger();
    let q = gpu_query("wide", "gpu=2");
    assert!(presence_held(&ledger, &q).is_none(), "capped while present");

    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    let lease = (0..2).find_map(|_| presence_held(&ledger, &q));
    let lease = lease.expect("admitted within 2 polls of the flip");

    sb.present();
    tick();
    assert_eq!(sb.presence()["state"], "present");
    let q2 = gpu_query("wide-2", "gpu=2");
    assert!(
        (0..2).all(|_| presence_held(&ledger, &q2).is_none()),
        "capped again while present"
    );
    drop(lease);
}

/// Hot session CPU pressure freezes the busiest freezable batch node; the
/// owner leaving thaws it.
#[test]
fn hot_session_cpu_freezes_the_largest_freezable_batch_node_and_away_thaws_it() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let leases = vec![
        sb.lease(&ledger, "light", QueueClass::Batch, "cpu=1", true, 1_000),
        sb.lease(&ledger, "heavy", QueueClass::Batch, "cpu=1", true, 900_000),
        sb.lease(&ledger, "ci", QueueClass::Ci, "cpu=1", false, 9_000_000),
    ];
    tick();
    assert!(sb.calls_of("freeze").is_empty(), "calm: nothing frozen");
    // The light node becomes the busier one since the last sample.
    sb.set_cpu("light", 5_000_000);
    sb.set_cpu("heavy", 1_000_000);
    sb.pressure("cpu", 60.0);
    tick();
    assert!(sb.frozen("light"), "the busiest since the last sample");
    assert!(!sb.frozen("heavy") && !sb.frozen("ci"));
    sb.away();
    tick();
    assert!(!sb.frozen("light"));
    assert_eq!(sb.presence()["state"], "away");
    assert_eq!(sb.presence()["frozen"], 0);
    drop(leases);
}

#[test]
fn hot_io_and_hot_memory_pressure_freeze_nothing() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 1_000);
    for resource in ["io", "memory"] {
        sb.pressure(resource, 95.0);
        tick();
        tick();
        sb.pressure(resource, 0.0);
    }
    assert!(sb.calls_of("freeze").is_empty(), "{:?}", sb.calls());
    assert!(sb.events("presence_freeze").is_empty());
    drop(lease);
}

/// An away override that has ended no longer counts: the state is the
/// tick's, present, and the present profile caps admission again.
#[test]
fn an_expired_override_reads_as_present() {
    let sb = Sandbox::new(&with_profiles());
    let now = now_ms();
    std::fs::write(
        sb.admission().join("presence_override.json"),
        serde_json::to_vec(&serde_json::json!({
            "schema": "blut.presence-override/v1",
            "state": "away",
            "set_unix_ms": now - 120_000,
            "until_unix_ms": now - 60_000,
            "by": "owner@host",
            "source": "override",
        }))
        .unwrap(),
    )
    .unwrap();
    tick();
    let snap = blut::queue::snapshot_with(blut::queue::SnapshotOptions::new()).unwrap();
    let view = snap.presence.expect("[presence] is configured");
    assert_eq!(view.state.as_str(), "present");
    assert_eq!(view.profile.as_str(), "present");
    let ledger = sb.ledger();
    let q = gpu_query("wide", "gpu=2");
    assert!(presence_held(&ledger, &q).is_none());
}

/// Inside the hysteresis band nothing flaps: idle between `busy_idle_secs`
/// and `away_idle_secs` keeps present, one bump while away is not a return,
/// and pressure that is hot for single ticks never freezes with
/// `hot_ticks = 2`.
#[test]
fn no_flapping_inside_the_hysteresis_band() {
    let text = broker(&[], "")
        .replace("confirm_ticks = 1", "confirm_ticks = 2")
        .replace("hot_ticks = 1", "hot_ticks = 2");
    let sb = Sandbox::new(&text);
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 1_000);
    tick();
    assert_eq!(sb.presence()["state"], "present");
    for (i, idle) in [120, 400, 899, 61].into_iter().enumerate() {
        sb.idle_for(idle);
        sb.pressure("cpu", if i % 2 == 0 { 80.0 } else { 0.0 });
        tick();
        assert_eq!(sb.presence()["state"], "present", "idle {idle}s");
    }
    assert!(sb.calls_of("freeze").is_empty(), "single hot ticks froze");

    sb.pressure("cpu", 0.0);
    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    sb.present();
    tick();
    assert_eq!(sb.presence()["state"], "away", "one bump is not a return");
    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    drop(lease);
}
