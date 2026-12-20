// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The presence tick (S2c-tick-freeze, docs/HOST_SCHEDULING.md): which
//! running node `blut queue tick` freezes, how it holds `ledger.lock`, what
//! it thaws, that it runs one at a time, that a launch ticks on live
//! readings only, and `blut queue install-tick`.
//!
//! The pure victim table is in `broker::presence_tick`'s unit tests; these
//! cases drive the real CLI against real ledger leases, a `loginctl` and a
//! `systemctl` stand-in and PSI files, all in a temp dir
//! (tests/fixtures/presence_tick/). Linux only: shims, flock and PSI.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::time::{Duration, Instant};

use blut_types::admission::QueueClass;
use blut_types::sched::LeaseParentRef;
use harness::{Sandbox, blut, broker, tick};

#[test]
#[ignore = "child-process entry for the CLI cases"]
fn cli_child() {
    harness::child_main();
}

const CHILD: &str = "cli_child";

fn presence_origin(record: &serde_json::Value) -> bool {
    record["origin"]["kind"] == "presence"
}

// ── Victims ─────────────────────────────────────────────────────────────

/// Hot session CPU pressure while present freezes one node per tick, the
/// busiest eligible one, under `ledger.lock`; every other kind of node is
/// skipped however busy it is, and a person's pause is left alone.
#[test]
fn a_hot_tick_freezes_one_eligible_node_at_a_time_and_skips_the_rest() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    const HUGE: u64 = 1_000_000_000_000;
    let mut leases = vec![
        sb.lease(&ledger, "small", QueueClass::Batch, "cpu=1", true, 10),
        sb.lease(&ledger, "big", QueueClass::Batch, "cpu=1", true, 5_000),
        sb.lease(&ledger, "ci", QueueClass::Ci, "cpu=1", true, HUGE),
        sb.lease(
            &ledger,
            "inter",
            QueueClass::Interactive,
            "cpu=1",
            true,
            HUGE,
        ),
        sb.lease(&ledger, "plain", QueueClass::Batch, "cpu=1", false, HUGE),
        sb.lease(
            &ledger,
            "pooled",
            QueueClass::Batch,
            "cpu=1,pool=heavy",
            true,
            HUGE,
        ),
        sb.lease(&ledger, "manual", QueueClass::Batch, "cpu=1", true, HUGE),
        sb.lease(&ledger, "driver", QueueClass::Batch, "cpu=1", true, HUGE),
        sb.lease(&ledger, "legacy", QueueClass::Batch, "cpu=1", true, HUGE),
    ];
    // A nested launch under `driver`, itself freezable.
    let nested = harness::query("nested", QueueClass::Batch, "cpu=1", true)
        .with_parent(Some(LeaseParentRef::new("lease-x", "driver", 0)));
    leases.push(harness::admit(&ledger, &nested));
    sb.run_as_unit("nested", HUGE);
    // In process: a lease with no unit at all.
    leases.push(harness::admit(
        &ledger,
        &harness::query("inproc", QueueClass::Batch, "cpu=1", true),
    ));
    // A legacy heavy slot held inside `legacy`.
    let heavy = sb.path().join("xdg-runtime/heavy");
    std::fs::create_dir_all(heavy.join("held")).unwrap();
    let slot = heavy.join("heavy-slot1");
    let slot_file = std::fs::File::create(&slot).unwrap();
    slot_file.lock().unwrap();
    std::fs::write(
        heavy.join("held/legacy.0.4242"),
        format!("{}\n", slot.display()),
    )
    .unwrap();
    sb.manual_pause("manual");
    sb.pressure("cpu", 50.0);

    tick();
    let big = sb.pause_record("big").expect("big is paused");
    assert!(presence_origin(&big), "{big}");
    assert!(sb.frozen("big"));
    assert!(sb.pause_record("small").is_none(), "one victim per tick");
    let freezes = sb.calls_of("freeze");
    assert_eq!(freezes.len(), 1, "{freezes:?}");
    assert!(
        freezes[0].starts_with("freeze ledger=held|"),
        "the freeze runs under ledger.lock: {freezes:?}"
    );
    assert_eq!(sb.events("presence_freeze").len(), 1);

    tick();
    assert!(sb.frozen("small"), "the next tick takes the next one");

    tick();
    tick();
    for job in [
        "ci", "inter", "plain", "pooled", "driver", "nested", "legacy", "inproc",
    ] {
        assert!(sb.pause_record(job).is_none(), "{job} was paused");
        assert!(!sb.frozen(job), "{job} was frozen");
    }
    let manual = sb.pause_record("manual").expect("the person's pause stays");
    assert!(!presence_origin(&manual), "{manual}");
    assert_eq!(sb.calls_of("freeze").len(), 2);
    let none = sb.events("presence_no_victim");
    assert_eq!(none.len(), 1, "the futility guard writes it once: {none:?}");
    assert_eq!(none[0]["reason"], "none_eligible");
    let detail = &none[0]["detail"];
    for (job, why) in [
        ("ci/0", "class"),
        ("inter/0", "class"),
        ("plain/0", "not_freezable"),
        ("pooled/0", "pool"),
        ("driver/0", "nested_driver"),
        ("nested/0", "nested"),
        ("legacy/0", "legacy_slot"),
        ("inproc/0", "in_process"),
        ("manual/0", "paused"),
        ("big/0", "paused"),
    ] {
        assert_eq!(detail[job], why, "{job}: {detail}");
    }
    assert_eq!(sb.presence()["frozen"], 2);
    drop(slot_file);
    drop(leases);
}

#[test]
fn max_frozen_cooldown_and_min_run_secs_hold_a_freeze() {
    for (key, value, frozen, reason) in [
        ("max_frozen", "1", 1, "max_frozen"),
        ("cooldown_secs", "3600", 1, "cooldown"),
        ("min_run_secs", "3600", 0, "none_eligible"),
    ] {
        let sb = Sandbox::new(&broker(&[(key, value)], ""));
        let ledger = sb.ledger();
        let leases = vec![
            sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100),
            sb.lease(&ledger, "b", QueueClass::Batch, "cpu=1", true, 50),
        ];
        sb.pressure("cpu", 50.0);
        tick();
        tick();
        assert_eq!(sb.calls_of("freeze").len(), frozen, "{key}");
        let none = sb.events("presence_no_victim");
        assert_eq!(none.len(), 1, "{key}: {none:?}");
        assert_eq!(none[0]["reason"], reason, "{key}");
        if key == "min_run_secs" {
            assert_eq!(none[0]["detail"]["a/0"], "too_young", "{none:?}");
        }
        drop(leases);
    }
}

#[test]
fn hot_memory_and_io_pressure_freeze_nothing() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("memory", 99.0);
    sb.pressure("io", 99.0);
    for _ in 0..3 {
        tick();
    }
    assert!(sb.calls_of("freeze").is_empty(), "{:?}", sb.calls());
    assert!(sb.pause_record("a").is_none());
    assert_eq!(sb.presence()["state"], "present");
    drop(lease);
}

#[test]
fn without_a_self_test_this_boot_nothing_is_frozen() {
    let sb = Sandbox::new(&broker(&[], ""));
    sb.no_self_test();
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    tick();
    assert!(sb.calls_of("freeze").is_empty());
    assert!(sb.pause_record("a").is_none());
    let none = sb.events("presence_no_victim");
    assert_eq!(none.len(), 1);
    assert_eq!(none[0]["reason"], "selftest");
    assert!(
        !sb.calls().iter().any(|c| c.contains("--version")),
        "a presence freeze never runs the self-test"
    );
    drop(lease);
}

// ── Lock safety ─────────────────────────────────────────────────────────

/// With `ledger.lock` held elsewhere the tick gives up after two seconds,
/// freezing nothing.
#[test]
fn a_held_ledger_lock_makes_the_tick_freeze_nothing_within_two_seconds() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    let path = sb.admission().join("ledger.lock");
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .unwrap();
        file.lock().unwrap();
        held_tx.send(()).unwrap();
        let _ = done_rx.recv_timeout(Duration::from_secs(60));
        drop(file);
    });
    held_rx.recv().unwrap();
    std::thread::sleep(harness::TICK_GAP);
    let started = Instant::now();
    blut(&["queue", "tick"]).unwrap();
    let took = started.elapsed();
    done_tx.send(()).unwrap();
    holder.join().unwrap();
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(
        took >= Duration::from_secs(2),
        "waited for the lock: {took:?}"
    );
    assert!(sb.calls_of("freeze").is_empty(), "{:?}", sb.calls());
    assert!(sb.pause_record("a").is_none());
    drop(lease);
}

/// A freeze that hangs is given up after its three-second bound: the record
/// goes, the unit is thawed and `ledger.lock` is free again.
#[test]
fn a_hanging_freeze_returns_in_time_and_rolls_back() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    std::fs::write(sb.shim().join("freeze_hangs"), "").unwrap();
    std::thread::sleep(harness::TICK_GAP);
    let started = Instant::now();
    blut(&["queue", "tick"]).unwrap();
    let took = started.elapsed();
    assert!(took < Duration::from_secs(7), "3 s plus slack: {took:?}");
    assert!(sb.pause_record("a").is_none(), "the record is gone");
    let freezes = sb.calls_of("freeze");
    assert_eq!(freezes.len(), 1, "{:?}", sb.calls());
    assert!(freezes[0].starts_with("freeze ledger=held|"), "{freezes:?}");
    assert!(!sb.calls_of("thaw").is_empty(), "thawed: {:?}", sb.calls());
    let file = std::fs::File::open(sb.admission().join("ledger.lock")).unwrap();
    assert!(file.try_lock().is_ok(), "ledger.lock is free again");
    drop(file);
    let rolled = sb.events("presence_freeze");
    assert_eq!(rolled.len(), 1);
    assert_eq!(rolled[0]["rolled_back"], true);
    // The back-off: the next hot tick does not try again at once.
    std::fs::remove_file(sb.shim().join("freeze_hangs")).unwrap();
    tick();
    assert_eq!(sb.calls_of("freeze").len(), 1);
    drop(lease);
}

// ── Thaw ────────────────────────────────────────────────────────────────

/// Away thaws presence freezes only; a person's pause survives away, more
/// ticks and the overdue pass, though its expiry is long past.
#[test]
fn away_thaws_only_presence_freezes() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let leases = vec![
        sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100),
        sb.lease(&ledger, "manual", QueueClass::Batch, "cpu=1", true, 1),
    ];
    sb.manual_pause("manual");
    sb.pressure("cpu", 50.0);
    tick();
    assert!(sb.frozen("a"));
    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    assert!(!sb.frozen("a"), "{:?}", sb.calls());
    assert!(sb.pause_record("a").is_none());
    let thaws = sb.events("presence_thaw");
    assert_eq!(thaws.len(), 1);
    assert_eq!(thaws[0]["reason"], "away");
    tick();
    assert!(
        sb.pause_record("manual").is_some(),
        "a person's pause stays"
    );
    assert!(sb.frozen("manual"));
    assert_eq!(sb.events("presence_thaw").len(), 1);
    drop(leases);
}

/// A presence freeze past `max_freeze_secs` is thawed, never stopped, and
/// not frozen again at once.
#[test]
fn an_overdue_presence_freeze_is_thawed_and_never_stopped() {
    let text = broker(&[("max_freeze_secs", "1")], "");
    let sb = Sandbox::new(&text);
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    tick();
    assert!(sb.frozen("a"));
    std::thread::sleep(Duration::from_millis(600));
    tick();
    assert!(!sb.frozen("a"), "{:?}", sb.calls());
    assert!(sb.pause_record("a").is_none());
    let thaws = sb.events("presence_thaw");
    assert_eq!(thaws.len(), 1);
    assert_eq!(thaws[0]["reason"], "overdue");
    let calls = sb.calls();
    for verb in ["stop", "kill", "restart"] {
        assert!(sb.calls_of(verb).is_empty(), "{verb}: {calls:?}");
    }
    // Still hot and present: the refreeze back-off keeps it running.
    tick();
    assert!(!sb.frozen("a"));
    assert_eq!(sb.calls_of("freeze").len(), 1);
    drop(lease);
}

/// Calm pressure while present thaws, after `continue_idle_secs`.
#[test]
fn calm_pressure_while_present_thaws() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    tick();
    assert!(sb.frozen("a"));
    sb.pressure("cpu", 1.0);
    tick();
    assert!(!sb.frozen("a"));
    assert_eq!(sb.events("presence_thaw")[0]["reason"], "calm");
    drop(lease);
}

// ── Remote sessions ─────────────────────────────────────────────────────

/// A remote session as a Tailscale SSH session shows in logind: no TTY,
/// `IdleHint=no` and `IdleSinceHint=0`, which says nothing.
const TAILSCALE_SSH: &str = "Remote=yes\nState=active\nActive=yes\nIdleHint=no\n\
                             IdleSinceHint=0\nLockedHint=no\nTTY=\n";

fn ssh_on(tty: &std::path::Path) -> String {
    format!(
        "Remote=yes\nState=active\nActive=yes\nIdleHint=no\nIdleSinceHint=0\n\
         LockedHint=no\nTTY={}\n",
        tty.display()
    )
}

/// The host check of 2026-12-20: open SSH shells with no input for hours
/// kept the desktop present, so the away profile never applied. An idle
/// remote session, or one that shows no activity, leaves the owner away;
/// one with recent input on its TTY, or an `IdleSinceHint` inside
/// `remote_idle_secs`, is present.
#[test]
fn only_a_remote_session_with_recent_input_makes_the_machine_present() {
    let sb = Sandbox::new(&broker(&[], ""));
    sb.away();
    let idle_tty = sb.tty("pts-3", 3 * 3600);
    let idle_since_us = (harness::now_ms() - 2 * 3600 * 1000) * 1000;
    sb.remote_sessions(&[
        ("c135", TAILSCALE_SSH),
        ("c151", &ssh_on(&idle_tty)),
        (
            "c152",
            &format!(
                "Remote=yes\nState=active\nActive=yes\nIdleHint=yes\n\
                 IdleSinceHint={idle_since_us}\nLockedHint=no\nTTY=\n"
            ),
        ),
    ]);
    tick();
    let record = sb.presence();
    assert_eq!(record["state"], "away", "{record}");
    assert_eq!(record["readings"]["remote_sessions"], 3.0, "{record}");
    let idle = record["readings"]["remote_session_idle_secs"]
        .as_f64()
        .unwrap();
    assert!(
        (2.0 * 3600.0..2.0 * 3600.0 + 60.0).contains(&idle),
        "the latest input of the three: {idle}"
    );

    // Only the Tailscale shape: nothing shows activity, still away.
    sb.remote_sessions(&[("c135", TAILSCALE_SSH)]);
    tick();
    let record = sb.presence();
    assert_eq!(record["state"], "away", "{record}");
    assert!(
        record["readings"]["remote_session_idle_secs"]["missing"]
            .as_str()
            .is_some_and(|why| why.contains("no activity")),
        "{record}"
    );

    // Typing in one SSH shell: present at once.
    let busy_tty = sb.tty("pts-4", 5);
    sb.remote_sessions(&[("c135", TAILSCALE_SSH), ("c160", &ssh_on(&busy_tty))]);
    tick();
    let record = sb.presence();
    assert_eq!(record["state"], "present", "{record}");
    assert!(
        record["why"]
            .as_str()
            .is_some_and(|why| why.contains("remote session(s), input")),
        "{record}"
    );

    // remote_is_present = false ignores even the busy one.
    let text = broker(&[], "").replace("[presence]\n", "[presence]\nremote_is_present = false\n");
    std::fs::write(sb.path().join("broker.toml"), text).unwrap();
    tick();
    assert_eq!(sb.presence()["state"], "away", "{}", sb.presence());
}

// ── Single flight ───────────────────────────────────────────────────────

/// Two ticks at once, from two threads and then from two processes: one
/// runs (one `loginctl show-user`), the other does nothing.
#[test]
fn one_tick_at_a_time_across_threads_and_processes() {
    let sb = Sandbox::new(&broker(&[], ""));
    sb.slow_loginctl(true);
    std::thread::sleep(harness::TICK_GAP);
    let threads: Vec<_> = (0..2)
        .map(|_| std::thread::spawn(|| blut(&["queue", "tick"]).map_err(|e| format!("{e:#}"))))
        .collect();
    for t in threads {
        t.join().unwrap().unwrap();
    }
    assert_eq!(sb.loginctl_user_calls(), 1, "two threads");

    std::thread::sleep(Duration::from_millis(1200));
    let children: Vec<_> = (0..2)
        .map(|_| {
            let argv = serde_json::to_string(&["blut", "queue", "tick"]).unwrap();
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([CHILD, "--exact", "--ignored", "--test-threads=1"])
                .env(harness::CHILD_ARGS, argv)
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    assert_eq!(sb.loginctl_user_calls(), 2, "two processes: one more tick");
}

// ── Seams ───────────────────────────────────────────────────────────────

/// A `blut run` launch ticks in-process on live readings only: with
/// `$BLUT_LOGINCTL` set, the fake is never run, and `presence.json` says
/// `live`.
#[test]
fn a_launch_ticks_on_live_readings_and_never_runs_the_fake() {
    // No freezing here: the live readings are this host's.
    let text = broker(&[("classes", "[]")], "");
    let sb = Sandbox::new(&text);
    blut(&[
        "run",
        "--class",
        "batch",
        "--wait",
        "60s",
        "--",
        "/bin/sh",
        "-c",
        "sleep 1.5",
    ])
    .unwrap();
    assert_eq!(sb.loginctl_calls(), 0, "the fake loginctl ran");
    let presence = sb.presence();
    assert_eq!(presence["source"], "live", "{presence}");
    assert!(presence.get("seams").is_none(), "{presence}");
}

// ── install-tick ────────────────────────────────────────────────────────

/// `install-tick` prints the golden units (contrib/systemd/), `--apply`
/// writes them byte for byte under `$XDG_CONFIG_HOME`, and nothing calls
/// `systemctl`: nothing is enabled.
#[test]
fn install_tick_prints_and_writes_the_golden_units_and_enables_nothing() {
    let sb = Sandbox::new(&broker(&[], ""));
    let contrib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("contrib/systemd");
    let units = ["blut-presence.service", "blut-presence.timer"];
    let out = harness::child_output(CHILD, &["queue", "install-tick"]);
    assert!(out.status.success(), "{out:?}");
    let printed = harness::cli_text(&out);
    let target = sb.path().join("xdg-config/systemd/user");
    for unit in units {
        let golden = std::fs::read_to_string(contrib.join(unit)).unwrap();
        assert!(printed.contains(&golden), "{unit} printed:\n{printed}");
        assert!(
            printed.contains(&format!("# {}", target.join(unit).display())),
            "{printed}"
        );
    }
    assert!(!target.exists(), "printing writes nothing");

    blut(&["queue", "install-tick", "--apply"]).unwrap();
    for unit in units {
        assert_eq!(
            std::fs::read(target.join(unit)).unwrap(),
            std::fs::read(contrib.join(unit)).unwrap(),
            "{unit}"
        );
    }
    assert!(sb.calls().is_empty(), "systemctl ran: {:?}", sb.calls());
    let timer = std::fs::read_to_string(contrib.join("blut-presence.timer")).unwrap();
    assert!(timer.contains("Unit=blut-presence.service"));
}

/// `--dry-run` reports what it would freeze and changes nothing.
#[test]
fn a_dry_run_freezes_and_writes_nothing() {
    let sb = Sandbox::new(&broker(&[], ""));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "a", QueueClass::Batch, "cpu=1", true, 100);
    sb.pressure("cpu", 50.0);
    let out = harness::child_output(CHILD, &["queue", "tick", "--dry-run", "--json"]);
    assert!(out.status.success(), "{out:?}");
    let report: serde_json::Value = serde_json::from_str(&harness::cli_text(&out)).unwrap();
    assert_eq!(report["schema"], "blut.queue-tick/v1");
    assert_eq!(report["would_freeze"], "a/0", "{report}");
    assert!(sb.calls_of("freeze").is_empty());
    assert!(!sb.admission().join("presence.json").exists());
    drop(lease);
}
