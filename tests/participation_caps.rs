// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Participation caps (PT-CAP, docs/PARTICIPATION.md P2, P4, P5): the
//! presence tick applies the `cpu`, `ram` and `io` of the profile in force
//! to BLUT's slice with `systemctl --user set-property --runtime`, lowers
//! memory without killing, lifts every cap when the profile has none, and
//! `blut host show` reports what is in force.
//!
//! The real CLI runs against the presence tick's sandbox
//! (tests/fixtures/presence_tick/harness.rs) with a `systemctl` stand-in
//! that logs `set-property` and answers `MemoryCurrent`
//! (tests/fixtures/participation/systemctl-shim.sh). The user's systemd
//! manager is never called. Linux only: shims and flock.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::path::Path;

use blut_types::admission::QueueClass;
use harness::{Sandbox, blut, broker, tick};
use serde_json::Value;

#[test]
#[ignore = "child-process entry for the CLI cases"]
fn cli_child() {
    harness::child_main();
}

const G: u64 = 1 << 30;

/// The slices `blut-ci.slice` and `blut-batch.slice`, so the caps go on
/// `blut.slice`, and a present profile with `profile` (TOML keys).
fn with_caps(profile: &str) -> String {
    broker(
        &[],
        &format!(
            "[queue.slices]\nci = \"blut-ci.slice\"\nbatch = \"blut-batch.slice\"\n\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\n{profile}\n"
        ),
    )
}

const PRESENT: &str = "cpu = \"10-40%\"\nram = \"6G\"\nio = 50\ngpu = false\n";

fn sandbox(broker: &str) -> Sandbox {
    let mut sb = Sandbox::new(broker);
    let shim = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/participation/systemctl-shim.sh");
    sb.set("BLUT_SYSTEMCTL", Some(shim.into()));
    sb
}

/// `<slice> <property>=<value>` of every `set-property` call so far.
fn sets(sb: &Sandbox) -> Vec<String> {
    sb.calls_of("set-property")
        .iter()
        .map(|line| {
            let args = line.split_once('|').map_or("", |(_, a)| a);
            assert!(
                args.starts_with("--user set-property --runtime -- "),
                "a runtime property of the user manager: {line}"
            );
            let words: Vec<&str> = args.split_whitespace().collect();
            words[words.len() - 2..].join(" ")
        })
        .collect()
}

fn participation(sb: &Sandbox) -> Option<Value> {
    let bytes = std::fs::read(sb.admission().join("participation.json")).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap())
}

fn set_memory(sb: &Sandbox, bytes: u64) {
    std::fs::write(sb.shim().join("memory_current"), bytes.to_string()).unwrap();
}

fn cpus() -> u64 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u64)
}

#[test]
fn without_caps_nothing_is_set_and_nothing_is_written() {
    // [presence] on, no cap in any profile; then no [presence] at all.
    for config in [
        broker(&[], ""),
        "[queue]\ncapacity = { cpu = 4 }\n".to_string(),
    ] {
        let sb = sandbox(&config);
        tick();
        tick();
        assert!(sets(&sb).is_empty(), "{config}: {:?}", sb.calls());
        assert!(sb.calls_of("show-memory").is_empty());
        assert!(participation(&sb).is_none(), "{config}");
        assert!(sb.events("presence_caps").is_empty());
    }
}

#[test]
fn switching_present_and_away_applies_and_lifts_the_caps() {
    let sb = sandbox(&with_caps(PRESENT));
    let quota = format!("blut.slice CPUQuota={}%", 40 * cpus());
    let max = format!("blut.slice MemoryMax={}", 6 * G);
    let high = format!("blut.slice MemoryHigh={}", 6 * G - 6 * G / 8);

    tick();
    let applied = vec![
        quota.clone(),
        "blut.slice CPUWeight=26".to_string(),
        "blut.slice IOWeight=50".to_string(),
        high.clone(),
        max.clone(),
    ];
    assert_eq!(sets(&sb), applied);
    let file = participation(&sb).expect("participation.json");
    assert_eq!(file["profile"], "present");
    assert_eq!(file["slice"], "blut.slice");
    assert_eq!(file["properties"]["IOWeight"], "50");
    assert_eq!(sb.events("presence_caps").len(), 1);

    // A steady profile calls nothing again.
    tick();
    assert_eq!(sets(&sb).len(), applied.len(), "{:?}", sets(&sb));

    // Away: every cap lifted, MemoryMax before MemoryHigh.
    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    assert_eq!(
        sets(&sb)[applied.len()..],
        [
            "blut.slice CPUQuota=",
            "blut.slice CPUWeight=",
            "blut.slice IOWeight=",
            "blut.slice MemoryMax=infinity",
            "blut.slice MemoryHigh=infinity",
        ]
    );
    let file = participation(&sb).unwrap();
    assert_eq!(file["profile"], "away");
    assert_eq!(file["properties"], serde_json::json!({}));

    // Back: the same caps again, live, without a restart.
    sb.present();
    tick();
    assert_eq!(sb.presence()["state"], "present");
    assert_eq!(sets(&sb)[applied.len() + 5..], applied[..]);
    assert_eq!(sb.events("presence_caps").len(), 3);
}

#[test]
fn an_override_selects_the_profile_in_force() {
    let sb = sandbox(&with_caps("cpu = 2\n"));
    tick();
    assert_eq!(sets(&sb), ["blut.slice CPUQuota=200%"]);
    blut(&["host", "presence", "set", "away", "--for", "10m"]).expect("override");
    tick();
    assert_eq!(sets(&sb)[1..], ["blut.slice CPUQuota="]);
}

/// Lowering `ram` below what the slice uses: `MemoryHigh` at once, batch
/// work frozen, `MemoryMax` only once usage fits, and the freeze lifted when
/// the cap is.
#[test]
fn lowering_memory_throttles_then_freezes_batch_then_tightens_max() {
    let sb = sandbox(&with_caps("ram = \"6G\"\n"));
    let ledger = sb.ledger();
    let lease = sb.lease(&ledger, "big", QueueClass::Batch, "cpu=1", true, 100);
    set_memory(&sb, 7 * G);

    tick();
    let high = format!("blut.slice MemoryHigh={}", 6 * G - 6 * G / 8);
    assert_eq!(
        sets(&sb),
        std::slice::from_ref(&high),
        "MemoryHigh first, never MemoryMax"
    );
    assert!(!sb.calls_of("show-memory").is_empty());
    let file = participation(&sb).unwrap();
    assert_eq!(file["pending_memory_max"], 6 * G);
    assert_eq!(file["memory_current"], 7 * G);
    let record = sb.pause_record("big").expect("batch work frozen");
    assert_eq!(record["origin"]["kind"], "presence");
    assert_eq!(record["origin"]["resource"], "memory");
    assert!(sb.frozen("big"));
    let freezes = sb.events("presence_freeze");
    assert_eq!(freezes.len(), 1);
    assert_eq!(freezes[0]["resource"], "memory");

    // Still above, calm CPU: no MemoryMax, no thaw.
    tick();
    assert_eq!(sets(&sb), std::slice::from_ref(&high));
    assert!(sb.frozen("big"), "not thawed while above the cap");

    // It fits now: MemoryMax, and the freeze stays while ram is capped.
    set_memory(&sb, 5 * G);
    tick();
    assert_eq!(
        sets(&sb),
        [high.clone(), format!("blut.slice MemoryMax={}", 6 * G)]
    );
    assert!(
        participation(&sb)
            .unwrap()
            .get("pending_memory_max")
            .is_none()
    );
    assert!(sb.frozen("big"));

    // Away has no ram cap: lifted, and the node thawed.
    sb.away();
    tick();
    assert!(!sb.frozen("big"), "thawed once uncapped");
    assert!(sb.pause_record("big").is_none());
    let thaws = sb.events("presence_thaw");
    assert_eq!(thaws.len(), 1);
    assert_eq!(thaws[0]["reason"], "uncapped");
    drop(lease);
}

#[test]
fn turning_presence_off_lifts_what_was_applied() {
    let sb = sandbox(&with_caps("cpu = \"40%\"\nio = 20\n"));
    tick();
    assert_eq!(sets(&sb).len(), 2);
    std::fs::write(
        sb.path().join("broker.toml"),
        "[queue]\ncapacity = { cpu = 4 }\n",
    )
    .unwrap();
    tick();
    assert_eq!(
        sets(&sb)[2..],
        ["blut.slice IOWeight=", "blut.slice CPUQuota="]
    );
    assert!(participation(&sb).is_none(), "nothing left applied");
    tick();
    assert_eq!(sets(&sb).len(), 4, "and nothing more to do");
}

#[test]
fn a_failed_set_is_reported_and_retried() {
    let sb = sandbox(&with_caps("io = 20\n"));
    std::fs::write(sb.shim().join("set_fails"), "").unwrap();
    tick();
    let file = participation(&sb).unwrap();
    assert!(
        file["errors"][0]
            .as_str()
            .unwrap()
            .contains("set IOWeight=20 on blut.slice"),
        "{file}"
    );
    assert_eq!(file["properties"], serde_json::json!({}));
    std::fs::remove_file(sb.shim().join("set_fails")).unwrap();
    tick();
    assert_eq!(participation(&sb).unwrap()["properties"]["IOWeight"], "20");
}

#[test]
fn bad_syntax_is_refused_before_anything_is_set() {
    for (profile, want) in [
        ("cpu = \"140%\"\n", "at most 100%"),
        ("cpu = \"50-40%\"\n", "floor must be from 0% to the ceiling"),
        ("ram = \"lots\"\n", "write a size"),
        ("io = 0\n", "from 1 to 10000"),
    ] {
        let sb = sandbox(&with_caps(profile));
        let err = blut(&["queue", "tick"]).expect_err(profile);
        assert!(format!("{err:#}").contains(want), "{profile}: {err:#}");
        assert!(sets(&sb).is_empty());
    }
    // A slice the caps cannot go on: classes without [queue.slices] run in
    // app.slice beside the desktop. Reported, nothing set.
    let sb = sandbox(&broker(
        &[],
        "[presence.profiles.present]\nclasses = [\"batch\"]\ncpu = 2\n",
    ));
    tick();
    assert!(sets(&sb).is_empty());
    let file = participation(&sb);
    let errors = file
        .as_ref()
        .map(|f| f["errors"].to_string())
        .unwrap_or_default();
    assert!(errors.contains("app.slice"), "{file:?}");
}

#[test]
fn host_show_reports_the_profile_and_what_is_applied() {
    let sb = sandbox(&with_caps(PRESENT));
    tick();
    let out = harness::child_output("cli_child", &["host", "show", "--json"]);
    let text = harness::cli_text(&out);
    let report: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{e}: {text}\n{}", String::from_utf8_lossy(&out.stderr)));
    let p = &report["participation"];
    assert_eq!(p["profile"], "present", "{p}");
    assert_eq!(p["slice"], "blut.slice");
    assert_eq!(p["applied"]["IOWeight"], "50");
    assert_eq!(p["wanted"]["CPUWeight"], "26");
    assert_eq!(p["applied"]["MemoryMax"], (6 * G).to_string());

    let out = harness::child_output("cli_child", &["host", "show"]);
    let text = harness::cli_text(&out);
    assert!(
        text.contains("Participation: profile present (present, "),
        "{text}"
    );
    assert!(text.contains("IOWeight=50"), "{text}");
    drop(sb);
}
