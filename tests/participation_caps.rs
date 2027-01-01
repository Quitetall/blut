// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Participation caps (PT-CAP, docs/PARTICIPATION.md P2, P4, P5): the
//! presence tick applies the `cpu`, `ram` and `io` of the profile in force
//! to BLUT's slice as BLUT's own runtime drop-ins plus a `daemon-reload`,
//! lowers memory without killing, lifts every cap when the profile has none
//! by removing its drop-ins (so the owner's own limits come back), lifts caps
//! another state directory left, never touches the owner's drop-ins, and
//! `blut host show` reports what is in force.
//!
//! The real CLI runs against the presence tick's sandbox
//! (tests/fixtures/presence_tick/harness.rs), whose `$XDG_RUNTIME_DIR` is a
//! temp dir, with a `systemctl` stand-in that models the user manager: a
//! slice's unit file, the drop-ins in the runtime control directory, reloads
//! and `show` (tests/fixtures/participation/systemctl-shim.sh). The user's
//! systemd manager is never called. Linux only: shims and flock.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blut_types::admission::QueueClass;
use harness::{Sandbox, blut, broker, tick};
use serde_json::Value;

#[test]
#[ignore = "child-process entry for the CLI cases"]
fn cli_child() {
    harness::child_main();
}

const G: u64 = 1 << 30;
const SLICE: &str = "blut.slice";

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

/// The `systemctl` stand-in.
fn shim() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/participation/systemctl-shim.sh")
}

/// A sandbox with the participation `systemctl` stand-in, and `/sys` read
/// from an empty `<sandbox>/sysfs`: no efficiency cores, so the default
/// `cpuset = "auto"` pins nothing unless a test makes the CPU hybrid
/// ([`hybrid`]).
fn sandbox(broker: &str) -> Sandbox {
    let mut sb = Sandbox::new(broker);
    sb.set("BLUT_SYSTEMCTL", Some(shim().into()));
    let sysfs = sb.path().join("sysfs");
    std::fs::create_dir_all(&sysfs).unwrap();
    sb.set("BLUT_SYSFS_ROOT", Some(sysfs.into()));
    sb
}

/// PT-PIN: make the sandbox's CPU an i9-14900K (8 P-cores with SMT, 0-15;
/// 16 E-cores, 16-31), with this process under a user manager whose root
/// cgroup has `controllers`.
fn hybrid(sb: &mut Sandbox, controllers: &str) {
    let root = sb.path().to_path_buf();
    for (path, text) in [
        ("sysfs/devices/cpu_atom/cpus", "16-31\n".to_string()),
        ("sysfs/devices/cpu_core/cpus", "0-15\n".to_string()),
        ("sysfs/devices/system/cpu/online", "0-31\n".to_string()),
        (
            "proc/self/cgroup",
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/t.scope\n".to_string(),
        ),
        (
            "cgroup/user.slice/user-1000.slice/user@1000.service/cgroup.controllers",
            format!("{controllers}\n"),
        ),
    ] {
        let path = root.join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    sb.set("BLUT_CGROUP_ROOT", Some(root.join("cgroup").into()));
    sb.set("BLUT_PROC_ROOT", Some(root.join("proc").into()));
}

/// `<slice> <property>=<value>` each time a capped property in force
/// changed, as the stand-in's user manager loaded it (an empty value: back
/// to the slice's own).
fn caps(sb: &Sandbox) -> Vec<String> {
    sb.calls_of("caps")
        .iter()
        .map(|line| line.split_once('|').map_or("", |(_, c)| c).to_string())
        .collect()
}

/// The `systemctl show` calls PT-CAP made.
fn shows(sb: &Sandbox) -> usize {
    sb.calls_of("show")
        .iter()
        .filter(|c| c.contains("DropInPaths") || c.contains("MemoryCurrent"))
        .count()
}

fn reloads(sb: &Sandbox) -> usize {
    sb.calls_of("daemon-reload").len()
}

/// The user manager's runtime control directory in the sandbox.
fn control(sb: &Sandbox) -> PathBuf {
    sb.path().join("xdg-runtime/systemd/user.control")
}

/// Every drop-in on `slice` in the runtime control directory: file name and
/// text.
fn drop_ins(sb: &Sandbox, slice: &str) -> BTreeMap<String, String> {
    let dir = control(sb).join(format!("{slice}.d"));
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| {
                    (
                        e.file_name().to_string_lossy().into_owned(),
                        std::fs::read_to_string(e.path()).unwrap(),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The properties of BLUT's drop-ins on `slice`.
fn blut_drop_ins(sb: &Sandbox, slice: &str) -> Vec<String> {
    drop_ins(sb, slice)
        .keys()
        .filter_map(|name| {
            name.strip_prefix("40-blut-participation-")?
                .strip_suffix(".conf")
                .map(String::from)
        })
        .collect()
}

/// The properties `slice` has in force in the stand-in.
fn live(sb: &Sandbox, slice: &str) -> BTreeMap<String, String> {
    std::fs::read_to_string(sb.shim().join("live").join(slice))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// The owner's unit file for `slice`: `Property=value` lines.
fn unit_file(sb: &Sandbox, slice: &str, lines: &str) {
    let dir = sb.shim().join("base");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(slice), lines).unwrap();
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

/// Every cap of [`PRESENT`] as it comes into force.
fn present_caps() -> Vec<String> {
    vec![
        format!("blut.slice CPUQuota={}%", 40 * cpus()),
        "blut.slice CPUWeight=26".to_string(),
        "blut.slice IOWeight=50".to_string(),
        format!("blut.slice MemoryHigh={}", 6 * G - 6 * G / 8),
        format!("blut.slice MemoryMax={}", 6 * G),
    ]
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
        assert!(caps(&sb).is_empty(), "{config}: {:?}", sb.calls());
        assert_eq!(shows(&sb) + reloads(&sb), 0, "{config}: {:?}", sb.calls());
        assert!(sb.calls_of("set-property").is_empty());
        assert!(!control(&sb).exists(), "{config}");
        assert!(participation(&sb).is_none(), "{config}");
        assert!(sb.events("presence_caps").is_empty());
    }
}

#[test]
fn switching_present_and_away_applies_and_lifts_the_caps() {
    let sb = sandbox(&with_caps(PRESENT));
    let applied = present_caps();

    tick();
    assert_eq!(caps(&sb), applied);
    assert_eq!(reloads(&sb), 1, "one reload puts every cap in force");
    assert_eq!(
        blut_drop_ins(&sb, SLICE),
        [
            "CPUQuota",
            "CPUWeight",
            "IOWeight",
            "MemoryHigh",
            "MemoryMax"
        ]
    );
    let file = participation(&sb).expect("participation.json");
    assert_eq!(file["profile"], "present");
    assert_eq!(file["slice"], "blut.slice");
    assert_eq!(file["properties"]["IOWeight"], "50");
    assert_eq!(file["live"]["IOWeight"], "50");
    assert_eq!(file["live"]["MemoryMax"], (6 * G).to_string());
    assert!(file.get("errors").is_none(), "{file}");
    assert_eq!(sb.events("presence_caps").len(), 1);

    // A steady profile reads the slice and changes nothing.
    tick();
    assert_eq!(caps(&sb).len(), applied.len(), "{:?}", caps(&sb));
    assert_eq!(reloads(&sb), 1);

    // Away: every cap lifted at one reload, by removing BLUT's drop-ins.
    sb.away();
    tick();
    assert_eq!(sb.presence()["state"], "away");
    assert_eq!(
        caps(&sb)[applied.len()..],
        [
            "blut.slice CPUQuota=",
            "blut.slice CPUWeight=",
            "blut.slice IOWeight=",
            "blut.slice MemoryHigh=",
            "blut.slice MemoryMax=",
        ]
    );
    assert_eq!(reloads(&sb), 2);
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
    assert!(live(&sb, SLICE).is_empty());
    let file = participation(&sb).unwrap();
    assert_eq!(file["profile"], "away");
    assert_eq!(file["properties"], serde_json::json!({}));

    // Back: the same caps again, live, without a restart.
    sb.present();
    tick();
    assert_eq!(sb.presence()["state"], "present");
    assert_eq!(caps(&sb)[applied.len() + 5..], applied[..]);
    assert_eq!(sb.events("presence_caps").len(), 3);
    assert!(sb.calls_of("set-property").is_empty(), "never set-property");
}

#[test]
fn an_override_selects_the_profile_in_force() {
    let sb = sandbox(&with_caps("cpu = 2\n"));
    tick();
    assert_eq!(caps(&sb), ["blut.slice CPUQuota=200%"]);
    blut(&["host", "presence", "set", "away", "--for", "10m"]).expect("override");
    tick();
    assert_eq!(caps(&sb)[1..], ["blut.slice CPUQuota="]);
}

/// Set the lease of the state directory `dir` to have run out, as when its
/// BLUT stopped ticking.
fn expire_lease(dir: &Path) {
    let path = dir.join("participation.json");
    let mut file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    file["lease_until_unix_ms"] = 1.into();
    std::fs::write(&path, serde_json::to_vec_pretty(&file).unwrap()).unwrap();
}

/// A `set-property --runtime` drop-in as systemd (and BLUT 0.4) writes one.
fn set_property(property: &str, value: &str) -> String {
    format!(
        "# This is a drop-in unit file extension, created via \"systemctl set-property\"\n\
         # or an equivalent operation. Do not edit.\n[Slice]\n{property}={value}\n"
    )
}

/// Bug 1 of the 2026-12-20 bake-off: caps applied from another state
/// directory, or by a process whose state is gone, were never lifted,
/// because the tick compared only with its own `participation.json`. While
/// the other state directory still ticks its caps are its own (os-3: two
/// BLUTs never take turns rewriting one slice); once it stops they are
/// lifted.
#[test]
fn caps_left_by_another_state_dir_are_lifted() {
    let mut sb = sandbox(&with_caps(PRESENT));
    tick();
    assert_eq!(caps(&sb), present_caps());

    // Another state directory, away, while the first still ticks: the
    // first's caps stay, reported.
    let first = sb.admission();
    let other = sb.path().join("admission-2");
    std::fs::create_dir_all(&other).unwrap();
    sb.set("BLUT_ADMISSION_DIR", Some(other.clone().into()));
    blut(&["host", "presence", "set", "away", "--for", "10m"]).expect("override");
    let reloads_before = reloads(&sb);
    tick();
    assert_eq!(live(&sb, SLICE).len(), 5, "{:?}", live(&sb, SLICE));
    assert_eq!(reloads(&sb), reloads_before, "nothing rewritten");
    let file: Value =
        serde_json::from_slice(&std::fs::read(other.join("participation.json")).unwrap()).unwrap();
    assert_eq!(file["others"].as_array().map(Vec::len), Some(5), "{file}");
    assert!(
        file["errors"]
            .to_string()
            .contains("another BLUT that still ticks"),
        "{file}"
    );

    // The first stops ticking: its lease runs out, and they are lifted.
    expire_lease(&first);
    tick();
    assert!(
        live(&sb, SLICE).is_empty(),
        "every cap lifted: {:?}",
        live(&sb, SLICE)
    );
    assert!(blut_drop_ins(&sb, SLICE).is_empty());

    // Its own caps, then its state gone, then away: lifted all the same.
    blut(&["host", "presence", "set", "present", "--for", "10m"]).expect("override");
    tick();
    assert_eq!(live(&sb, SLICE).len(), 5, "{:?}", live(&sb, SLICE));
    std::fs::remove_file(sb.path().join("admission-2/participation.json")).unwrap();
    blut(&["host", "presence", "set", "away", "--for", "10m"]).expect("override");
    tick();
    assert!(live(&sb, SLICE).is_empty(), "{:?}", live(&sb, SLICE));
}

/// sec-2, cor-2, api-4, tst-1: caps a state directory left (its state gone)
/// are lifted by the tick of one with no `[presence]`, with no caps, or
/// with caps on another slice; `blut host show` names them until then.
#[test]
fn leftover_caps_are_lifted_whatever_this_config_caps() {
    let other_slice = broker(
        &[],
        "[queue.slices]\nci = \"o-ci.slice\"\nbatch = \"o-batch.slice\"\n\n\
         [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\nio = 20\n",
    );
    for (what, config) in [
        (
            "no [presence]",
            "[queue]\ncapacity = { cpu = 4 }\n".to_string(),
        ),
        ("no caps", broker(&[], "")),
        ("caps on another slice", other_slice),
    ] {
        let mut sb = sandbox(&with_caps(PRESENT));
        tick();
        assert_eq!(live(&sb, SLICE).len(), 5, "{what}");
        // That state is gone; another state directory, with this config.
        std::fs::remove_file(sb.admission().join("participation.json")).unwrap();
        let other = sb.path().join("admission-2");
        std::fs::create_dir_all(&other).unwrap();
        sb.set("BLUT_ADMISSION_DIR", Some(other.into()));
        std::fs::write(sb.path().join("broker.toml"), &config).unwrap();

        let out = harness::child_output("cli_child", &["host", "show", "--json"]);
        let text = harness::cli_text(&out);
        let report: Value = serde_json::from_str(&text).unwrap_or_else(|e| {
            panic!(
                "{what}: {e}: {text}\n{}",
                String::from_utf8_lossy(&out.stderr)
            )
        });
        let others = report["participation"]["others"].to_string();
        assert_eq!(
            report["participation"]["others"].as_array().map(Vec::len),
            Some(5),
            "{what}: {report}"
        );
        assert!(
            others.contains("the next tick lifts it"),
            "{what}: {others}"
        );

        tick();
        assert!(
            live(&sb, SLICE).is_empty(),
            "{what}: {:?} {:?}",
            live(&sb, SLICE),
            sb.calls()
        );
        assert!(blut_drop_ins(&sb, SLICE).is_empty(), "{what}");
        if what == "caps on another slice" {
            assert_eq!(
                live(&sb, "o.slice")["IOWeight"],
                "20",
                "and its own applied"
            );
        }
    }
}

/// api-3: BLUT 0.4 capped and lifted with `set-property --runtime`, whose
/// `50-<Property>.conf` beat BLUT's drop-ins (a lift left `infinity` or an
/// empty value). The first tick after the upgrade lifts those on the slice
/// 0.4's `participation.json` names, so the caps are in force, and lifted,
/// the owner's own limits are back.
#[test]
fn blut_0_4_set_property_drop_ins_are_lifted_on_upgrade() {
    let sb = sandbox(&with_caps(PRESENT));
    unit_file(&sb, SLICE, &format!("MemoryHigh={}\n", 40 * G));
    let dir = control(&sb).join("blut.slice.d");
    std::fs::create_dir_all(&dir).unwrap();
    for (property, value) in [
        ("CPUQuota", ""),
        ("CPUWeight", ""),
        ("IOWeight", ""),
        ("MemoryHigh", "infinity"),
        ("MemoryMax", "infinity"),
    ] {
        std::fs::write(
            dir.join(format!("50-{property}.conf")),
            set_property(property, value),
        )
        .unwrap();
    }
    std::fs::write(
        sb.admission().join("participation.json"),
        r#"{"schema":"blut.participation/v1","profile":"away","slice":"blut.slice","properties":{},"at_unix_ms":5}"#,
    )
    .unwrap();
    // In force, as 0.4 left them: they override the owner's MemoryHigh.
    let status = std::process::Command::new(shim())
        .args(["--user", "daemon-reload"])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(live(&sb, SLICE)["MemoryHigh"], "infinity");

    tick();
    let capped = live(&sb, SLICE);
    assert_eq!(capped["CPUWeight"], "26", "{capped:?} {:?}", sb.calls());
    assert_eq!(capped["MemoryHigh"], (6 * G - 6 * G / 8).to_string());
    assert_eq!(capped["MemoryMax"], (6 * G).to_string());
    assert_eq!(capped.len(), 5, "{capped:?}");
    assert_eq!(drop_ins(&sb, SLICE).len(), 5, "only BLUT's own");
    let file = participation(&sb).unwrap();
    assert!(file.get("errors").is_none(), "{file}");

    sb.away();
    tick();
    let lifted = live(&sb, SLICE);
    assert_eq!(
        lifted,
        BTreeMap::from([("MemoryHigh".to_string(), (40 * G).to_string())]),
        "the owner's limit, not 0.4's infinity"
    );
}

/// os-2: `systemctl --user set-property` without `--runtime` writes
/// `50-<Property>.conf` in the persistent control directory. It beats
/// BLUT's cap all the same, and is reported.
#[test]
fn a_persistent_set_property_drop_in_is_reported() {
    let sb = sandbox(&with_caps("ram = \"6G\"\n"));
    let dir = sb
        .path()
        .join("xdg-config/systemd/user.control/blut.slice.d");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("50-MemoryHigh.conf"),
        set_property("MemoryHigh", &(40 * G).to_string()),
    )
    .unwrap();
    tick();
    assert_eq!(live(&sb, SLICE)["MemoryHigh"], (40 * G).to_string());
    let file = participation(&sb).unwrap();
    assert!(
        file["foreign"]
            .to_string()
            .contains("xdg-config/systemd/user.control/blut.slice.d/50-MemoryHigh.conf"),
        "{file}"
    );
    assert!(
        file["errors"]
            .to_string()
            .contains("not BLUT's MemoryHigh="),
        "{file}"
    );
}

/// api-2: `blut.queue-tick/v1` kept 0.4's `participation.set` (the drop-ins
/// written) beside `changes`.
#[test]
fn queue_tick_json_keeps_set_beside_changes() {
    let sb = sandbox(&with_caps("io = 20\n"));
    std::thread::sleep(harness::TICK_GAP);
    let out = harness::child_output("cli_child", &["queue", "tick", "--json"]);
    let text = harness::cli_text(&out);
    let report: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{e}: {text}\n{}", String::from_utf8_lossy(&out.stderr)));
    assert_eq!(report["schema"], "blut.queue-tick/v1");
    let p = &report["participation"];
    assert_eq!(
        p["set"],
        serde_json::json!(["blut.slice IOWeight=20"]),
        "{p}"
    );
    assert_eq!(
        p["changes"],
        serde_json::json!(["blut.slice IOWeight=20", "daemon-reload"]),
        "{p}"
    );
    drop(sb);
}

/// Bug 2 of the 2026-12-20 bake-off: lifting a cap wrote
/// `MemoryHigh=infinity` (and `CPUWeight=`), which beat the owner's own
/// `MemoryHigh=40G` and `CPUWeight=20` in the slice's unit file.
#[test]
fn lifting_a_cap_restores_the_owners_own_limits() {
    let sb = sandbox(&with_caps(PRESENT));
    unit_file(
        &sb,
        SLICE,
        &format!("CPUWeight=20\nMemoryHigh={}\n", 40 * G),
    );
    tick();
    let capped = live(&sb, SLICE);
    assert_eq!(capped["CPUWeight"], "26");
    assert_eq!(capped["MemoryHigh"], (6 * G - 6 * G / 8).to_string());

    sb.away();
    tick();
    let lifted = live(&sb, SLICE);
    assert_eq!(
        lifted["MemoryHigh"],
        (40 * G).to_string(),
        "the owner's limit"
    );
    assert_eq!(lifted["CPUWeight"], "20", "the owner's weight");
    assert_eq!(lifted.len(), 2, "nothing else in force: {lifted:?}");
    assert!(sb.calls_of("set-property").is_empty(), "{:?}", sb.calls());
    assert!(
        drop_ins(&sb, SLICE)
            .values()
            .all(|text| !text.contains("infinity")),
        "{:?}",
        drop_ins(&sb, SLICE)
    );
}

/// The owner's own `set-property --runtime` drop-in on a capped property is
/// never written over or removed; it beats BLUT's cap, which is reported.
#[test]
fn the_owners_runtime_drop_in_is_never_touched() {
    let sb = sandbox(&with_caps("io = 50\n"));
    let owner = "# This is a drop-in unit file extension, created via \"systemctl set-property\"\n\
                 # or an equivalent operation. Do not edit.\n[Slice]\nIOWeight=80\n";
    let dir = control(&sb).join("blut.slice.d");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("50-IOWeight.conf"), owner).unwrap();

    tick();
    assert_eq!(drop_ins(&sb, SLICE)["50-IOWeight.conf"], owner);
    assert_eq!(live(&sb, SLICE)["IOWeight"], "80", "the owner's wins");
    let file = participation(&sb).unwrap();
    assert_eq!(file["foreign"].as_array().map(Vec::len), Some(1), "{file}");
    assert!(
        file["errors"]
            .to_string()
            .contains("not BLUT's IOWeight=50"),
        "{file}"
    );

    // Steady: no reload loop over the override.
    let before = reloads(&sb);
    tick();
    assert_eq!(reloads(&sb), before);

    sb.away();
    tick();
    assert_eq!(drop_ins(&sb, SLICE)["50-IOWeight.conf"], owner);
    assert_eq!(live(&sb, SLICE)["IOWeight"], "80");
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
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
        caps(&sb),
        std::slice::from_ref(&high),
        "MemoryHigh first, never MemoryMax"
    );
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
    assert_eq!(caps(&sb), std::slice::from_ref(&high));
    assert!(sb.frozen("big"), "not thawed while above the cap");

    // It fits now: MemoryMax, and the freeze stays while ram is capped.
    set_memory(&sb, 5 * G);
    tick();
    assert_eq!(
        caps(&sb),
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
    assert!(live(&sb, SLICE).is_empty());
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
    assert_eq!(caps(&sb).len(), 2);
    std::fs::write(
        sb.path().join("broker.toml"),
        "[queue]\ncapacity = { cpu = 4 }\n",
    )
    .unwrap();
    tick();
    assert_eq!(
        caps(&sb)[2..],
        ["blut.slice CPUQuota=", "blut.slice IOWeight="]
    );
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
    assert!(participation(&sb).is_none(), "nothing left applied");
    let calls = sb.calls().len();
    tick();
    assert_eq!(sb.calls().len(), calls, "and nothing more to do");
}

#[test]
fn a_failed_reload_is_reported_and_retried() {
    let sb = sandbox(&with_caps("io = 20\n"));
    std::fs::write(sb.shim().join("reload_fails"), "").unwrap();
    tick();
    let file = participation(&sb).unwrap();
    assert!(
        file["errors"][0]
            .as_str()
            .unwrap()
            .contains("daemon-reload"),
        "{file}"
    );
    assert_eq!(file["reload_pending"], true);
    assert_eq!(file["properties"]["IOWeight"], "20", "on disk");
    assert!(caps(&sb).is_empty(), "not in force yet");
    std::fs::remove_file(sb.shim().join("reload_fails")).unwrap();
    tick();
    assert_eq!(caps(&sb), ["blut.slice IOWeight=20"]);
    let file = participation(&sb).unwrap();
    assert!(file.get("reload_pending").is_none(), "{file}");
    assert!(file.get("errors").is_none(), "{file}");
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
        assert!(caps(&sb).is_empty());
        assert!(!control(&sb).exists());
    }
    // A slice the caps cannot go on: classes without [queue.slices] run in
    // app.slice beside the desktop. Reported, nothing set.
    let sb = sandbox(&broker(
        &[],
        "[presence.profiles.present]\nclasses = [\"batch\"]\ncpu = 2\n",
    ));
    tick();
    assert!(caps(&sb).is_empty());
    assert!(!control(&sb).exists());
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
    assert_eq!(p["live"]["IOWeight"], "50");

    let out = harness::child_output("cli_child", &["host", "show"]);
    let text = harness::cli_text(&out);
    assert!(
        text.contains("Participation: profile present (present, "),
        "{text}"
    );
    assert!(text.contains("IOWeight=50"), "{text}");
    assert!(text.contains("in force "), "{text}");
    drop(sb);
}

// ── PT-PIN: keep off the desktop's cores ────────────────────────────────

/// Owner decision of 2026-12-24: while the owner is there, BLUT's slice
/// runs on the E-cores only (`AllowedCPUs=`, the default `cpuset = "auto"`
/// of a present profile that caps the slice); away gives every CPU back at
/// the same reload as the other caps, and present pins again.
#[test]
fn present_keeps_blut_off_the_desktop_cores_and_away_gives_them_back() {
    let mut sb = sandbox(&with_caps(PRESENT));
    hybrid(&mut sb, "cpuset cpu io memory pids");
    let mut applied = vec!["blut.slice AllowedCPUs=16-31".to_string()];
    applied.extend(present_caps());

    tick();
    assert_eq!(caps(&sb), applied);
    assert_eq!(
        reloads(&sb),
        1,
        "one reload puts the pin and the caps in force"
    );
    assert!(blut_drop_ins(&sb, SLICE).contains(&"AllowedCPUs".to_string()));
    assert_eq!(live(&sb, SLICE)["AllowedCPUs"], "16-31");
    let file = participation(&sb).expect("participation.json");
    assert_eq!(file["properties"]["AllowedCPUs"], "16-31");
    assert_eq!(file["live"]["AllowedCPUs"], "16-31");
    assert_eq!(
        file["cpuset"],
        serde_json::json!({"wanted": "auto", "cpus": "16-31", "controller": "delegated"})
    );
    assert!(file.get("errors").is_none(), "{file}");

    let out = harness::child_output("cli_child", &["host", "show", "--json"]);
    let text = harness::cli_text(&out);
    let report: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{e}: {text}\n{}", String::from_utf8_lossy(&out.stderr)));
    assert_eq!(
        report["participation"]["cpuset"]["cpus"], "16-31",
        "{report}"
    );
    assert_eq!(report["participation"]["wanted"]["AllowedCPUs"], "16-31");

    // Away: the pin is lifted with the caps, at one reload: every CPU.
    sb.away();
    tick();
    assert_eq!(caps(&sb)[applied.len()], "blut.slice AllowedCPUs=");
    assert_eq!(caps(&sb).len(), 2 * applied.len(), "{:?}", caps(&sb));
    assert_eq!(reloads(&sb), 2);
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
    assert!(!live(&sb, SLICE).contains_key("AllowedCPUs"));
    let file = participation(&sb).unwrap();
    assert_eq!(file["profile"], "away");
    assert!(file.get("cpuset").is_none(), "{file}");

    // Back: pinned again.
    sb.present();
    tick();
    assert_eq!(live(&sb, SLICE)["AllowedCPUs"], "16-31");

    // [presence] turned off: the pin goes too.
    std::fs::write(sb.path().join("broker.toml"), "[queue]\n").unwrap();
    tick();
    assert!(!live(&sb, SLICE).contains_key("AllowedCPUs"));
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
}

/// P15 (owner decision 2027-01-01): the present profile's memory is the
/// free-memory budget, admission only. Entering present with the slice's
/// jobs already using 40G sets the CPU caps and the pin and no memory limit
/// at all, so nothing running is killed or throttled; away lifts the CPU
/// caps as before.
#[test]
fn present_with_free_memory_caps_the_cpu_and_no_memory() {
    let mut sb = sandbox(&with_caps(
        "cpu = \"10-40%\"\nram = \"free\"\nram_reserve = \"8G\"\nio = 50\ngpu = false\n",
    ));
    hybrid(&mut sb, "cpuset cpu io memory pids");
    set_memory(&sb, 40 * G);
    let applied = vec![
        "blut.slice AllowedCPUs=16-31".to_string(),
        format!("blut.slice CPUQuota={}%", 40 * cpus()),
        "blut.slice CPUWeight=26".to_string(),
        "blut.slice IOWeight=50".to_string(),
    ];
    tick();
    assert_eq!(caps(&sb), applied);
    assert_eq!(
        blut_drop_ins(&sb, SLICE),
        ["AllowedCPUs", "CPUQuota", "CPUWeight", "IOWeight"]
    );
    let file = participation(&sb).expect("participation.json");
    assert!(file.get("pending_memory_max").is_none(), "{file}");
    sb.away();
    tick();
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
    sb.present();
    tick();
    assert_eq!(caps(&sb)[2 * applied.len()..], applied[..]);
    assert!(
        caps(&sb).iter().all(|c| !c.contains("Memory")),
        "{:?}",
        caps(&sb)
    );
}

/// A pin left by a BLUT that stopped ticking (killed while present) is
/// lifted by the next tick of any BLUT, even with `[presence]` off: the
/// slice never stays on the E-cores.
#[test]
fn a_pin_left_by_a_blut_that_died_is_lifted() {
    let mut sb = sandbox(&with_caps(PRESENT));
    hybrid(&mut sb, "cpuset cpu io memory pids");
    tick();
    assert_eq!(live(&sb, SLICE)["AllowedCPUs"], "16-31");
    // It died and its state is gone; the BLUT that ticks next has no
    // [presence] at all.
    std::fs::remove_file(sb.admission().join("participation.json")).unwrap();
    std::fs::write(sb.path().join("broker.toml"), "[queue]\n").unwrap();
    tick();
    assert!(
        !live(&sb, SLICE).contains_key("AllowedCPUs"),
        "{:?}",
        caps(&sb)
    );
    assert!(blut_drop_ins(&sb, SLICE).is_empty());
}

/// Without the cpuset controller (systemd's default `Delegate=` of
/// `user@.service`), `AllowedCPUs=` would not be enforced: nothing is
/// pinned, the other caps are applied, and `blut host show` warns.
#[test]
fn without_the_cpuset_controller_nothing_is_pinned_and_host_show_warns() {
    let mut sb = sandbox(&with_caps(PRESENT));
    hybrid(&mut sb, "cpu io memory pids");
    tick();
    assert_eq!(caps(&sb), present_caps(), "the caps, no pin");
    let file = participation(&sb).unwrap();
    assert_eq!(file["cpuset"]["controller"], "not-delegated", "{file}");
    assert!(file["cpuset"].get("cpus").is_none(), "{file}");
    let note = file["cpuset"]["note"].as_str().unwrap();
    assert!(note.contains("not delegated"), "{note}");
    assert!(note.contains("lists cpu io memory pids"), "{note}");
    assert!(file.get("errors").is_none(), "a note, not an error: {file}");

    let out = harness::child_output("cli_child", &["host", "show"]);
    let text = harness::cli_text(&out);
    assert!(text.contains("participation.cpuset"), "{text}");
    assert!(text.contains("lacks the cpuset controller"), "{text}");
    assert!(
        text.contains("cpuset   no pin (cpuset = \"auto\")"),
        "{text}"
    );
}

/// A CPU without E-cores: `"auto"` pins nothing and says so; a list pins.
#[test]
fn without_e_cores_auto_pins_nothing_and_a_list_pins() {
    let sb = sandbox(&with_caps(PRESENT));
    tick();
    assert_eq!(caps(&sb), present_caps());
    let file = participation(&sb).unwrap();
    let note = file["cpuset"]["note"].as_str().unwrap();
    assert!(note.contains("not a hybrid Intel CPU"), "{note}");
    drop(sb);

    let mut sb = sandbox(&with_caps("cpu = 4\ncpuset = \"2-3,6\"\n"));
    hybrid(&mut sb, "cpuset cpu memory pids");
    tick();
    assert_eq!(
        caps(&sb),
        ["blut.slice AllowedCPUs=2-3,6", "blut.slice CPUQuota=400%"]
    );
    assert_eq!(participation(&sb).unwrap()["live"]["AllowedCPUs"], "2-3 6");
}
