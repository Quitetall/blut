// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Interactive triggers (PT-GAME, docs/PARTICIPATION.md P6): Feral GameMode,
//! a fullscreen window, a named process or another program's GPU use selects
//! a named participation profile on the presence tick, and the profile
//! reverts when the trigger ends.
//!
//! The real CLI (`blut queue tick`) runs against the presence tick's
//! sandbox (tests/fixtures/presence_tick/harness.rs). Every source is a
//! stand-in: `$BLUT_BUSCTL` and `$BLUT_XPROP` are shell scripts reading
//! files, `$BLUT_PROC_ROOT` is a directory of fake processes, and
//! `nvidia-smi` on `PATH` prints a recorded `pmon` table. Caps go through the
//! participation `systemctl` stand-in, so the user's systemd manager is never
//! called and no GPU is touched. Linux only: shims and flock.
#![cfg(target_os = "linux")]

#[path = "fixtures/presence_tick/harness.rs"]
mod harness;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use blut_types::admission::QueueClass;
use harness::{Sandbox, blut, broker, tick};

#[test]
#[ignore = "child-process entry for the CLI cases"]
fn cli_child() {
    harness::child_main();
}

/// `[queue.slices]` so the caps go on `blut.slice`, a `game` profile that
/// caps CPU at 10% and freezes batch work, and the `triggers` (whole
/// `[[presence.triggers]]` tables).
fn config(triggers: &str) -> String {
    broker(
        &[],
        &format!(
            "[queue.slices]\nci = \"blut-ci.slice\"\nbatch = \"blut-batch.slice\"\n\n\
             [presence.profiles.game]\nclasses = [\"ci\", \"batch\"]\ncpu = \"10%\"\n\
             freeze_batch = true\n\n{triggers}"
        ),
    )
}

fn trigger(source: &str, extra: &str) -> String {
    format!("[[presence.triggers]]\nsource = \"{source}\"\nprofile = \"game\"\n{extra}\n")
}

fn script(path: &Path, body: &str) {
    std::fs::write(path, format!("#!/bin/sh\n{body}")).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A sandbox with the participation `systemctl` stand-in and a stand-in for
/// every trigger source, all reading files under `<sandbox>/sources`.
fn sandbox(broker: &str) -> Sandbox {
    let mut sb = Sandbox::new(broker);
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    sb.set(
        "BLUT_SYSTEMCTL",
        Some(
            root.join("tests/fixtures/participation/systemctl-shim.sh")
                .into(),
        ),
    );
    // No efficiency cores (an empty /sys): the game profile's default
    // `cpuset = "auto"` pins nothing here, whatever CPU runs the tests.
    let sysfs = sb.path().join("sysfs");
    std::fs::create_dir_all(&sysfs).unwrap();
    sb.set("BLUT_SYSFS_ROOT", Some(sysfs.into()));
    let src = sources(&sb);
    let bin = src.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(src.join("proc/self")).unwrap();
    let d = src.display();
    // busctl: `i N` while `gamemode` holds N, else GameMode is not there.
    script(
        &bin.join("busctl"),
        &format!(
            "echo \"$*\" >> {d}/busctl.log\n\
             if [ -e {d}/gamemode ]; then echo \"i $(cat {d}/gamemode)\"; exit 0; fi\n\
             echo 'Failed to get property ClientCount on interface \
             com.feralinteractive.GameMode: The name is not activatable' >&2\nexit 1\n"
        ),
    );
    // xprop: the active window is 0x4a00007 while `window_state` exists.
    script(
        &bin.join("xprop"),
        &format!(
            "case \"$1\" in\n\
             -root) if [ -e {d}/window_state ]; then \
             echo '_NET_ACTIVE_WINDOW(WINDOW): window id # 0x4a00007'; \
             else echo '_NET_ACTIVE_WINDOW(WINDOW): window id # 0x0'; fi ;;\n\
             -id) [ \"$2\" = 0x4a00007 ] || exit 9; cat {d}/window_state ;;\n\
             esac\n"
        ),
    );
    // nvidia-smi pmon: the recorded table in `pmon`.
    script(
        &bin.join("nvidia-smi"),
        &format!("[ \"$1\" = pmon ] || exit 1\ncat {d}/pmon\n"),
    );
    sb.set("BLUT_BUSCTL", Some(bin.join("busctl").into()));
    sb.set("BLUT_XPROP", Some(bin.join("xprop").into()));
    sb.set("BLUT_PROC_ROOT", Some(src.join("proc").into()));
    let path = std::env::var_os("PATH").unwrap_or_default();
    let mut dirs = vec![bin];
    dirs.extend(std::env::split_paths(&path));
    sb.set("PATH", Some(std::env::join_paths(dirs).unwrap()));
    sb
}

fn sources(sb: &Sandbox) -> PathBuf {
    sb.path().join("sources")
}

fn set_source(sb: &Sandbox, name: &str, value: Option<&str>) {
    let path = sources(sb).join(name);
    match value {
        Some(v) => std::fs::write(path, v).unwrap(),
        None => {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// A fake process `pid` named `comm` in `cgroup`.
fn process(sb: &Sandbox, pid: u32, comm: &str, cgroup: &str) {
    let dir = sources(sb).join("proc").join(pid.to_string());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("comm"), format!("{comm}\n")).unwrap();
    std::fs::write(dir.join("cmdline"), format!("/opt/{comm}\0")).unwrap();
    std::fs::write(dir.join("cgroup"), format!("0::{cgroup}\n")).unwrap();
}

fn kill(sb: &Sandbox, pid: u32) {
    std::fs::remove_dir_all(sources(sb).join("proc").join(pid.to_string())).unwrap();
}

fn cpus() -> u64 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u64)
}

/// `<slice> <property>=<value>` each time a capped property in force
/// changed so far, as the stand-in's user manager loaded it (an empty value:
/// back to the slice's own).
fn sets(sb: &Sandbox) -> Vec<String> {
    sb.calls_of("caps")
        .iter()
        .map(|line| line.split_once('|').map_or("", |(_, c)| c).to_string())
        .collect()
}

fn quota(sb: &Sandbox) -> String {
    let _ = sb;
    format!("blut.slice CPUQuota={}%", 10 * cpus())
}

/// The profile `presence.json` records a trigger for, if any.
fn trigger_profile(sb: &Sandbox) -> Option<String> {
    sb.presence()["trigger"]["profile"]
        .as_str()
        .map(String::from)
}

/// Run a tick with `on`, then one with `off`, and check that the first
/// selects `game` (its CPU cap is set) and the second reverts (the cap is
/// lifted and `presence.json` has no trigger).
fn selects_and_reverts(sb: &Sandbox, on: impl Fn(), off: impl Fn(), what: &str) {
    tick();
    assert_eq!(trigger_profile(sb), None, "{what}: no trigger before");
    assert!(sets(sb).is_empty(), "{what}: present caps nothing");

    on();
    tick();
    assert_eq!(trigger_profile(sb).as_deref(), Some("game"), "{what}");
    assert_eq!(sets(sb), [quota(sb)], "{what}: the game profile's cap");
    let started = sb.events("presence_trigger");
    assert_eq!(started.len(), 1, "{what}: {started:?}");
    assert_eq!(started[0]["to_profile"], "game");

    off();
    tick();
    assert_eq!(trigger_profile(sb), None, "{what}: reverted");
    assert_eq!(
        sets(sb),
        [quota(sb), "blut.slice CPUQuota=".to_string()],
        "{what}: the cap is lifted"
    );
    let events = sb.events("presence_trigger");
    assert_eq!(events.len(), 2, "{what}: {events:?}");
    assert_eq!(events[1]["from_profile"], "game");
    assert!(events[1]["to_profile"].is_null());
}

#[test]
fn gamemode_selects_its_profile_and_reverts_when_the_game_ends() {
    let sb = sandbox(&config(&trigger("gamemode", "")));
    set_source(&sb, "gamemode", Some("0"));
    selects_and_reverts(
        &sb,
        || set_source(&sb, "gamemode", Some("1")),
        // GameMode itself goes away: missing, not an error.
        || set_source(&sb, "gamemode", None),
        "gamemode",
    );
    let log = std::fs::read_to_string(sources(&sb).join("busctl.log")).unwrap();
    assert!(
        log.lines().all(|l| l
            == "--user get-property com.feralinteractive.GameMode \
                /com/feralinteractive/GameMode com.feralinteractive.GameMode ClientCount"),
        "{log}"
    );
    let readings = &sb.presence()["readings"];
    assert!(
        readings["gamemode_clients"]["missing"]
            .as_str()
            .is_some_and(|w| w.contains("GameMode is not running")),
        "{readings}"
    );
}

#[test]
fn a_fullscreen_window_selects_its_profile_and_reverts() {
    let sb = sandbox(&config(&trigger("fullscreen", "")));
    selects_and_reverts(
        &sb,
        || {
            set_source(
                &sb,
                "window_state",
                Some("_NET_WM_STATE(ATOM) = _NET_WM_STATE_FOCUSED, _NET_WM_STATE_FULLSCREEN\n"),
            )
        },
        || {
            set_source(
                &sb,
                "window_state",
                Some("_NET_WM_STATE(ATOM) = _NET_WM_STATE_FOCUSED\n"),
            )
        },
        "fullscreen",
    );
}

#[test]
fn a_named_process_selects_its_profile_and_reverts() {
    let sb = sandbox(&config(&trigger(
        "process",
        "names = [\"factorio\", \"Game.exe\"]",
    )));
    process(&sb, 100, "bash", "/session.slice/a.scope");
    selects_and_reverts(
        &sb,
        || process(&sb, 200, "factorio", "/app.slice/app-steam.scope"),
        || kill(&sb, 200),
        "process",
    );
    assert_eq!(
        sb.presence()["readings"]["process_count:factorio,Game.exe"],
        0.0
    );
}

const PMON_HEAD: &str = "# gpu   pid  type  fb  ccpm  command\n# Idx   #  C/G  MB  MB  name\n\
                         0  3489  C+G  151  0  kwin_wayland\n0  4000  C  9800  0  python\n";

#[test]
fn foreign_gpu_use_selects_its_profile_and_blut_s_own_does_not() {
    let sb = sandbox(&config(&trigger("gpu_foreign", "above_mib = 1024")));
    process(
        &sb,
        3489,
        "kwin_wayland",
        "/session.slice/plasma-kwin_wayland.service",
    );
    // BLUT's own trainer holds 9800 MiB: it never counts.
    process(
        &sb,
        4000,
        "python",
        "/blut-batch.slice/blut-train-0.service",
    );
    process(&sb, 6000, "Game.exe", "/app.slice/app-steam.scope");
    set_source(&sb, "pmon", Some(PMON_HEAD));
    selects_and_reverts(
        &sb,
        || {
            set_source(
                &sb,
                "pmon",
                Some(&format!("{PMON_HEAD}0  6000  G  3500  0  Game.exe\n")),
            )
        },
        || set_source(&sb, "pmon", Some(PMON_HEAD)),
        "gpu_foreign",
    );
    assert_eq!(sb.presence()["readings"]["gpu_foreign_mib"], 151.0);
}

#[test]
fn a_trigger_lingers_then_reverts_and_an_override_wins() {
    let sb = sandbox(&config(&trigger("gamemode", "linger_secs = 2")));
    set_source(&sb, "gamemode", Some("1"));
    tick();
    assert_eq!(sets(&sb), [quota(&sb)]);
    set_source(&sb, "gamemode", Some("0"));
    tick();
    assert_eq!(
        trigger_profile(&sb).as_deref(),
        Some("game"),
        "within linger_secs"
    );
    assert!(
        sb.presence()["trigger"]["why"]
            .as_str()
            .unwrap()
            .contains("lingers")
    );
    std::thread::sleep(std::time::Duration::from_millis(2100));
    tick();
    assert_eq!(trigger_profile(&sb), None);
    assert_eq!(sets(&sb).last().unwrap(), "blut.slice CPUQuota=");

    // An override ends the trigger's say while it lasts.
    set_source(&sb, "gamemode", Some("1"));
    tick();
    assert_eq!(sets(&sb).last().unwrap(), &quota(&sb));
    blut(&["host", "presence", "set", "away", "--for", "5m"]).unwrap();
    tick();
    assert_eq!(
        sets(&sb).last().unwrap(),
        "blut.slice CPUQuota=",
        "the away override lifts the game profile's cap"
    );
    blut(&["host", "presence", "clear"]).unwrap();
    tick();
    assert_eq!(sets(&sb).last().unwrap(), &quota(&sb));
}

/// The host check of 2026-12-20: the tick after a game came 37 s late,
/// with `presence.json` older than three ticks. The trigger was in force
/// (its caps were on the slice), so its end is logged and the caps lifted,
/// though the stored state is too old to believe.
#[test]
fn a_trigger_end_is_logged_when_the_next_tick_comes_late() {
    let sb = sandbox(&config(&trigger("gamemode", "")));
    set_source(&sb, "gamemode", Some("1"));
    tick();
    assert_eq!(trigger_profile(&sb).as_deref(), Some("game"));
    assert_eq!(sets(&sb), [quota(&sb)]);
    set_source(&sb, "gamemode", None);
    // Past three one-second ticks: the stored record is stale.
    std::thread::sleep(std::time::Duration::from_millis(3500));
    tick();
    assert_eq!(trigger_profile(&sb), None);
    assert_eq!(sets(&sb).last().unwrap(), "blut.slice CPUQuota=");
    let events = sb.events("presence_trigger");
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(events[1]["from"], "gamemode", "{events:?}");
    assert_eq!(events[1]["from_profile"], "game", "{events:?}");
    assert!(events[1]["to"].is_null(), "{events:?}");
}

/// A late tick still lingers a trigger from when its source was last seen.
#[test]
fn a_late_tick_lingers_from_the_stored_trigger() {
    let sb = sandbox(&config(&trigger("gamemode", "linger_secs = 60")));
    set_source(&sb, "gamemode", Some("1"));
    tick();
    set_source(&sb, "gamemode", None);
    std::thread::sleep(std::time::Duration::from_millis(3500));
    tick();
    assert_eq!(
        trigger_profile(&sb).as_deref(),
        Some("game"),
        "within linger_secs of the last sight: {}",
        sb.presence()
    );
    assert_eq!(sb.events("presence_trigger").len(), 1, "no end yet");
    assert_eq!(sets(&sb), [quota(&sb)], "the caps stay");
}

#[test]
fn a_freeze_batch_profile_freezes_while_in_force_and_thaws_when_it_ends() {
    let sb = sandbox(&config(&trigger("gamemode", "")));
    let ledger = sb.ledger();
    let leases = [
        sb.lease(&ledger, "b1", QueueClass::Batch, "cpu=1", true, 10),
        sb.lease(&ledger, "b2", QueueClass::Batch, "cpu=1", true, 20),
        sb.lease(&ledger, "c1", QueueClass::Ci, "cpu=1", true, 30),
    ];
    tick();
    assert!(!sb.frozen("b1") && !sb.frozen("b2"));

    set_source(&sb, "gamemode", Some("1"));
    tick();
    tick();
    assert!(
        sb.frozen("b1") && sb.frozen("b2"),
        "one batch node per tick"
    );
    assert!(!sb.frozen("c1"), "ci work is never frozen");
    let record = sb.pause_record("b2").unwrap();
    assert_eq!(record["origin"]["kind"], "presence");
    assert_eq!(record["origin"]["resource"], "trigger", "{record}");
    // Calm pressure while present thaws CPU-pressure freezes, not these.
    tick();
    assert!(sb.frozen("b1") && sb.frozen("b2"));

    set_source(&sb, "gamemode", None);
    tick();
    assert!(!sb.frozen("b1") && !sb.frozen("b2"), "thawed when it ends");
    let thaws = sb.events("presence_thaw");
    assert_eq!(thaws.len(), 2, "{thaws:?}");
    assert!(thaws.iter().all(|t| t["reason"] == "trigger_ended"));
    drop(leases);
}

/// Preemption follows the profile in force, the same one the caps follow
/// (PT-CAP, PT-GAME, PT-GPU): an override wins over a trigger, and a
/// trigger whose profile takes the GPU preempts a preemptible GPU lease.
#[test]
fn preemption_follows_the_profile_the_caps_follow() {
    let mut sb = sandbox(
        "[queue]\nlegacy_gpu_lock = false\ncapacity = { cpu = 8, ram = \"16G\", gpu = 1 }\n\n\
         [presence]\ntick_secs = 1\nconfirm_ticks = 1\n\n\
         [presence.profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\n\
         [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
    );
    sb.set("BLUT_GPU_INVENTORY", Some("1".into()));
    set_source(&sb, "gamemode", Some("0"));
    let ledger = sb.ledger();
    let q = harness::query("g1", QueueClass::Batch, "cpu=1,gpu=1", false)
        .with_meta(blut_types::sched::TicketMeta::new().with_preemptible(true));
    let lease = harness::admit(&ledger, &q);
    tick();
    assert!(
        sb.events("presence_preempt").is_empty(),
        "nothing takes the GPU"
    );

    // The game is on, but an away override is in force: it ends the
    // trigger's say over the caps, and so over the GPU.
    blut(&["host", "presence", "set", "away", "--for", "5m"]).unwrap();
    set_source(&sb, "gamemode", Some("1"));
    tick();
    assert!(
        sb.events("presence_preempt").is_empty(),
        "the override wins over the trigger: {:?}",
        sb.events("presence_preempt")
    );

    // Without the override the trigger's profile is in force and takes it.
    blut(&["host", "presence", "clear"]).unwrap();
    tick();
    let preempts = sb.events("presence_preempt");
    assert_eq!(preempts.len(), 1, "{preempts:?}");
    assert_eq!(preempts[0]["job_id"], "g1", "{preempts:?}");
    assert_eq!(preempts[0]["profile"], "game", "{preempts:?}");
    drop(lease);
}

/// Owner decision of 2027-01-01 (docs/PARTICIPATION.md P16): a mode set
/// live comes before presence detection. `responsive --paused` runs the
/// responsive profile, holds new starts of its classes and freezes the
/// freezable batch work as a `freeze_batch` profile does; `--reset` returns
/// to broker.toml's mode and thaws them; `background` lifts the caps while
/// present; an override still comes first. `show` says which rule is in
/// force and why.
#[test]
fn a_live_mode_chooses_the_profile_pauses_and_resets() {
    let mut sb = sandbox(&broker(
        &[],
        "[queue.slices]\nci = \"blut-ci.slice\"\nbatch = \"blut-batch.slice\"\n\n\
         [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"10%\"\n",
    ));
    // Plenty free: the free-memory budget of present and background holds
    // nothing here, whatever the test host has free.
    let meminfo = sb.path().join("meminfo");
    std::fs::write(
        &meminfo,
        "MemTotal:       67108864 kB\nMemAvailable:   60000000 kB\n",
    )
    .unwrap();
    sb.set("BLUT_MEMINFO", Some(meminfo.into()));
    sb.present();
    let show = || -> serde_json::Value {
        let out = harness::child_output("cli_child", &["host", "presence", "show", "--json"]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_str(&harness::cli_text(&out)).unwrap()
    };
    let ledger = sb.ledger();
    let leases = [
        sb.lease(&ledger, "b1", QueueClass::Batch, "cpu=1", true, 10),
        sb.lease(&ledger, "b2", QueueClass::Batch, "cpu=1", true, 20),
        sb.lease(&ledger, "c1", QueueClass::Ci, "cpu=1", true, 30),
    ];
    tick();
    assert_eq!(sets(&sb), [quota(&sb)], "present caps the CPU");
    let view = show();
    assert_eq!(view["rule"]["by"], "detection", "{view:#}");
    assert_eq!(view["rule"]["mode"], "auto", "{view:#}");
    assert_eq!(view["rule"]["mode_source"], "broker.toml", "{view:#}");
    assert!(
        view["precedence"]
            .as_str()
            .unwrap()
            .starts_with("an override (`blut host presence set`) > a time window"),
        "{view:#}"
    );

    blut(&[
        "host",
        "presence",
        "mode",
        "responsive",
        "--paused",
        "--reason",
        "a call",
    ])
    .unwrap();
    let view = show();
    assert_eq!(view["profile"], "present", "{view:#}");
    assert_eq!(view["rule"]["by"], "mode", "{view:#}");
    assert_eq!(view["rule"]["paused"], true, "{view:#}");
    assert_eq!(view["rule"]["mode_source"], "set", "{view:#}");
    tick();
    tick();
    assert!(
        sb.frozen("b1") && sb.frozen("b2"),
        "one batch node per tick"
    );
    assert!(!sb.frozen("c1"), "ci work is never frozen");
    let record = sb.pause_record("b2").unwrap();
    assert_eq!(record["origin"]["resource"], "trigger", "{record}");
    assert!(
        record["reason"]
            .as_str()
            .is_some_and(|r| r.contains("mode responsive")),
        "{record}"
    );
    // Nothing new of the responsive profile's classes starts.
    let q = harness::query("b3", QueueClass::Batch, "cpu=1", true);
    assert!(
        harness::poll(&ledger, &q).is_err(),
        "a new batch start waits"
    );
    let entries = blut::broker::ledger::queue_entries().unwrap();
    let b3 = entries.iter().find(|e| e.job_id == "b3").unwrap();
    assert!(
        b3.holds.iter().any(|h| h.rule == "presence.paused"),
        "{:?}",
        b3.holds
    );
    let i1 = harness::query("i1", QueueClass::Interactive, "cpu=1", false);
    drop(harness::admit(&ledger, &i1));

    blut(&["host", "presence", "mode", "--reset"]).unwrap();
    tick();
    assert!(!sb.frozen("b1") && !sb.frozen("b2"), "thawed on reset");
    let thaws = sb.events("presence_thaw");
    assert!(
        thaws.iter().all(|t| t["reason"] == "trigger_ended"),
        "{thaws:?}"
    );
    drop(harness::admit(&ledger, &q));

    // Background while present: no CPU cap; an override still wins.
    blut(&["host", "presence", "mode", "background"]).unwrap();
    tick();
    assert_eq!(
        sets(&sb).last().map(String::as_str),
        Some("blut.slice CPUQuota="),
        "background lifts present's cap: {:?}",
        sets(&sb)
    );
    assert_eq!(show()["profile"], "background");
    blut(&["host", "presence", "set", "present", "--for", "5m"]).unwrap();
    let view = show();
    assert_eq!(
        (view["profile"].as_str(), view["rule"]["by"].as_str()),
        (Some("present"), Some("override"))
    );
    drop(leases);
}

/// `--paused` and `--limited` belong to responsive; `mode` needs a mode or
/// `--reset`; presence off changes nothing.
#[test]
fn the_mode_command_refuses_what_means_nothing() {
    let _sb = sandbox(&broker(&[], ""));
    for args in [
        &["host", "presence", "mode", "background", "--paused"][..],
        &["host", "presence", "mode"][..],
        &["host", "presence", "mode", "turbo"][..],
        &["host", "presence", "mode", "auto", "--reset"][..],
    ] {
        assert!(blut(args).is_err(), "{args:?}");
    }
    let out = harness::child_output("cli_child", &["host", "presence", "--help"]);
    let help = harness::cli_text(&out);
    assert!(
        help.contains(
            "an override (`blut host presence set`) > a time window ([[presence.windows]]) > the \
             mode"
        ),
        "{help}"
    );
}
