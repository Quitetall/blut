// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-class unit properties (0.4 scheduling track, S1a;
//! docs/HOST_SCHEDULING.md section S1a) through the public API: what
//! `containment::node_caps::apply_node_scope` gives a node of each queue
//! class on each containment backend, from `[queue.class.<class>]` settings
//! parsed out of a `broker.toml` text.
//!
//! Pure: no systemd, no cgroup, no `/proc`, so it runs on every CI platform,
//! Windows included. How the `systemd` backend renders these caps on a
//! `systemd-run` command line is pinned in-crate (`containment::systemd`).

use blut::config::broker::BrokerConfig;
use blut::config::broker::classes::{OomPolicy, class_settings_for};
use blut::containment::CapSpec;
use blut::containment::node_caps::{IDLE_EXCEPT_WEIGHT, apply_node_scope};
use blut::jobs::NodeScope;
use blut_types::admission::QueueClass;

const GIB: u64 = 1024 * 1024 * 1024;

/// Every backend kind `node_caps` maps for.
const KINDS: [&str; 5] = ["systemd", "cgroup2", "windows-job-object", "rlimit", "bare"];

const CLASSES: [QueueClass; 3] = [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch];

/// A class table for each class. The engine ships no values; these are
/// fixtures.
const CONFIG: &str = r#"
[queue.class.interactive]
cpu_weight = 1000
io_weight = 500
cpu_quota_from_needs = true

[queue.class.ci]
cpu_weight = 200
oom_score_adjust = 400
oom_policy = "stop"
mem_high_from_needs = true
cpu_quota_from_needs = true

[queue.class.batch]
cpu_weight = "idle"
oom_score_adjust = 700
oom_policy = "kill"
cpu_quota_from_needs = false
mem_high = "16G"
swap_max = "infinity"
"#;

/// The nodes of the matrix: plain, holding a GPU, holding a pool slot, both.
const NODES: [(&str, &str); 4] = [
    ("plain", "cpu=4,ram=8G"),
    ("gpu", "cpu=4,ram=8G,gpu=1"),
    ("pool", "cpu=4,ram=8G,pool=heavy:1"),
    ("gpu+pool", "cpu=4,ram=8G,gpu=1,pool=heavy:2"),
];

fn config(text: &str) -> BrokerConfig {
    toml::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// What `LocalSystemd::cap_spec` gives by default: 44G, 40G, 12G.
fn launcher_caps() -> CapSpec {
    CapSpec::new()
        .with_mem_max(Some(44 * GIB))
        .with_mem_high(Some(40 * GIB))
        .with_swap_max(Some(12 * GIB))
}

/// Node 4 of `class`, with `needs` and the class settings `cfg` gives it.
fn node(cfg: &BrokerConfig, class: QueueClass, needs: &str) -> NodeScope {
    NodeScope::new(4, class)
        .with_needs(Some(needs.parse().unwrap()))
        .with_class_settings(class_settings_for(cfg, class))
}

fn caps_on(kind: &str, scope: &NodeScope) -> CapSpec {
    apply_node_scope(launcher_caps(), Some(scope), kind)
        .unwrap_or_else(|e| panic!("{kind} {:?}: {e}", scope.class))
}

/// 5 backend kinds × 3 classes × 4 nodes.
#[test]
fn the_class_matrix() {
    let cfg = config(CONFIG);
    for kind in KINDS {
        for class in CLASSES {
            for (name, needs) in NODES {
                let caps = caps_on(kind, &node(&cfg, class, needs));
                let at = format!("{kind} {class:?} {name}");
                match kind {
                    // Class properties dropped, as the cpu and io needs are;
                    // ram still lowers the cap.
                    "cgroup2" | "windows-job-object" => {
                        assert_eq!(caps, launcher_caps().with_mem_max(Some(8 * GIB)), "{at}");
                        continue;
                    }
                    "rlimit" | "bare" => {
                        assert_eq!(caps, CapSpec::new(), "{at}");
                        continue;
                    }
                    _ => {}
                }
                // systemd: ram lowers MemoryMax in every class.
                assert_eq!(caps.mem_max, Some(8 * GIB), "{at}");
                let holds = name != "plain";
                let expected = match class {
                    QueueClass::Interactive => launcher_caps()
                        .with_mem_max(Some(8 * GIB))
                        .with_cpu_quota_pct(Some(400))
                        .with_cpu_weight(Some(1000))
                        .with_io_weight(Some(500)),
                    QueueClass::Ci => launcher_caps()
                        .with_mem_max(Some(8 * GIB))
                        .with_mem_high(Some(8 * GIB))
                        .with_cpu_quota_pct(Some(400))
                        .with_cpu_weight(Some(200))
                        .with_oom_score_adjust(Some(400))
                        .with_oom_policy(Some(OomPolicy::Stop)),
                    QueueClass::Batch => launcher_caps()
                        .with_mem_max(Some(8 * GIB))
                        .with_mem_high(Some(16 * GIB))
                        .with_swap_max(Some(u64::MAX))
                        .with_cpu_idle(!holds)
                        .with_cpu_weight(holds.then_some(IDLE_EXCEPT_WEIGHT))
                        .with_oom_score_adjust(Some(700))
                        .with_oom_policy(Some(OomPolicy::Kill)),
                    other => panic!("unexpected class {other:?}"),
                };
                assert_eq!(caps, expected, "{at}");
            }
        }
    }
}

#[test]
fn gpu_and_pool_holders_never_go_idle_under_the_default_idle_except() {
    let cfg = config("[queue.class.batch]\ncpu_weight = \"idle\"\n");
    for kind in KINDS {
        for (name, needs) in NODES {
            let caps = caps_on(kind, &node(&cfg, QueueClass::Batch, needs));
            assert_eq!(
                caps.cpu_idle,
                kind == "systemd" && name == "plain",
                "{kind} {name}"
            );
        }
    }
}

#[test]
fn idle_except_gpu_lets_a_pooled_batch_node_go_idle() {
    let cfg = config("[queue.class.batch]\ncpu_weight = \"idle\"\nidle_except = [\"gpu\"]\n");
    for (name, needs, idle) in [
        ("plain", "cpu=4", true),
        ("pool", "cpu=4,pool=heavy:1", true),
        ("gpu", "cpu=4,gpu=1", false),
        ("gpu+pool", "cpu=4,gpu=1,pool=heavy:1", false),
    ] {
        let caps = caps_on("systemd", &node(&cfg, QueueClass::Batch, needs));
        assert_eq!(caps.cpu_idle, idle, "{name}");
        assert_eq!(
            caps.cpu_weight,
            (!idle).then_some(IDLE_EXCEPT_WEIGHT),
            "{name}"
        );
    }
    // An empty idle_except keeps nothing off idle.
    let cfg = config("[queue.class.batch]\ncpu_weight = \"idle\"\nidle_except = []\n");
    let caps = caps_on(
        "systemd",
        &node(&cfg, QueueClass::Batch, "gpu=1,pool=heavy:1"),
    );
    assert!(caps.cpu_idle);
}

#[test]
fn cpu_becomes_a_quota_only_while_cpu_quota_from_needs_is_on() {
    for (table, quota) in [
        // No class table: the default, off.
        ("", None),
        (
            "[queue.class.batch]\ncpu_quota_from_needs = true\n",
            Some(400),
        ),
        ("[queue.class.batch]\ncpu_weight = 10\n", None),
        ("[queue.class.batch]\ncpu_quota_from_needs = false\n", None),
    ] {
        let cfg = config(table);
        let caps = caps_on("systemd", &node(&cfg, QueueClass::Batch, "cpu=4"));
        assert_eq!(caps.cpu_quota_pct, quota, "{table:?}");
    }
    // Off: a quota the launcher gives stays; the need is admission-only.
    let cfg = config("[queue.class.batch]\ncpu_quota_from_needs = false\n");
    let caps = apply_node_scope(
        CapSpec::new().with_cpu_quota_pct(Some(50)),
        Some(&node(&cfg, QueueClass::Batch, "cpu=4")),
        "systemd",
    )
    .unwrap();
    assert_eq!(caps.cpu_quota_pct, Some(50));
}

#[test]
fn ram_only_lowers_mem_max_and_mem_high_from_needs_sets_mem_high() {
    let cfg = config("[queue.class.batch]\nmem_high_from_needs = true\n");
    for (needs, max, high) in [
        ("ram=8G", 8 * GIB, 8 * GIB),
        // Above the launcher's caps: neither is raised.
        ("ram=64G", 44 * GIB, 40 * GIB),
        ("ram=42G", 42 * GIB, 40 * GIB),
        // No ram: both stay.
        ("cpu=1", 44 * GIB, 40 * GIB),
    ] {
        let caps = caps_on("systemd", &node(&cfg, QueueClass::Batch, needs));
        assert_eq!(
            (caps.mem_max, caps.mem_high),
            (Some(max), Some(high)),
            "{needs}"
        );
    }
    // Without mem_high_from_needs, ram leaves MemoryHigh alone.
    let cfg = config("[queue.class.batch]\ncpu_weight = 5\n");
    let caps = caps_on("systemd", &node(&cfg, QueueClass::Batch, "ram=8G"));
    assert_eq!(
        (caps.mem_max, caps.mem_high),
        (Some(8 * GIB), Some(40 * GIB))
    );
}

#[test]
fn class_properties_are_dropped_off_systemd() {
    let cfg = config(CONFIG);
    for kind in ["cgroup2", "windows-job-object", "rlimit", "bare"] {
        for class in CLASSES {
            let caps = caps_on(kind, &node(&cfg, class, "cpu=1"));
            assert!(
                !caps.cpu_idle
                    && caps.cpu_weight.is_none()
                    && caps.io_weight.is_none()
                    && caps.oom_score_adjust.is_none()
                    && caps.oom_policy.is_none(),
                "{kind} {class:?}: {caps:?}"
            );
            assert_ne!(caps.mem_high, Some(16 * GIB), "{kind} {class:?}");
            assert_ne!(caps.swap_max, Some(u64::MAX), "{kind} {class:?}");
        }
    }
}

#[test]
fn without_class_settings_ram_and_io_map_and_cpu_sets_no_quota() {
    let cfg = config("");
    for class in CLASSES {
        let caps = caps_on("systemd", &node(&cfg, class, "cpu=4,ram=8G,io=200"));
        assert_eq!(
            caps,
            launcher_caps()
                .with_mem_max(Some(8 * GIB))
                .with_io_weight(Some(200)),
            "{class:?}"
        );
    }
    // The 0.3 mapping is one key away.
    let cfg = config("[queue.class.ci]\ncpu_quota_from_needs = true\n");
    let caps = caps_on(
        "systemd",
        &node(&cfg, QueueClass::Ci, "cpu=4,ram=8G,io=200"),
    );
    assert_eq!(caps.cpu_quota_pct, Some(400));
}

/// A class's OOMScoreAdjust reaches the caps only through `broker.toml`,
/// which refuses one below 0 or above 1000 (and `CapSpec` cannot hold one
/// below 0).
#[test]
fn an_oom_score_adjust_outside_0_to_1000_never_reaches_the_caps() {
    for (value, why) in [
        ("-1", "cannot lower OOMScoreAdjust"),
        ("1001", "outside 0..=1000"),
    ] {
        let text = format!("[queue.class.batch]\noom_score_adjust = {value}\n");
        let err = toml::from_str::<BrokerConfig>(&text)
            .expect_err(value)
            .to_string();
        assert!(err.contains(why), "{value}: {err}");
    }
    for value in [0, 100, 1000] {
        let cfg = config(&format!(
            "[queue.class.batch]\noom_score_adjust = {value}\n"
        ));
        let caps = caps_on("systemd", &node(&cfg, QueueClass::Batch, "cpu=1"));
        assert_eq!(caps.oom_score_adjust, Some(value));
    }
}
