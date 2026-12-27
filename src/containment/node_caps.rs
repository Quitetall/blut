// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-node caps from the node scope: what a plan node's class settings,
//! declared needs and slice become on the containment backend that runs its
//! processes (general runner, #138; per-class settings, 0.4,
//! docs/HOST_SCHEDULING.md section S1a).
//!
//! Three layers, in order: the launcher's base caps, lowered to the host's
//! RAM ceiling ([`NodeScope::ram_ceiling`]: what BLUT may commit of the RAM
//! of the host the node runs on, by that host's own `broker.toml`; the
//! built-in 44G/40G are no cap on a smaller host), then the node's class
//! settings (`[queue.class.<class>]`, [`NodeScope::class_settings`]), then
//! the node's declared needs.
//!
//! | Node scope | `systemd` | `cgroup2`, `windows-job-object` | `rlimit`, `bare` |
//! |---|---|---|---|
//! | host `ram_ceiling` | the launcher's `mem_max`: at most it; `mem_high`: at most seven eighths of it | `mem_max`, as for systemd | no caps |
//! | class `mem_max`, `mem_high`, `swap_max` | replace the launcher's (a size, or `infinity`) | not applied | no caps |
//! | class `cpu_weight` | `cpu_weight`, or `cpu_idle` (see below) | not applied | no caps |
//! | class `io_weight` | `io_weight` | not applied | no caps |
//! | class `oom_score_adjust`, `oom_policy` | `oom_score_adjust`, `oom_policy` | not applied | no caps |
//! | `ram` | `mem_max`: the smaller of it and the one before | `mem_max`, as for systemd | no caps |
//! | `ram`, with class `mem_high_from_needs` | `mem_high`: the smaller of it and the one before | not applied | no caps |
//! | `cpu` (millicores) | `cpu_quota_pct` = millicores / 10, rounded up, only while class `cpu_quota_from_needs` is on (default off) | not applied | no caps |
//! | `io` weight | `io_weight` | not applied | no caps |
//! | slice | `slice` | refused | refused |
//!
//! "Not applied" is admission-only: the need counts against the host's
//! capacity when the node is admitted and `[queue.admission]` gates that
//! resource (cpu and ram are not gated by default), and the class settings
//! are dropped, as the `cpu` and `io` needs are. With
//! `cpu_quota_from_needs = false` (the default), `cpu` is admission-only on
//! `systemd` too, and the class `cpu_weight` is what shares the CPU.
//!
//! **Idle.** A node that would get the idle CPU weight but holds what its
//! class's `idle_except` names (a GPU, any pool slot; both by default) gets
//! a numeric weight instead: the launcher's, else
//! [`IDLE_EXCEPT_WEIGHT`]. An idle unit runs only on CPU time nothing else
//! wants, so an idle node holding a GPU or a pool slot could keep a waiting
//! `ci` node from what it holds for as long as the desktop is busy.
//!
//! Only the `systemd` backend renders a slice (`--slice=` on the transient
//! `.service` unit, `containment::systemd`), so a node whose scope carries a
//! slice is refused everywhere else: it never runs silently outside its
//! slice (fail closed, docs/GENERAL_RUNNER.md section 2). systemd enforces
//! the properties; nothing here writes a cgroup file.

use blut_types::admission::{QueueClass, ResourceNeeds};

use crate::config::broker::classes::{ClassSettings, CpuWeight};
use crate::error::{Result, TrainError};
use crate::jobs::NodeScope;

use super::CapSpec;

/// The CPU weight of a node kept off the idle weight by `idle_except` when
/// the launcher gives it none: systemd's default, the weight of every unit
/// that sets none.
pub const IDLE_EXCEPT_WEIGHT: u64 = 100;

/// The caps for a process of the node in `scope`, starting from the
/// launcher's `base` caps, for the containment backend `backend_kind`
/// ([`Containment::kind`](super::Containment::kind)).
///
/// With no scope, `base` is returned as it is. With one, the node's class
/// settings and needs map as the module table says: `ram` lowers `mem_max`
/// (never raises it), `cpu` sets a CPU quota (only when the class turns
/// `cpu_quota_from_needs` on) and `io` an IO weight where the backend
/// applies them, and the scope's slice replaces `base`'s. The class settings
/// apply on `systemd` only. `rlimit` and `bare` get no caps at all, as
/// `LocalSystemd::spawn_contained_with` already does for `rlimit`. An
/// undeclared need (`cpu` or `ram` 0, no `io`) changes nothing, and so does
/// a scope without class settings.
///
/// Errors when the result would carry a slice (the scope's, or one already in
/// `base`) and the backend is not `systemd`, naming the node, its class and
/// the slice; and on `systemd` when a class memory setting is 0 bytes or a
/// percentage, which this build does not apply. Pure: no filesystem or
/// process access.
pub fn apply_node_scope(
    base: CapSpec,
    scope: Option<&NodeScope>,
    backend_kind: &str,
) -> Result<CapSpec> {
    let Some(scope) = scope else {
        refuse_slice_off_systemd(None, &base, backend_kind)?;
        return Ok(base);
    };
    let wanted = CapSpec {
        slice: scope.slice.clone().or_else(|| base.slice.clone()),
        ..base.clone()
    };
    refuse_slice_off_systemd(Some(scope), &wanted, backend_kind)?;
    let base = under_ceiling(base, scope.ram_ceiling);
    let wanted = under_ceiling(wanted, scope.ram_ceiling);
    let needs = scope.needs.as_ref();
    let ram = needs.map_or(0, |n| n.ram_bytes);
    Ok(match backend_kind {
        "systemd" => {
            let defaults = ClassSettings::default();
            let settings = scope.class_settings.as_ref().unwrap_or(&defaults);
            let classed = with_class_settings(wanted, scope.class, settings)?;
            with_needs(classed, settings, needs)
        }
        "cgroup2" | "windows-job-object" => CapSpec {
            mem_max: lowered(base.mem_max, ram),
            ..base
        },
        "rlimit" | "bare" => CapSpec::new(),
        // A backend the table does not know applies nothing from the needs
        // or the class (and was refused a slice above).
        _ => base,
    })
}

/// `caps` with `mem_max` at most `ceiling` and `mem_high` at most seven
/// eighths of it (the share `[presence]` gives `MemoryHigh=` too), so
/// reclaim starts before the hard cap. Never raised; no ceiling changes
/// nothing.
fn under_ceiling(mut caps: CapSpec, ceiling: Option<u64>) -> CapSpec {
    let Some(ceiling) = ceiling.filter(|c| *c > 0) else {
        return caps;
    };
    caps.mem_max = Some(caps.mem_max.map_or(ceiling, |cap| cap.min(ceiling)));
    let high = ceiling / 8 * 7;
    caps.mem_high = caps.mem_high.map(|cap| cap.min(high));
    caps
}

/// `current` lowered to `need` bytes when the node declares any: never
/// raised, and the need itself when there is no current value.
fn lowered(current: Option<u64>, need: u64) -> Option<u64> {
    match (need, current) {
        (0, current) => current,
        (need, Some(current)) => Some(current.min(need)),
        (need, None) => Some(need),
    }
}

/// The class layer on `systemd`: each setting the class gives replaces the
/// launcher's.
fn with_class_settings(
    mut caps: CapSpec,
    class: QueueClass,
    settings: &ClassSettings,
) -> Result<CapSpec> {
    for (key, setting, slot) in [
        ("mem_max", &settings.mem_max, &mut caps.mem_max),
        ("mem_high", &settings.mem_high, &mut caps.mem_high),
        ("swap_max", &settings.swap_max, &mut caps.swap_max),
    ] {
        if let Some(text) = setting {
            *slot = Some(class_memory(class, key, text)?);
        }
    }
    match settings.cpu_weight {
        Some(CpuWeight::Weight(weight)) => {
            caps.cpu_weight = Some(u64::from(weight));
            caps.cpu_idle = false;
        }
        Some(CpuWeight::Idle) => caps.cpu_idle = true,
        None => {}
    }
    if let Some(weight) = settings.io_weight {
        caps.io_weight = Some(u64::from(weight));
    }
    if settings.oom_score_adjust.is_some() {
        caps.oom_score_adjust = settings.oom_score_adjust;
    }
    if settings.oom_policy.is_some() {
        caps.oom_policy = settings.oom_policy;
    }
    Ok(caps)
}

/// The needs layer on `systemd`, then the idle guard.
fn with_needs(
    mut caps: CapSpec,
    settings: &ClassSettings,
    needs: Option<&ResourceNeeds>,
) -> CapSpec {
    let ram = needs.map_or(0, |n| n.ram_bytes);
    caps.mem_max = lowered(caps.mem_max, ram);
    if settings.mem_high_from_needs {
        caps.mem_high = lowered(caps.mem_high, ram);
    }
    let cpu_millis = needs.map_or(0, |n| n.cpu_millis);
    if settings.cpu_quota_from_needs && cpu_millis > 0 {
        // Rounded up: a declared fraction of a core is never a 0 % quota.
        caps.cpu_quota_pct = Some(cpu_millis.div_ceil(10));
    }
    if let Some(io) = needs.and_then(|n| n.io.as_ref()) {
        caps.io_weight = Some(u64::from(io.weight));
    }
    if caps.cpu_idle {
        let idle = settings
            .clone()
            .with_cpu_weight(CpuWeight::Idle)
            .cpu_weight_for(needs);
        if idle != Some(CpuWeight::Idle) {
            caps.cpu_idle = false;
            caps.cpu_weight = Some(caps.cpu_weight.unwrap_or(IDLE_EXCEPT_WEIGHT));
        } else {
            caps.cpu_weight = None;
        }
    }
    caps
}

/// A class memory setting (`48G` or `infinity`; checked at parse) in bytes:
/// `infinity` is `u64::MAX`, which the systemd backend renders as
/// `infinity`.
///
/// Refused: 0 bytes, since BLUT never passes systemd a 0 limit (it would
/// read as none), and a percentage (`50%`), which `broker.toml` parses but
/// this build does not apply: turning it into bytes would take the host's
/// memory size, which only the admission probe reads (ADR 0034), and
/// `mem_high_from_needs` needs bytes to compare with a node's `ram`.
fn class_memory(class: QueueClass, key: &str, text: &str) -> Result<u64> {
    let text = text.trim();
    let what = || format!("[queue.class.{class}] {key} = {text:?}");
    if text == "infinity" {
        return Ok(u64::MAX);
    }
    if text.ends_with('%') {
        return Err(TrainError::other(format!(
            "{}: a percentage is not applied in this build; give a size such as 48G, or \
             infinity",
            what()
        )));
    }
    let bytes = format!("ram={text}")
        .parse::<ResourceNeeds>()
        .map_err(|e| TrainError::other(format!("{}: {e}", what())))?
        .ram_bytes;
    if bytes == 0 {
        return Err(TrainError::other(format!(
            "{}: a limit of 0 bytes reads as no limit to systemd; give at least 1 byte, \
             or infinity for none",
            what()
        )));
    }
    Ok(bytes)
}

/// Err when `caps` carries a slice and `backend_kind` is not `systemd`.
fn refuse_slice_off_systemd(
    scope: Option<&NodeScope>,
    caps: &CapSpec,
    backend_kind: &str,
) -> Result<()> {
    let Some(slice) = caps.slice.as_deref() else {
        return Ok(());
    };
    if backend_kind == "systemd" {
        return Ok(());
    }
    Err(TrainError::other(match scope {
        Some(scope) if scope.slice.as_deref() == Some(slice) => format!(
            "node {idx}: class {class} runs in {slice}, which needs the systemd containment \
             backend; this host selected {backend_kind}. Start a user systemd manager or \
             remove [queue.slices].{class}",
            idx = scope.node_idx,
            class = scope.class,
        ),
        Some(scope) => format!(
            "node {idx}: its caps name slice {slice}, which needs the systemd containment \
             backend; this host selected {backend_kind}",
            idx = scope.node_idx,
        ),
        None => format!(
            "caps name slice {slice}, which needs the systemd containment backend; this host \
             selected {backend_kind}"
        ),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::broker::BrokerConfig;
    use crate::config::broker::classes::{OomPolicy, class_settings_for};

    const GIB: u64 = 1024 * 1024 * 1024;
    const KINDS: [&str; 5] = ["systemd", "cgroup2", "windows-job-object", "rlimit", "bare"];

    /// What `LocalSystemd::cap_spec` gives by default: 44G, 40G, 12G.
    fn launcher_caps() -> CapSpec {
        CapSpec::new()
            .with_mem_max(Some(44 * GIB))
            .with_mem_high(Some(40 * GIB))
            .with_swap_max(Some(12 * GIB))
    }

    /// Node 5 of a `ci` launch with these needs and no slice.
    fn scope(needs: &str) -> NodeScope {
        NodeScope::new(5, QueueClass::Ci).with_needs(Some(needs.parse().unwrap()))
    }

    /// [`scope`] in a class that maps `cpu=` to `CPUQuota=`.
    fn quota_scope(needs: &str) -> NodeScope {
        scope(needs).with_class_settings(Some(ClassSettings::new().with_cpu_quota_from_needs(true)))
    }

    /// Item 3 (2026-12-27): a node on an 11 GB host got MemoryMax=44G and
    /// MemoryHigh=40G, the launcher's built-in figures for a 62 GB box. The
    /// host's own RAM ceiling now lowers them; the host's own class settings
    /// and the node's needs still apply after it.
    #[test]
    fn the_launchers_memory_caps_are_lowered_to_the_hosts_ram() {
        let small = scope("cpu=1").with_ram_ceiling(Some(8 * GIB));
        let caps = apply_node_scope(launcher_caps(), Some(&small), "systemd").unwrap();
        assert_eq!(caps.mem_max, Some(8 * GIB));
        assert_eq!(caps.mem_high, Some(7 * GIB));
        assert_eq!(caps.swap_max, Some(12 * GIB));
        let caps = apply_node_scope(launcher_caps(), Some(&small), "cgroup2").unwrap();
        assert_eq!(caps.mem_max, Some(8 * GIB));
        // A larger host keeps the launcher's figures; a need lowers further.
        let big = scope("ram=2G").with_ram_ceiling(Some(60 * GIB));
        let caps = apply_node_scope(launcher_caps(), Some(&big), "systemd").unwrap();
        assert_eq!(
            (caps.mem_max, caps.mem_high),
            (Some(2 * GIB), Some(40 * GIB))
        );
        // The host's class settings are its own limits: they still replace.
        let classed = batch_node("cpu=1", "mem_max = \"9G\"\n").with_ram_ceiling(Some(8 * GIB));
        let caps = apply_node_scope(launcher_caps(), Some(&classed), "systemd").unwrap();
        assert_eq!(
            (caps.mem_max, caps.mem_high),
            (Some(9 * GIB), Some(7 * GIB))
        );
    }

    #[test]
    fn the_ram_ceiling_is_the_hosts_admission_capacity() {
        let cfg = |text: &str| -> BrokerConfig { toml::from_str(text).unwrap() };
        let ceiling = crate::broker::mem_admit::ram_ceiling;
        let laptop = cfg("[queue.admission]\nreserve = \"3G\"\n");
        assert_eq!(ceiling(&laptop, 11 * GIB), Some(8 * GIB));
        assert_eq!(ceiling(&BrokerConfig::default(), 62 * GIB), Some(60 * GIB));
        assert_eq!(ceiling(&laptop, 0), None, "no reading bounds nothing");
        let owned = cfg("[queue.capacity]\nram = \"6G\"\n");
        assert_eq!(ceiling(&owned, 11 * GIB), Some(6 * GIB));
    }

    #[test]
    fn no_scope_keeps_the_base_caps_on_every_backend() {
        for kind in KINDS {
            assert_eq!(
                apply_node_scope(launcher_caps(), None, kind).unwrap(),
                launcher_caps(),
                "{kind}"
            );
        }
    }

    #[test]
    fn the_mapping_table_for_each_backend() {
        let node = scope("cpu=4,ram=8G,io=200");
        assert_eq!(
            apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap(),
            launcher_caps()
                .with_mem_max(Some(8 * GIB))
                .with_io_weight(Some(200)),
            "cpu= sets no CPUQuota= by default"
        );
        assert_eq!(
            apply_node_scope(launcher_caps(), Some(&quota_scope("cpu=4")), "systemd").unwrap(),
            launcher_caps().with_cpu_quota_pct(Some(400)),
            "cpu_quota_from_needs = true maps it"
        );
        for kind in ["cgroup2", "windows-job-object"] {
            assert_eq!(
                apply_node_scope(launcher_caps(), Some(&node), kind).unwrap(),
                launcher_caps().with_mem_max(Some(8 * GIB)),
                "{kind}: mem_max only"
            );
        }
        for kind in ["rlimit", "bare"] {
            assert_eq!(
                apply_node_scope(launcher_caps(), Some(&node), kind).unwrap(),
                CapSpec::new(),
                "{kind}: no caps"
            );
        }
        // A backend the table does not know: the needs change nothing.
        assert_eq!(
            apply_node_scope(launcher_caps(), Some(&node), "future").unwrap(),
            launcher_caps()
        );
    }

    #[test]
    fn ram_lowers_mem_max_and_never_raises_it() {
        let node = scope("ram=64G");
        for kind in ["systemd", "cgroup2", "windows-job-object"] {
            // Above the launcher's cap: the cap stays.
            let caps = apply_node_scope(launcher_caps(), Some(&node), kind).unwrap();
            assert_eq!(caps.mem_max, Some(44 * GIB), "{kind}");
            // No launcher cap: the need is the cap.
            let caps = apply_node_scope(CapSpec::new(), Some(&node), kind).unwrap();
            assert_eq!(caps.mem_max, Some(64 * GIB), "{kind}");
        }
    }

    #[test]
    fn cpu_millicores_become_a_quota_in_percent_rounded_up() {
        for (needs, pct) in [
            ("cpu=4", 400),
            ("cpu=1", 100),
            ("cpu=1.5", 150),
            ("cpu=0.25", 25),
            ("cpu=0.001", 1),
            ("cpu=0.015", 2),
        ] {
            let caps =
                apply_node_scope(CapSpec::new(), Some(&quota_scope(needs)), "systemd").unwrap();
            assert_eq!(caps.cpu_quota_pct, Some(pct), "{needs}");
            let caps = apply_node_scope(CapSpec::new(), Some(&scope(needs)), "systemd").unwrap();
            assert_eq!(caps.cpu_quota_pct, None, "{needs}: off by default");
        }
    }

    #[test]
    fn undeclared_needs_change_nothing() {
        let base = launcher_caps()
            .with_cpu_quota_pct(Some(50))
            .with_cpu_weight(Some(20))
            .with_io_weight(Some(300));
        let no_needs = NodeScope::new(1, QueueClass::Batch);
        let empty_needs = no_needs.clone().with_needs(Some(ResourceNeeds::default()));
        for node in [no_needs, empty_needs] {
            for kind in ["systemd", "cgroup2", "windows-job-object"] {
                assert_eq!(
                    apply_node_scope(base.clone(), Some(&node), kind).unwrap(),
                    base,
                    "{kind}"
                );
            }
        }
        // Only the declared one moves.
        assert_eq!(
            apply_node_scope(base.clone(), Some(&scope("io=7")), "systemd").unwrap(),
            base.with_io_weight(Some(7))
        );
    }

    #[test]
    fn systemd_takes_the_scopes_slice() {
        let node = scope("cpu=1,io=200").with_slice(Some("blut-test.slice".into()));
        assert_eq!(
            apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap(),
            launcher_caps()
                .with_slice(Some("blut-test.slice".into()))
                .with_io_weight(Some(200))
        );
        // The scope's slice replaces one already in the base caps, and a
        // scope without one keeps the base's.
        let base = launcher_caps().with_slice(Some("other.slice".into()));
        let caps = apply_node_scope(base.clone(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.slice.as_deref(), Some("blut-test.slice"));
        let caps = apply_node_scope(base, Some(&scope("cpu=1")), "systemd").unwrap();
        assert_eq!(caps.slice.as_deref(), Some("other.slice"));
    }

    #[test]
    fn a_slice_fails_closed_off_systemd_naming_the_class_and_slice() {
        let node = scope("cpu=2,ram=1G").with_slice(Some("ci.slice".into()));
        for kind in ["cgroup2", "windows-job-object", "rlimit", "bare", "future"] {
            let err = apply_node_scope(launcher_caps(), Some(&node), kind)
                .expect_err("a slice off systemd");
            assert_eq!(
                err.to_string(),
                format!(
                    "node 5: class ci runs in ci.slice, which needs the systemd containment \
                     backend; this host selected {kind}. Start a user systemd manager or \
                     remove [queue.slices].ci"
                )
            );
        }
        let batch = NodeScope::new(0, QueueClass::Batch).with_slice(Some("bulk.slice".into()));
        let err = apply_node_scope(CapSpec::new(), Some(&batch), "bare")
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("node 0: class batch runs in bulk.slice")
                && err.ends_with("[queue.slices].batch"),
            "{err}"
        );
    }

    #[test]
    fn a_slice_in_the_base_caps_fails_closed_off_systemd_too() {
        let base = CapSpec::new().with_slice(Some("x.slice".into()));
        assert_eq!(
            apply_node_scope(base.clone(), None, "systemd").unwrap(),
            base
        );
        for kind in ["cgroup2", "windows-job-object", "rlimit", "bare"] {
            let err = apply_node_scope(base.clone(), None, kind)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with("caps name slice x.slice, which needs the systemd"),
                "{err}"
            );
            let err = apply_node_scope(base.clone(), Some(&scope("cpu=1")), kind)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with("node 5: its caps name slice x.slice"),
                "{err}"
            );
        }
    }

    /// `class`'s settings from a `[queue.class.<class>]` table of `toml`.
    fn class_settings(class: QueueClass, toml: &str) -> ClassSettings {
        let cfg: BrokerConfig = toml::from_str(toml).unwrap();
        class_settings_for(&cfg, class).expect("the class has a table")
    }

    /// Node 2 of a `batch` launch with `needs` and these class settings.
    fn batch_node(needs: &str, settings: &str) -> NodeScope {
        NodeScope::new(2, QueueClass::Batch)
            .with_needs(Some(needs.parse().unwrap()))
            .with_class_settings(Some(class_settings(
                QueueClass::Batch,
                &format!("[queue.class.batch]\n{settings}"),
            )))
    }

    #[test]
    fn class_memory_settings_replace_the_launchers_then_ram_lowers_mem_max() {
        let node = batch_node(
            "ram=8G",
            "mem_max = \"32G\"\nmem_high = \"infinity\"\nswap_max = \"4G\"\n",
        );
        let caps = apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap();
        // 32G, then ram=8G lowers it; MemoryHigh is infinity (not lowered:
        // mem_high_from_needs is off).
        assert_eq!(caps.mem_max, Some(8 * GIB));
        assert_eq!(caps.mem_high, Some(u64::MAX));
        assert_eq!(caps.swap_max, Some(4 * GIB));
        // A class may raise the launcher's cap; ram still only lowers.
        let node = batch_node("ram=64G", "mem_max = \"48G\"\n");
        let caps = apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.mem_max, Some(48 * GIB));
    }

    #[test]
    fn a_percentage_or_a_zero_limit_is_refused_on_systemd_only() {
        for (setting, why) in [
            (
                "mem_high = \"10%\"",
                "a percentage is not applied in this build",
            ),
            (
                "swap_max = \"0%\"",
                "a percentage is not applied in this build",
            ),
            ("mem_max = \"0\"", "a limit of 0 bytes reads as no limit"),
        ] {
            let node = batch_node("cpu=1", &format!("{setting}\n"));
            let err = apply_node_scope(CapSpec::new(), Some(&node), "systemd")
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with(&format!("[queue.class.batch] {setting}: {why}")),
                "{err}"
            );
            // Off systemd the class is dropped, so nothing is refused.
            for kind in ["cgroup2", "windows-job-object", "rlimit", "bare"] {
                apply_node_scope(CapSpec::new(), Some(&node), kind)
                    .unwrap_or_else(|e| panic!("{kind}: {e}"));
            }
        }
    }

    #[test]
    fn mem_high_from_needs_lowers_mem_high_to_ram() {
        let node = batch_node("ram=8G", "mem_high_from_needs = true\n");
        let caps = apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap();
        assert_eq!(
            (caps.mem_max, caps.mem_high),
            (Some(8 * GIB), Some(8 * GIB))
        );
        // Never raised: a launcher MemoryHigh below the need stays.
        let base = launcher_caps().with_mem_high(Some(4 * GIB));
        let caps = apply_node_scope(base, Some(&node), "systemd").unwrap();
        assert_eq!(caps.mem_high, Some(4 * GIB));
        // No launcher MemoryHigh: the need is it.
        let caps = apply_node_scope(CapSpec::new(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.mem_high, Some(8 * GIB));
        // No ram declared: nothing moves.
        let node = batch_node("cpu=1", "mem_high_from_needs = true\n");
        let caps = apply_node_scope(launcher_caps(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.mem_high, Some(40 * GIB));
    }

    #[test]
    fn the_needs_layer_comes_after_the_class() {
        // The node's io need replaces the class's IO weight.
        let node = batch_node("io=300", "io_weight = 10\n");
        let caps = apply_node_scope(CapSpec::new(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.io_weight, Some(300));
        let node = batch_node("cpu=1", "io_weight = 10\n");
        let caps = apply_node_scope(CapSpec::new(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.io_weight, Some(10));
        // The class's numeric weight replaces the launcher's idle one.
        let node = batch_node("cpu=1", "cpu_weight = 50\n");
        let base = CapSpec::new().with_cpu_idle(true);
        let caps = apply_node_scope(base, Some(&node), "systemd").unwrap();
        assert_eq!((caps.cpu_idle, caps.cpu_weight), (false, Some(50)));
    }

    #[test]
    fn oom_settings_reach_systemd_only() {
        let node = batch_node("cpu=1", "oom_score_adjust = 700\noom_policy = \"kill\"\n");
        let caps = apply_node_scope(CapSpec::new(), Some(&node), "systemd").unwrap();
        assert_eq!(caps.oom_score_adjust, Some(700));
        assert_eq!(caps.oom_policy, Some(OomPolicy::Kill));
        for kind in ["cgroup2", "windows-job-object", "rlimit", "bare", "future"] {
            let caps = apply_node_scope(CapSpec::new(), Some(&node), kind).unwrap();
            assert_eq!(caps, CapSpec::new(), "{kind}");
        }
    }

    #[test]
    fn an_excepted_idle_node_keeps_the_launchers_numeric_weight() {
        let node = batch_node("gpu=1", "cpu_weight = \"idle\"\n");
        let base = CapSpec::new().with_cpu_weight(Some(30));
        let caps = apply_node_scope(base.clone(), Some(&node), "systemd").unwrap();
        assert_eq!((caps.cpu_idle, caps.cpu_weight), (false, Some(30)));
        // Not excepted: idle, and the launcher's weight is dropped (a unit
        // takes one).
        let node = batch_node("cpu=1", "cpu_weight = \"idle\"\n");
        let caps = apply_node_scope(base, Some(&node), "systemd").unwrap();
        assert_eq!((caps.cpu_idle, caps.cpu_weight), (true, None));
        // An idle weight from the launcher meets the same guard, with the
        // default idle_except when the class has no table.
        let gpu = NodeScope::new(1, QueueClass::Ci).with_needs(Some("gpu=1".parse().unwrap()));
        let caps =
            apply_node_scope(CapSpec::new().with_cpu_idle(true), Some(&gpu), "systemd").unwrap();
        assert_eq!(
            (caps.cpu_idle, caps.cpu_weight),
            (false, Some(IDLE_EXCEPT_WEIGHT))
        );
    }
}
