// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-node caps from the node scope (general runner, #138): what a plan
//! node's declared needs and slice become on the containment backend that
//! runs its processes.
//!
//! | Node scope | `systemd` | `cgroup2`, `windows-job-object` | `rlimit`, `bare` |
//! |---|---|---|---|
//! | `ram` | `mem_max`: the smaller of it and the launcher's | `mem_max`, as for systemd | no caps |
//! | `cpu` (millicores) | `cpu_quota_pct` = millicores / 10, rounded up | not applied | no caps |
//! | `io` weight | `io_weight` | not applied | no caps |
//! | slice | `slice` | refused | refused |
//!
//! Only the `systemd` backend renders a slice (`--slice=` on the transient
//! `.service` unit, `containment::systemd`), so a node whose scope carries a
//! slice is refused everywhere else: it never runs silently outside its
//! slice (fail closed, docs/GENERAL_RUNNER.md section 2). systemd enforces
//! the properties; nothing here writes a cgroup file.

use crate::error::{Result, TrainError};
use crate::jobs::NodeScope;

use super::CapSpec;

/// The caps for a process of the node in `scope`, starting from the
/// launcher's `base` caps, for the containment backend `backend_kind`
/// ([`Containment::kind`](super::Containment::kind)).
///
/// With no scope, `base` is returned as it is. With one, the node's needs
/// map as the module table says: `ram` lowers `mem_max` (never raises it),
/// `cpu` sets a CPU quota and `io` an IO weight where the backend applies
/// them, and the scope's slice replaces `base`'s. `rlimit` and `bare` get no
/// caps at all, as `LocalSystemd::spawn_contained_with` already does for
/// `rlimit`. An undeclared need (`cpu` or `ram` 0, no `io`) changes nothing.
///
/// Errors when the result would carry a slice (the scope's, or one already in
/// `base`) and the backend is not `systemd`, naming the node, its class and
/// the slice. Pure: no filesystem or process access.
pub(crate) fn apply_node_scope(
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
    let needs = scope.needs.as_ref();
    let mem_max = match (needs.map_or(0, |n| n.ram_bytes), base.mem_max) {
        (0, base_max) => base_max,
        (ram, Some(base_max)) => Some(base_max.min(ram)),
        (ram, None) => Some(ram),
    };
    Ok(match backend_kind {
        "systemd" => {
            let cpu_millis = needs.map_or(0, |n| n.cpu_millis);
            CapSpec {
                mem_max,
                // Rounded up: a declared fraction of a core is never a 0 % quota.
                cpu_quota_pct: (cpu_millis > 0)
                    .then(|| cpu_millis.div_ceil(10))
                    .or(base.cpu_quota_pct),
                io_weight: needs
                    .and_then(|n| n.io.as_ref())
                    .map(|io| u64::from(io.weight))
                    .or(base.io_weight),
                ..wanted
            }
        }
        "cgroup2" | "windows-job-object" => CapSpec { mem_max, ..base },
        "rlimit" | "bare" => CapSpec::new(),
        // A backend the table does not know applies nothing from the needs
        // (and was refused a slice above).
        _ => base,
    })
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
    use blut_types::admission::{QueueClass, ResourceNeeds};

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
                .with_cpu_quota_pct(Some(400))
                .with_io_weight(Some(200))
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
            let caps = apply_node_scope(CapSpec::new(), Some(&scope(needs)), "systemd").unwrap();
            assert_eq!(caps.cpu_quota_pct, Some(pct), "{needs}");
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
                .with_cpu_quota_pct(Some(100))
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
}
