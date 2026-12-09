// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-node caps from the node scope (general runner, #138): the slice, CPU
//! and IO weights a plan node's needs and queue class map to. Filled in by
//! P138-slices; this build only enforces the fail-closed rule.

use crate::error::{Result, TrainError};
use crate::jobs::NodeScope;

use super::CapSpec;

/// The caps for a process of the node in `scope`, starting from the
/// launcher's `base` caps, for the containment backend `backend_kind`.
///
/// This build returns `base` unchanged, except that a scope carrying a slice
/// is refused: a slice-bearing node never runs outside its slice, and slice
/// support is not in this build. No scope carries a slice yet
/// (`config::broker::pools::slice_for` maps none), so the refusal is inert.
pub(crate) fn apply_node_scope(
    base: CapSpec,
    scope: Option<&NodeScope>,
    _backend_kind: &str,
) -> Result<CapSpec> {
    if let Some(scope) = scope
        && let Some(slice) = &scope.slice
    {
        return Err(TrainError::other(format!(
            "node {}: slice {slice} needs the general-runner slice support (#138), not in this build",
            scope.node_idx
        )));
    }
    Ok(base)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::QueueClass;

    #[test]
    fn no_scope_or_no_slice_keeps_the_base_caps() {
        let base = CapSpec::new().with_mem_max(Some(1 << 30));
        assert_eq!(
            apply_node_scope(base.clone(), None, "systemd").unwrap(),
            base
        );
        let scope = NodeScope::new(3, QueueClass::Batch);
        assert_eq!(
            apply_node_scope(base.clone(), Some(&scope), "bare").unwrap(),
            base
        );
    }

    #[test]
    fn a_slice_bearing_scope_fails_closed() {
        let scope = NodeScope::new(2, QueueClass::Ci).with_slice(Some("ci.slice".into()));
        let err = apply_node_scope(CapSpec::new(), Some(&scope), "systemd")
            .expect_err("slice support is not in this build");
        assert!(err.to_string().contains("node 2: slice ci.slice"), "{err}");
    }
}
