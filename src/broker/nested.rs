// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Nested launches (0.4 scheduling track, docs/HOST_SCHEDULING.md): a blut
//! launch started by a node's process runs under that node's lease. It takes
//! the parent's class and slice, asks only for pools (the parent's lease
//! already holds its cpu, ram and GPU), and is cancelled with its parent.
//! Written by package S4-nest; in this build no launch is nested, no
//! variables are passed down and no job has children.

use blut_types::sched::LeaseParentRef;

/// The lease this process runs under, as a nested launch.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub(crate) struct ParentLease {
    /// The parent's lease, job and node.
    pub(crate) parent: LeaseParentRef,
    /// The parent's queue class.
    pub(crate) class: blut_types::admission::QueueClass,
    /// The parent's slice.
    pub(crate) slice: Option<String>,
}

#[cfg(test)]
thread_local! {
    /// A parent lease a test injects on its own thread.
    static TEST_PARENT: std::cell::RefCell<Option<ParentLease>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with `parent` injected as this thread's parent lease.
#[cfg(test)]
pub(crate) fn with_test_parent<T>(parent: ParentLease, f: impl FnOnce() -> T) -> T {
    TEST_PARENT.with(|slot| *slot.borrow_mut() = Some(parent));
    let out = f();
    TEST_PARENT.with(|slot| *slot.borrow_mut() = None);
    out
}

#[cfg(test)]
impl ParentLease {
    /// A parent lease for tests.
    pub(crate) fn for_test(
        parent: LeaseParentRef,
        class: blut_types::admission::QueueClass,
        slice: Option<String>,
    ) -> Self {
        Self {
            parent,
            class,
            slice,
        }
    }
}

/// The lease this process runs under, when it is a nested launch. `None` in
/// this build (tests may inject one).
pub(crate) fn parent_lease() -> Option<ParentLease> {
    #[cfg(test)]
    if let Some(parent) = TEST_PARENT.with(|slot| slot.borrow().clone()) {
        return Some(parent);
    }
    None
}

/// The variables a node's processes get so a launch they start can find its
/// parent: `BLUT_PARENT_LEASE`, `BLUT_PARENT_JOB` and `BLUT_PARENT_NODE`.
/// None in this build.
pub(crate) fn child_env(_job_id: &str, _node_idx: u32) -> Vec<(String, String)> {
    Vec::new()
}

/// The nested jobs launched under `job`. None in this build.
pub(crate) fn children_of(_job: &str) -> Vec<String> {
    Vec::new()
}
