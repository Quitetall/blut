// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The objective of `[queue] policy` (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): the part of a ticket's order key that comes
//! after its band and fair share. `fifo` is here: higher priority first. Each
//! other policy lives in its own file, owned by the package that writes it,
//! with `pub(super) const IMPLEMENTED: bool`; until it is true the policy is
//! refused at config load (`Policy::from_config`) and its key is
//! [`ObjectiveKey::NEUTRAL`].

use blut_types::sched::{PRIORITY_MAX, QueuePolicyName};

use super::queue_policy::{OrderCtx, Policy, Waiting};

mod critical_path;
mod hybrid;
mod pack;
mod wspt;

/// One ticket's objective key: smaller runs first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ObjectiveKey(pub(crate) u128);

impl ObjectiveKey {
    /// The key of a policy that does not order tickets (yet): equal for
    /// every ticket, so arrival decides.
    pub(crate) const NEUTRAL: ObjectiveKey = ObjectiveKey(0);

    /// `fifo`'s key: higher priority first (`Reverse(priority)`). Every
    /// ticket at priority 0 gets the same key, which keeps the 0.3 order.
    pub(crate) fn fifo(priority: i8) -> Self {
        let from_top = i16::from(PRIORITY_MAX) - i16::from(priority);
        ObjectiveKey(u128::from(from_top.max(0).unsigned_abs()))
    }
}

/// The objective key of `t` under `policy`.
pub(crate) fn key(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> ObjectiveKey {
    match policy.objective {
        QueuePolicyName::Wspt => wspt::key(policy, t, ctx),
        QueuePolicyName::CriticalPath => critical_path::key(policy, t, ctx),
        QueuePolicyName::Pack => pack::key(policy, t, ctx),
        QueuePolicyName::Hybrid => hybrid::key(policy, t, ctx),
        _ => ObjectiveKey::fifo(t.meta.priority),
    }
}

/// Whether this build implements `name`.
pub(crate) fn implemented(name: QueuePolicyName) -> bool {
    match name {
        QueuePolicyName::Wspt => wspt::IMPLEMENTED,
        QueuePolicyName::CriticalPath => critical_path::IMPLEMENTED,
        QueuePolicyName::Pack => pack::IMPLEMENTED,
        QueuePolicyName::Hybrid => hybrid::IMPLEMENTED,
        _ => true,
    }
}

/// The package that implements `name`.
pub(crate) fn package(name: QueuePolicyName) -> &'static str {
    match name {
        QueuePolicyName::Wspt => wspt::PACKAGE,
        QueuePolicyName::CriticalPath => critical_path::PACKAGE,
        QueuePolicyName::Pack => pack::PACKAGE,
        QueuePolicyName::Hybrid => hybrid::PACKAGE,
        _ => "SCH-FND",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_puts_higher_priority_first_and_zero_in_the_middle() {
        assert!(ObjectiveKey::fifo(8) < ObjectiveKey::fifo(0));
        assert!(ObjectiveKey::fifo(0) < ObjectiveKey::fifo(-8));
        assert_eq!(ObjectiveKey::fifo(0), ObjectiveKey::fifo(0));
    }

    #[test]
    fn every_policy_but_hybrid_is_implemented_in_this_build() {
        for name in QueuePolicyName::ALL {
            let landed = matches!(
                name,
                QueuePolicyName::Fifo
                    | QueuePolicyName::Wspt
                    | QueuePolicyName::CriticalPath
                    | QueuePolicyName::Pack
            );
            assert_eq!(implemented(name), landed, "{name}");
        }
    }
}
