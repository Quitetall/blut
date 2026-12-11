// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Starvation (0.4 scheduling track, docs/HOST_SCHEDULING.md): a ticket that
//! has waited `[queue.max_wait].<class>` or longer goes to the front of the
//! queue, ahead of every band, so no objective can keep it waiting forever.
//! S3-easy and S3-wspt-cp rely on it.
//!
//! A ticket held by an earlier layer (an ambient rule, a pause, presence or
//! a dependency) never starves: it could not start anyway, and putting it
//! first would only delay the tickets behind it.

use super::queue_policy::{Policy, Waiting};

/// Whether `t` starves at `now_ms`: its class has a `max_wait`, it has
/// waited at least that long, and no external hold keeps it back. With no
/// `max_wait` configured it is never true.
pub(crate) fn is_starving(t: &Waiting, policy: &Policy, now_ms: u64) -> bool {
    let Some(max_wait) = policy.max_wait_ms(t.class) else {
        return false;
    };
    !t.held && now_ms.saturating_sub(t.enqueued_ms) >= max_wait
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::{QueueClass, ResourceNeeds};

    fn bounded(ms: u64) -> Policy {
        let mut policy = Policy::legacy();
        policy.max_wait_ms[super::super::queue_policy::class_index(QueueClass::Batch)] = Some(ms);
        policy
    }

    fn batch(at: u64) -> Waiting {
        Waiting::new("t", QueueClass::Batch, ResourceNeeds::new(), at)
    }

    #[test]
    fn never_without_a_bound() {
        assert!(!is_starving(&batch(0), &Policy::legacy(), u64::MAX));
    }

    #[test]
    fn exactly_at_the_bound() {
        let policy = bounded(1_000);
        assert!(!is_starving(&batch(100), &policy, 1_099));
        assert!(is_starving(&batch(100), &policy, 1_100));
        assert!(is_starving(&batch(100), &policy, 5_000));
        // A clock that went back never starves anything.
        assert!(!is_starving(&batch(100), &policy, 50));
        // The bound is per class.
        let ci = Waiting::new("c", QueueClass::Ci, ResourceNeeds::new(), 0);
        assert!(!is_starving(&ci, &policy, 5_000));
    }

    #[test]
    fn an_external_hold_never_starves() {
        use crate::broker::queue_policy::is_external_hold;
        use blut_types::admission::HoldKind;
        let policy = bounded(1_000);
        assert!(is_starving(&batch(0), &policy, 5_000));
        // The ledger marks a ticket held exactly when it carries one of these.
        for kind in [
            HoldKind::Ambient,
            HoldKind::Paused,
            HoldKind::Presence,
            HoldKind::Dependency,
        ] {
            assert!(is_external_hold(kind), "{kind:?}");
            let held = batch(0).with_held(is_external_hold(kind));
            assert!(!is_starving(&held, &policy, 5_000), "{kind:?}");
        }
        for kind in [HoldKind::Capacity, HoldKind::Pool, HoldKind::Queue] {
            assert!(!is_external_hold(kind), "{kind:?}");
        }
    }
}
