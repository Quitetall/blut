// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EASY backfill (0.4 scheduling track, docs/HOST_SCHEDULING.md, `[queue]
//! backfill = "easy"`, package S3-easy).
//!
//! `queue_policy::decide` asks [`check`] when a node fits now and unheld
//! tickets are ahead of it. The answer comes from an availability profile:
//! what the host holds, from now on, by time.
//!
//! - A node's bound is its declared hard timeout, else the p80 of its
//!   estimate, else unknown. `[queue] unknown_estimate` is never a bound.
//! - A live lease holds its needs from now until `admitted + bound`. One
//!   with an unknown bound, no admission time (use outside the ledger) or a
//!   bound already passed holds them for good.
//! - The unheld tickets ahead are walked in queue order. One that can start
//!   now (it fits from now for its whole bound, beside everything placed
//!   before it) is placed from now: it starts at its own next poll. One that
//!   cannot is reserved at the earliest time it fits for its whole bound
//!   (its shadow time) when it starves or is among the first
//!   `reserve_depth` that cannot start now; the others are not protected.
//!   One with no such time (an unknown end is in its way) is held for from
//!   now on, for good: conservative for that ticket.
//! - The node is admitted when it fits from now for its own bound beside all
//!   of that. For a reservation `r` at `S_r` that is `now + bound ≤ S_r`, or
//!   fitting in what is spare at `S_r`; an unknown bound allows only the
//!   second.
//!
//! With every bound unknown nothing ever ends, every ticket ahead is placed
//! or held for from now, and the answer is conservative backfill's.
//!
//! [`on_release`] writes `backfill_overrun` to `events.jsonl` when a
//! backfilled lease held its needs longer than its bound.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use blut_types::admission::{HoldReason, ResourceNeeds};
use blut_types::queue::Estimate;
use blut_types::sched::EVENT_BACKFILL_OVERRUN;

use super::ledger::{LeaseRelease, append_event};
use super::queue_policy::{LeaseView, OrderCtx, Policy, Waiting, queue_hold, queue_order};
use super::starvation;

/// Whether this build implements EASY backfill.
pub(crate) const IMPLEMENTED: bool = true;

/// The package that implements it.
pub(crate) const PACKAGE: &str = "S3-easy";

/// Whether `me`, which fits now, may start ahead of `ahead`, the unheld
/// tickets before it in queue order. `Ok` admits it as backfilled. A hold is
/// conservative backfill's: behind the tickets ahead.
pub(crate) fn check(
    me: &Waiting,
    ctx: &OrderCtx<'_>,
    policy: &Policy,
    ahead: &[&Waiting],
) -> Result<(), Vec<HoldReason>> {
    if Plan::new(me, ctx, policy, ahead).admits(me) {
        Ok(())
    } else {
        Err(vec![queue_hold(ahead.len())])
    }
}

/// Note a released lease. A backfilled one that held its needs longer than
/// its bound (its timeout, else its p80) writes `backfill_overrun` to
/// `events.jsonl`. The caller holds `ledger.lock`.
pub(crate) fn on_release(dir: &Path, rel: &LeaseRelease) {
    if let Some(event) = overrun_event(rel) {
        append_event(dir, event);
    }
}

/// The `backfill_overrun` record of `rel`, when it overran.
fn overrun_event(rel: &LeaseRelease) -> Option<serde_json::Value> {
    if !rel.backfilled {
        return None;
    }
    let (bound, bound_ms) = match (rel.timeout_ms, rel.p80_ms) {
        (Some(ms), _) => ("timeout", ms),
        (None, Some(ms)) => ("p80", ms),
        (None, None) => return None,
    };
    let held_ms = rel.released_ms.saturating_sub(rel.admitted_ms);
    let overrun_ms = held_ms.checked_sub(bound_ms).filter(|&ms| ms > 0)?;
    Some(serde_json::json!({
        "at_ms": rel.released_ms,
        "event": EVENT_BACKFILL_OVERRUN,
        "job_id": rel.job_id,
        "node_idx": rel.node_idx,
        "lease_id": rel.lease_id,
        "class": rel.class,
        "held_ms": held_ms,
        "bound": bound,
        "bound_ms": bound_ms,
        "overrun_ms": overrun_ms,
    }))
}

/// The p80 of a known estimate.
fn p80(estimate: Option<&Estimate>) -> Option<u64> {
    match estimate {
        Some(Estimate::Known { p80_ms, .. }) => Some(*p80_ms),
        _ => None,
    }
}

/// How long a waiting ticket runs at most once started: its declared hard
/// timeout, else the p80 of its estimate. `None` is unknown.
fn ticket_bound(t: &Waiting) -> Option<u64> {
    t.timeout_ms.or_else(|| p80(t.estimate.as_ref()))
}

/// When a live lease ends: its admission plus its bound (its timeout, else
/// its p80). `None` (it holds its needs for good) when either is unknown or
/// the bound has passed.
fn lease_end(lease: &LeaseView, now_ms: u64) -> Option<u64> {
    let bound = lease.timeout_ms.or(lease.p80_ms)?;
    let end = lease.admitted_ms?.checked_add(bound)?;
    (end > now_ms).then_some(end)
}

/// The end of a run of `bound` from `start`; `None` (for good) when the
/// bound is unknown.
fn end_of(start: u64, bound: Option<u64>) -> Option<u64> {
    bound.and_then(|b| start.checked_add(b))
}

/// `ahead` in queue order.
fn in_queue_order<'a>(
    ctx: &OrderCtx<'_>,
    policy: &Policy,
    ahead: &[&'a Waiting],
) -> Vec<&'a Waiting> {
    let order = queue_order(ctx, policy);
    let pos: HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(i, t)| (t.id.as_str(), i))
        .collect();
    let mut sorted = ahead.to_vec();
    sorted.sort_by_key(|t| pos.get(t.id.as_str()).copied().unwrap_or(usize::MAX));
    sorted
}

/// The resources EASY compares, as amounts in one order: cpu (millicores),
/// ram (bytes), GPU devices, then each pool by name.
#[derive(Debug)]
struct Dims {
    pools: Vec<String>,
}

impl Dims {
    fn of<'a>(all: impl IntoIterator<Item = &'a ResourceNeeds>) -> Self {
        let pools: BTreeSet<&String> = all.into_iter().flat_map(|n| n.pools.keys()).collect();
        Self {
            pools: pools.into_iter().cloned().collect(),
        }
    }

    fn amounts(&self, needs: &ResourceNeeds) -> Vec<u64> {
        let mut out = vec![
            u64::from(needs.cpu_millis),
            needs.ram_bytes,
            u64::from(needs.gpu.count),
        ];
        out.extend(
            self.pools
                .iter()
                .map(|p| u64::from(needs.pools.get(p).copied().unwrap_or(0))),
        );
        out
    }
}

/// What one holder takes from `start` until `end` (`None`: for good).
#[derive(Debug, Clone)]
struct Span {
    start: u64,
    end: Option<u64>,
    amounts: Vec<u64>,
}

/// What the host holds from `now` on, by time.
#[derive(Debug)]
struct Profile {
    now: u64,
    capacity: Vec<u64>,
    spans: Vec<Span>,
}

impl Profile {
    fn add(&mut self, start: u64, end: Option<u64>, amounts: Vec<u64>) {
        self.spans.push(Span {
            start,
            end,
            amounts,
        });
    }

    /// Whether `need` fits beside what is held at `at`. Only the resources
    /// it needs are compared, as conservative backfill does.
    fn fits_at(&self, at: u64, need: &[u64]) -> bool {
        need.iter().enumerate().all(|(d, &n)| {
            if n == 0 {
                return true;
            }
            let held = self
                .spans
                .iter()
                .filter(|s| s.start <= at && s.end.is_none_or(|e| at < e))
                .fold(0u64, |acc, s| acc.saturating_add(s.amounts[d]));
            held.saturating_add(n) <= self.capacity[d]
        })
    }

    /// Whether `need` fits from `start` until `end` (`None`: for good).
    /// What is held grows only where a span starts, so those are the
    /// instants to check.
    fn fits_during(&self, start: u64, end: Option<u64>, need: &[u64]) -> bool {
        self.fits_at(start, need)
            && self
                .spans
                .iter()
                .filter(|s| s.start > start && end.is_none_or(|e| s.start < e))
                .all(|s| self.fits_at(s.start, need))
    }

    /// The earliest start, from now, at which `need` fits for `bound`
    /// (`None`: for good), or `None` when there is no such time. Only now
    /// and the ends of spans can be the earliest.
    fn earliest(&self, need: &[u64], bound: Option<u64>) -> Option<u64> {
        let mut starts: Vec<u64> = std::iter::once(self.now)
            .chain(
                self.spans
                    .iter()
                    .filter_map(|s| s.end)
                    .filter(|&e| e > self.now),
            )
            .collect();
        starts.sort_unstable();
        starts.dedup();
        starts
            .into_iter()
            .find(|&s| self.fits_during(s, end_of(s, bound), need))
    }
}

/// A ticket ahead that EASY protects, and when it starts in the profile.
/// Only the tests read it; a decision needs only the profile.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Protected {
    pub(crate) id: String,
    /// `Some(now)`: it can start now. A later time: its shadow time. `None`:
    /// no time can be given, so it is held for from now on.
    pub(crate) start_ms: Option<u64>,
    pub(crate) starving: bool,
}

/// The profile one decision reads, and the tickets ahead it protects.
#[derive(Debug)]
pub(crate) struct Plan {
    dims: Dims,
    profile: Profile,
    /// Which needs count (`[queue.admission]`, `Policy::gated`).
    policy: Policy,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) protected: Vec<Protected>,
}

impl Plan {
    /// The plan `me` is decided against: the live leases of `ctx`, then
    /// `ahead` walked in queue order. Only gated needs are placed: cpu and
    /// ram of a class that admission does not gate on hold nothing.
    pub(crate) fn new(
        me: &Waiting,
        ctx: &OrderCtx<'_>,
        policy: &Policy,
        ahead: &[&Waiting],
    ) -> Self {
        let now = ctx.now_ms;
        let dims = Dims::of(
            std::iter::once(ctx.capacity)
                .chain(ctx.leases.iter().map(|l| &l.needs))
                .chain(ahead.iter().map(|t| &t.needs))
                .chain(std::iter::once(&me.needs)),
        );
        let mut profile = Profile {
            now,
            capacity: dims.amounts(ctx.capacity),
            spans: Vec::new(),
        };
        for lease in ctx.leases {
            profile.add(
                now,
                lease_end(lease, now),
                dims.amounts(&policy.gated(lease.class, &lease.needs)),
            );
        }
        let mut depth = policy.reserve_depth;
        let mut protected = Vec::new();
        for t in in_queue_order(ctx, policy, ahead) {
            let need = dims.amounts(&policy.gated(Some(t.class), &t.needs));
            let bound = ticket_bound(t);
            let starving = starvation::is_starving(t, policy, now);
            let start = match profile.earliest(&need, bound) {
                // It can start now, so it will at its next poll.
                Some(start) if start == now => {
                    profile.add(now, end_of(now, bound), need);
                    Some(now)
                }
                // Its shadow time, when it starves or is within the depth.
                Some(start) => {
                    let within = depth > 0;
                    depth = depth.saturating_sub(1);
                    if !within && !starving {
                        continue;
                    }
                    profile.add(start, end_of(start, bound), need);
                    Some(start)
                }
                // No time can be given: held for from now on.
                None => {
                    depth = depth.saturating_sub(1);
                    profile.add(now, None, need);
                    None
                }
            };
            protected.push(Protected {
                id: t.id.clone(),
                start_ms: start,
                starving,
            });
        }
        Self {
            dims,
            profile,
            policy: *policy,
            protected,
        }
    }

    /// Whether `me` fits from now for its own bound beside everything the
    /// plan holds.
    pub(crate) fn admits(&self, me: &Waiting) -> bool {
        let now = self.profile.now;
        let need = self
            .dims
            .amounts(&self.policy.gated(Some(me.class), &me.needs));
        self.profile
            .fits_during(now, end_of(now, ticket_bound(me)), &need)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::LazyLock;

    use blut_types::admission::{HoldKind, QueueClass};
    use blut_types::sched::{BackfillMode, QueuePolicyName, TicketMeta};
    use proptest::prelude::*;

    use super::*;
    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy::{Decision, QUEUE_ORDER, class_index, decide};

    static NO_FAIR: LazyLock<FairUsage> = LazyLock::new(FairUsage::default);

    const ADMIT: &str = "admit backfilled=true";

    fn easy() -> Policy {
        Policy {
            backfill: BackfillMode::Easy,
            ..Policy::legacy()
        }
    }

    fn cpu(n: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(n * 1000)
    }

    fn with_lic(needs: ResourceNeeds) -> ResourceNeeds {
        needs.with_pool("lic", 1)
    }

    /// Four cores, 64 GiB, no GPU and one `lic` slot.
    fn cap4() -> ResourceNeeds {
        with_lic(cpu(4).with_ram_bytes(64 << 30))
    }

    fn lease(needs: ResourceNeeds, admitted_ms: u64) -> LeaseView {
        LeaseView {
            admitted_ms: Some(admitted_ms),
            ..LeaseView::of_needs(needs)
        }
    }

    fn known(p80_ms: u64) -> Option<Estimate> {
        Some(Estimate::known(3, p80_ms, p80_ms, None))
    }

    fn ctx<'a>(
        capacity: &'a ResourceNeeds,
        leases: &'a [LeaseView],
        tickets: &'a [Waiting],
        now_ms: u64,
    ) -> OrderCtx<'a> {
        OrderCtx {
            capacity,
            leases,
            waiting: tickets,
            fair: &NO_FAIR,
            now_ms,
        }
    }

    fn decide_at(
        capacity: &ResourceNeeds,
        leases: &[LeaseView],
        tickets: &[Waiting],
        me: &Waiting,
        now_ms: u64,
        policy: &Policy,
    ) -> Decision {
        decide(&ctx(capacity, leases, tickets, now_ms), me, policy)
    }

    fn rules(d: &Decision) -> Vec<String> {
        match d {
            Decision::Admit { backfilled } => vec![format!("admit backfilled={backfilled}")],
            Decision::Hold(h) => h.iter().map(|h| h.rule.clone()).collect(),
            Decision::Refuse(m) => vec![format!("refuse: {m}")],
        }
    }

    /// A batch node of two cores, filed at 1 ms.
    fn me(timeout_ms: Option<u64>, estimate: Option<Estimate>) -> Waiting {
        Waiting::new("me", QueueClass::Batch, cpu(2), 1)
            .with_timeout_ms(timeout_ms)
            .with_estimate(estimate)
    }

    /// The lease holds the only `lic` slot and two cores until 10 s (its
    /// timeout; its p80 says 2 s). `h` (interactive) waits for the slot and
    /// then takes three of the four cores for a minute, so its shadow time
    /// is 10 s and one core is spare then. `me` fits now.
    fn scene(me: Waiting) -> (ResourceNeeds, Vec<LeaseView>, Vec<Waiting>, Waiting) {
        let l = LeaseView {
            p80_ms: Some(2_000),
            timeout_ms: Some(10_000),
            ..lease(with_lic(cpu(2)), 0)
        };
        let h = Waiting::new("h", QueueClass::Interactive, with_lic(cpu(3)), 0)
            .with_timeout_ms(Some(60_000));
        (cap4(), vec![l], vec![h, me.clone()], me)
    }

    #[test]
    fn a_declared_timeout_bounds_a_node_not_its_p80() {
        let now = 1_000;
        let at = |m: Waiting, policy: &Policy| {
            let (cap, leases, tickets, m) = scene(m);
            rules(&decide_at(&cap, &leases, &tickets, &m, now, policy))
        };
        // A p80 of 5 s ends at 6 s, before the shadow time (10 s); the 20 s
        // timeout does not, and one spare core is not two: held.
        assert_eq!(at(me(Some(20_000), known(5_000)), &easy()), [QUEUE_ORDER]);
        // The same p80 with no timeout ends in time.
        assert_eq!(at(me(None, known(5_000)), &easy()), [ADMIT]);
        // A timeout that ends at the shadow time is in time, even beside a
        // longer p80; one millisecond more is not.
        assert_eq!(at(me(Some(9_000), known(50_000)), &easy()), [ADMIT]);
        assert_eq!(at(me(Some(9_001), known(1)), &easy()), [QUEUE_ORDER]);
        // Conservative holds it either way: two cores are not free beside
        // the head's three.
        assert_eq!(at(me(None, known(5_000)), &Policy::legacy()), [QUEUE_ORDER]);
    }

    #[test]
    fn a_lease_ends_at_its_timeout_not_its_p80() {
        let (cap, leases, tickets, m) = scene(me(None, None));
        let ahead = [&tickets[0]];
        let plan = Plan::new(&m, &ctx(&cap, &leases, &tickets, 1_000), &easy(), &ahead);
        assert_eq!(
            plan.protected,
            [Protected {
                id: "h".into(),
                start_ms: Some(10_000),
                starving: false,
            }]
        );
        // With no timeout its p80 bounds it.
        let leases = [LeaseView {
            p80_ms: Some(2_000),
            ..lease(with_lic(cpu(2)), 0)
        }];
        let plan = Plan::new(&m, &ctx(&cap, &leases, &tickets, 1_000), &easy(), &ahead);
        assert_eq!(plan.protected[0].start_ms, Some(2_000));
    }

    #[test]
    fn an_unknown_bound_allows_only_the_spare_path() {
        let now = 1_000;
        let (cap, leases, tickets, m) = scene(me(None, None));
        assert_eq!(
            rules(&decide_at(&cap, &leases, &tickets, &m, now, &easy())),
            [QUEUE_ORDER]
        );
        // One core fits in what is spare at the shadow time, for good.
        let one = Waiting::new("one", QueueClass::Batch, cpu(1), 1);
        let tickets = [tickets[0].clone(), one.clone()];
        assert_eq!(
            rules(&decide_at(&cap, &leases, &tickets, &one, now, &easy())),
            [ADMIT]
        );
    }

    #[test]
    fn an_unknown_lease_end_degrades_to_conservative() {
        let now = 1_000;
        let short = me(Some(1), None);
        // No bound: the slot is held for good, so the head has no shadow
        // time and is held for from now on.
        let leases = [lease(with_lic(cpu(2)), 0)];
        let h = Waiting::new("h", QueueClass::Interactive, with_lic(cpu(3)), 0);
        let tickets = [h, short.clone()];
        let held = decide_at(&cap4(), &leases, &tickets, &short, now, &easy());
        assert_eq!(rules(&held), [QUEUE_ORDER]);
        assert_eq!(
            held,
            decide_at(&cap4(), &leases, &tickets, &short, now, &Policy::legacy())
        );
        let ahead = [&tickets[0]];
        let cap = cap4();
        let plan = Plan::new(&short, &ctx(&cap, &leases, &tickets, now), &easy(), &ahead);
        assert_eq!(plan.protected[0].start_ms, None);
        // Use outside the ledger has no admission time, and a lease past
        // its bound may run on: both hold for good.
        for l in [
            LeaseView::of_needs(with_lic(cpu(2))),
            LeaseView {
                timeout_ms: Some(500),
                ..lease(with_lic(cpu(2)), 0)
            },
        ] {
            let leases = [l];
            assert_eq!(
                rules(&decide_at(&cap4(), &leases, &tickets, &short, now, &easy())),
                [QUEUE_ORDER]
            );
        }
        // With a bound still ahead, the short node ends before the head's
        // shadow time.
        let leases = [LeaseView {
            timeout_ms: Some(10_000),
            ..lease(with_lic(cpu(2)), 0)
        }];
        assert_eq!(
            rules(&decide_at(&cap4(), &leases, &tickets, &short, now, &easy())),
            [ADMIT]
        );
    }

    #[test]
    fn reserve_depth_bounds_who_is_protected() {
        let now = 1_000;
        // The lease holds the slot and one core until 10 s. `a` and `b`
        // each wait for the slot, then hold it and three cores for 10 s:
        // `a` from 10 s, `b` from 20 s.
        let leases = [LeaseView {
            timeout_ms: Some(10_000),
            ..lease(with_lic(cpu(1)), 0)
        }];
        let a = Waiting::new("a", QueueClass::Interactive, with_lic(cpu(3)), 0)
            .with_timeout_ms(Some(10_000));
        let b = Waiting::new("b", QueueClass::Interactive, with_lic(cpu(3)), 0)
            .with_timeout_ms(Some(10_000));
        // Three cores until 10 s end before either shadow time.
        let short = Waiting::new("me", QueueClass::Batch, cpu(3), 1).with_timeout_ms(Some(9_000));
        let tickets = [a.clone(), b.clone(), short.clone()];
        for depth in [0, 1, 2, 3] {
            let policy = Policy {
                reserve_depth: depth,
                ..easy()
            };
            let ahead = [&tickets[0], &tickets[1]];
            let cap = cap4();
            let plan = Plan::new(&short, &ctx(&cap, &leases, &tickets, now), &policy, &ahead);
            let starts: Vec<(&str, Option<u64>)> = plan
                .protected
                .iter()
                .map(|p| (p.id.as_str(), p.start_ms))
                .collect();
            let want: &[(&str, Option<u64>)] = match depth {
                0 => &[],
                1 => &[("a", Some(10_000))],
                _ => &[("a", Some(10_000)), ("b", Some(20_000))],
            };
            assert_eq!(starts, want, "depth {depth}");
            assert_eq!(
                rules(&decide_at(&cap4(), &leases, &tickets, &short, now, &policy)),
                [ADMIT],
                "depth {depth}"
            );
        }
        // Three cores for 30 s run past the shadow times, where one core is
        // spare: held once `a` is protected, started when nothing is.
        let long = Waiting::new("me", QueueClass::Batch, cpu(3), 1).with_timeout_ms(Some(30_000));
        let tickets = [a, b, long.clone()];
        for (depth, want) in [(0, ADMIT), (1, QUEUE_ORDER), (2, QUEUE_ORDER)] {
            let policy = Policy {
                reserve_depth: depth,
                ..easy()
            };
            assert_eq!(
                rules(&decide_at(&cap4(), &leases, &tickets, &long, now, &policy)),
                [want],
                "depth {depth}"
            );
        }
    }

    #[test]
    fn a_ticket_ahead_that_can_start_now_is_placed_first() {
        // `t` (three cores, nothing in its way) starts at its next poll:
        // two cores do not fit beside it, one does.
        let t = Waiting::new("t", QueueClass::Interactive, cpu(3), 0).with_timeout_ms(Some(10));
        let two = me(Some(1), None);
        let tickets = [t.clone(), two.clone()];
        assert_eq!(
            rules(&decide_at(&cap4(), &[], &tickets, &two, 0, &easy())),
            [QUEUE_ORDER]
        );
        let one = Waiting::new("one", QueueClass::Batch, cpu(1), 1).with_timeout_ms(Some(1));
        let tickets = [t, one.clone()];
        assert_eq!(
            rules(&decide_at(&cap4(), &[], &tickets, &one, 0, &easy())),
            [ADMIT]
        );
    }

    #[test]
    fn a_starving_ticket_beyond_the_depth_is_protected() {
        let now = 10_000;
        // The lease holds the slot and one core until 20 s.
        let leases = [LeaseView {
            timeout_ms: Some(20_000),
            ..lease(with_lic(cpu(1)), 0)
        }];
        // `b` (batch) has waited past its class's max_wait, so it sorts
        // first and is protected at depth 0; `a` (interactive) is not.
        let a = Waiting::new("a", QueueClass::Interactive, with_lic(cpu(1)), 9_000)
            .with_timeout_ms(Some(1_000));
        let b =
            Waiting::new("b", QueueClass::Batch, with_lic(cpu(2)), 0).with_timeout_ms(Some(1_000));
        let m = Waiting::new("me", QueueClass::Batch, cpu(3), 9_500).with_timeout_ms(Some(60_000));
        let mut policy = Policy {
            reserve_depth: 0,
            ..easy()
        };
        policy.max_wait_ms[class_index(QueueClass::Batch)] = Some(5_000);
        let tickets = [a, b, m.clone()];
        let ahead = [&tickets[0], &tickets[1]];
        let cap = cap4();
        let plan = Plan::new(&m, &ctx(&cap, &leases, &tickets, now), &policy, &ahead);
        assert_eq!(
            plan.protected,
            [Protected {
                id: "b".into(),
                start_ms: Some(20_000),
                starving: true,
            }]
        );
        // `me` runs past b's shadow time, and its three cores leave one of
        // the two b needs.
        assert_eq!(
            rules(&decide_at(&cap4(), &leases, &tickets, &m, now, &policy)),
            [QUEUE_ORDER]
        );
    }

    #[test]
    fn the_hold_is_the_one_conservative_gives() {
        let (cap, leases, tickets, m) = scene(me(Some(20_000), None));
        match decide_at(&cap, &leases, &tickets, &m, 1_000, &easy()) {
            Decision::Hold(h) => {
                assert_eq!(h.len(), 1);
                assert_eq!(h[0].kind, HoldKind::Queue);
                assert_eq!(
                    h[0].to_string(),
                    "held by queue.order - behind 1 higher-priority node(s)"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    // ── backfill_overrun ───────────────────────────────────────────────────

    fn release(
        backfilled: bool,
        held_ms: u64,
        timeout_ms: Option<u64>,
        p80_ms: Option<u64>,
    ) -> LeaseRelease {
        LeaseRelease {
            job_id: "j".into(),
            node_idx: 2,
            lease_id: "L".into(),
            class: QueueClass::Batch,
            needs: cpu(1),
            meta: TicketMeta::default(),
            admitted_ms: 1_000,
            released_ms: 1_000 + held_ms,
            p80_ms,
            timeout_ms,
            backfilled,
            capacity: cap4(),
            parent: None,
        }
    }

    fn events(dir: &Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(dir.join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn an_overrun_is_written_only_for_a_backfilled_lease_past_its_bound() {
        let dir = tempfile::tempdir().unwrap();
        for rel in [
            // Not backfilled: no reservation relied on its bound.
            release(false, 5_000, Some(1_000), None),
            // Within its bound, or exactly at it.
            release(true, 1_000, Some(1_000), None),
            release(true, 500, None, Some(1_000)),
            // No bound: nothing to overrun.
            release(true, 5_000, None, None),
            // Its timeout bounds it, not its p80.
            release(true, 1_500, Some(2_000), Some(1_000)),
        ] {
            on_release(dir.path(), &rel);
        }
        assert_eq!(events(dir.path()), Vec::<serde_json::Value>::new());

        on_release(dir.path(), &release(true, 2_500, Some(2_000), Some(1_000)));
        on_release(dir.path(), &release(true, 1_200, None, Some(1_000)));
        let record = |at: u64, held: u64, bound: &str, bound_ms: u64| {
            serde_json::json!({
                "at_ms": at,
                "event": "backfill_overrun",
                "job_id": "j",
                "node_idx": 2,
                "lease_id": "L",
                "class": "batch",
                "held_ms": held,
                "bound": bound,
                "bound_ms": bound_ms,
                "overrun_ms": held - bound_ms,
            })
        };
        assert_eq!(
            events(dir.path()),
            [
                record(3_500, 2_500, "timeout", 2_000),
                record(2_200, 1_200, "p80", 1_000),
            ]
        );
        assert!(blut_types::sched::SCHED_EVENT_KINDS.contains(&EVENT_BACKFILL_OVERRUN));
    }

    // ── Properties ────────────────────────────────────────────────────────

    /// Four cores, 16 GiB, two GPUs and one `lic` slot.
    fn host() -> ResourceNeeds {
        with_lic(
            ResourceNeeds::new()
                .with_cpu_millis(4000)
                .with_ram_bytes(16 << 30)
                .with_gpu(2, u64::MAX),
        )
    }

    fn within(used: &[&ResourceNeeds], capacity: &ResourceNeeds) -> bool {
        let dims = Dims::of(std::iter::once(capacity).chain(used.iter().copied()));
        let cap = dims.amounts(capacity);
        let mut sum = vec![0u64; cap.len()];
        for needs in used {
            for (s, a) in sum.iter_mut().zip(dims.amounts(needs)) {
                *s = s.saturating_add(a);
            }
        }
        sum.iter().zip(&cap).all(|(s, c)| s <= c)
    }

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
        ]
    }

    /// Every objective this build implements.
    fn arb_objective() -> impl Strategy<Value = QueuePolicyName> {
        prop_oneof![
            Just(QueuePolicyName::Fifo),
            Just(QueuePolicyName::Wspt),
            Just(QueuePolicyName::CriticalPath),
            Just(QueuePolicyName::Pack)
        ]
    }

    /// The objectives whose order does not change as time passes and
    /// leases end (with no ageing): every one but `pack`, whose alignment
    /// reads what the live leases leave free.
    fn arb_stable_objective() -> impl Strategy<Value = QueuePolicyName> {
        prop_oneof![
            Just(QueuePolicyName::Fifo),
            Just(QueuePolicyName::Wspt),
            Just(QueuePolicyName::CriticalPath)
        ]
    }

    fn arb_needs() -> impl Strategy<Value = ResourceNeeds> {
        (0u32..=4, 0u64..=8, 0u32..=2, 0u32..=1).prop_map(|(cpu, ram, gpu, lic)| {
            let mut n = ResourceNeeds::new()
                .with_cpu_millis(cpu * 500)
                .with_ram_bytes(ram << 30)
                .with_gpu(gpu, 0);
            if lic > 0 {
                n.pools.insert("lic".into(), lic);
            }
            n
        })
    }

    /// `[queue.max_wait]` per class, or none.
    fn arb_max_wait() -> impl Strategy<Value = [Option<u64>; 3]> {
        [
            prop::option::of(1u64..50_000),
            prop::option::of(1u64..50_000),
            prop::option::of(1u64..50_000),
        ]
    }

    fn policy_of(
        objective: QueuePolicyName,
        backfill: BackfillMode,
        reserve_depth: u32,
        max_wait_ms: [Option<u64>; 3],
    ) -> Policy {
        Policy {
            objective,
            backfill,
            reserve_depth,
            max_wait_ms,
            ..Policy::legacy()
        }
    }

    /// Tickets with any mix of held, priority, critical path, timeout and
    /// p80.
    fn arb_tickets() -> impl Strategy<Value = Vec<Waiting>> {
        prop::collection::vec(
            (
                (arb_class(), arb_needs(), 0u64..60_000, any::<bool>()),
                (
                    prop::option::of(1u64..30_000),
                    prop::option::of(1u64..30_000),
                    -2i8..=2,
                    prop::option::of(1u64..100_000),
                ),
            ),
            1..8,
        )
        .prop_map(|v| {
            v.into_iter()
                .enumerate()
                .map(
                    |(i, ((class, needs, at, held), (timeout, p80, priority, cp)))| {
                        Waiting::new(format!("t{i}"), class, needs, at)
                            .with_held(held)
                            .with_meta(TicketMeta::new().with_priority(priority).unwrap())
                            .with_timeout_ms(timeout)
                            .with_estimate(p80.and_then(known))
                            .with_cp_ms(cp)
                    },
                )
                .collect()
        })
    }

    /// Leases as the ledger shows them: with or without an admission time,
    /// a timeout and a p80.
    fn arb_leases() -> impl Strategy<Value = Vec<LeaseView>> {
        prop::collection::vec(
            (
                arb_needs(),
                prop::option::of(0u64..60_000),
                prop::option::of(1u64..30_000),
                prop::option::of(1u64..30_000),
            ),
            0..4,
        )
        .prop_map(|v| {
            v.into_iter()
                .map(|(needs, admitted_ms, timeout_ms, p80_ms)| LeaseView {
                    admitted_ms,
                    timeout_ms,
                    p80_ms,
                    ..LeaseView::of_needs(needs)
                })
                .collect()
        })
    }

    /// The lease a ticket becomes once admitted at `now`.
    fn leased(t: &Waiting, now: u64) -> LeaseView {
        LeaseView {
            class: Some(t.class),
            admitted_ms: Some(now),
            timeout_ms: t.timeout_ms,
            p80_ms: p80(t.estimate.as_ref()),
            ..LeaseView::of_needs(t.needs.clone())
        }
    }

    /// When an oracle lease ends: each has an admission time and a bound.
    fn oracle_end(l: &LeaseView) -> u64 {
        let bound = l.timeout_ms.or(l.p80_ms).expect("an oracle bound");
        l.admitted_ms.expect("an admission time") + bound
    }

    /// Run `tickets` from `t0` under `policy`, starting from `leases`, with
    /// oracle bounds: every lease ends exactly at its bound. At each instant
    /// the first admissible ticket in queue order starts, until none is.
    /// Returns each ticket's start.
    fn simulate(
        policy: &Policy,
        capacity: &ResourceNeeds,
        leases: &[LeaseView],
        tickets: &[Waiting],
        t0: u64,
    ) -> BTreeMap<String, u64> {
        let mut leases = leases.to_vec();
        let mut waiting = tickets.to_vec();
        let mut starts = BTreeMap::new();
        let mut now = t0;
        loop {
            leases.retain(|l| oracle_end(l) > now);
            loop {
                let admitted = {
                    let ctx = ctx(capacity, &leases, &waiting, now);
                    let mut found = None;
                    for t in queue_order(&ctx, policy) {
                        match decide(&ctx, t, policy) {
                            Decision::Admit { .. } => {
                                found = Some(t.id.clone());
                                break;
                            }
                            Decision::Refuse(why) => panic!("{} refused: {why}", t.id),
                            Decision::Hold(_) => {}
                        }
                    }
                    found
                };
                let Some(id) = admitted else { break };
                let i = waiting.iter().position(|t| t.id == id).expect("waiting");
                let t = waiting.remove(i);
                leases.push(leased(&t, now));
                starts.insert(id, now);
                let used: Vec<&ResourceNeeds> = leases.iter().map(|l| &l.needs).collect();
                assert!(within(&used, capacity), "over-committed at {now}: {used:?}");
            }
            match leases.iter().map(oracle_end).min() {
                Some(next) => now = next,
                None => break,
            }
        }
        starts
    }

    /// Oracle tickets: each declares its run time as its timeout (with a
    /// p80 no longer beside it) or, without one, as its p80.
    fn arb_oracle_tickets() -> impl Strategy<Value = Vec<Waiting>> {
        prop::collection::vec(
            (
                (arb_class(), arb_needs(), 0u64..100_000),
                (1u64..20_000, any::<bool>(), 0u64..=100, -2i8..=2),
            ),
            1..8,
        )
        .prop_map(|v| {
            v.into_iter()
                .enumerate()
                .map(
                    |(i, ((class, needs, at), (run, by_timeout, pct, priority)))| {
                        let t = Waiting::new(format!("t{i}"), class, needs, at)
                            .with_meta(TicketMeta::new().with_priority(priority).unwrap());
                        if by_timeout {
                            t.with_timeout_ms(Some(run))
                                .with_estimate(known((run * pct / 100).max(1)))
                        } else {
                            t.with_estimate(known(run))
                        }
                    },
                )
                .collect()
        })
    }

    /// Oracle leases at `t0`: admitted up to 10 s before it, ending after
    /// it, all together within the host.
    fn arb_oracle_leases(t0: u64) -> impl Strategy<Value = Vec<LeaseView>> {
        prop::collection::vec(
            (arb_needs(), 0u64..10_000, 1u64..20_000, any::<bool>()),
            0..4,
        )
        .prop_map(move |v| {
            let host = host();
            let mut out: Vec<LeaseView> = Vec::new();
            for (needs, age, left, by_timeout) in v {
                let bound = age + left;
                let l = LeaseView {
                    admitted_ms: Some(t0 - age),
                    timeout_ms: by_timeout.then_some(bound),
                    p80_ms: (!by_timeout).then_some(bound),
                    ..LeaseView::of_needs(needs)
                };
                let mut used: Vec<&ResourceNeeds> = out.iter().map(|l| &l.needs).collect();
                used.push(&l.needs);
                if within(&used, &host) {
                    out.push(l);
                }
            }
            out
        })
    }

    const T0: u64 = 1_000_000;

    proptest! {
        /// Admitting every ticket EASY admits, in any order of asking, as
        /// leases end (some past their bound, some never), never puts more
        /// in use than the capacity: for fifo, wspt, critical_path and pack.
        #[test]
        fn never_over_commits(
            mut tickets in arb_tickets(),
            runs in prop::collection::vec(1u64..40_000, 8),
            objective in arb_objective(),
            depth in 0u32..=3,
            max_wait in arb_max_wait(),
            start in 0u64..100_000,
            step in 1u64..20_000,
        ) {
            let policy = policy_of(objective, BackfillMode::Easy, depth, max_wait);
            let cap = host();
            // Each lease with when it really ends (`None`: not in this run).
            let mut leases: Vec<(LeaseView, Option<u64>)> = Vec::new();
            for round in 0..4u64 {
                let now = start + round * step;
                leases.retain(|(_, end)| end.is_none_or(|e| e > now));
                let mut i = 0;
                while i < tickets.len() {
                    let candidate = tickets[i].clone();
                    let views: Vec<LeaseView> = leases.iter().map(|(l, _)| l.clone()).collect();
                    if let Decision::Admit { .. } = decide_at(&cap, &views, &tickets, &candidate, now, &policy) {
                        let end = (round % 2 == 0).then_some(now + runs[i % runs.len()]);
                        leases.push((leased(&candidate, now), end));
                        tickets.remove(i);
                        let used: Vec<&ResourceNeeds> = leases.iter().map(|(l, _)| &l.needs).collect();
                        prop_assert!(within(&used, &cap), "{used:?}");
                    } else {
                        i += 1;
                    }
                }
            }
        }

        /// With oracle bounds, every ticket EASY protects starts exactly
        /// when the plan made before any backfill said, and the head (the
        /// first ticket that cannot start now) starts exactly when it does
        /// with backfill off. Only for objectives whose order holds still:
        /// under `pack` the order itself moves as leases end, so a ticket
        /// can be passed by the policy, not by backfill.
        #[test]
        fn oracle_bounds_keep_every_protected_start(
            tickets in arb_oracle_tickets(),
            leases in arb_oracle_leases(T0),
            objective in arb_stable_objective(),
            depth in 1u32..=3,
        ) {
            let cap = host();
            // No ageing and no max_wait, so the order never changes.
            let policy = Policy {
                age_step_ms: 0,
                ..policy_of(objective, BackfillMode::Easy, depth, [None; 3])
            };
            let nobody = Waiting::new("~", QueueClass::Batch, ResourceNeeds::new(), T0);
            let plan = {
                let ctx = ctx(&cap, &leases, &tickets, T0);
                let ahead: Vec<&Waiting> = tickets.iter().collect();
                Plan::new(&nobody, &ctx, &policy, &ahead)
            };
            let easy_starts = simulate(&policy, &cap, &leases, &tickets, T0);
            prop_assert_eq!(easy_starts.len(), tickets.len(), "every ticket runs");
            for p in &plan.protected {
                prop_assert!(p.start_ms.is_some(), "{p:?}: every oracle end is known");
                prop_assert_eq!(easy_starts.get(&p.id).copied(), p.start_ms, "{:?}", p);
            }
            if let Some(head) = plan.protected.iter().find(|p| p.start_ms != Some(T0)) {
                let off = Policy { backfill: BackfillMode::Off, ..policy };
                let off_starts = simulate(&off, &cap, &leases, &tickets, T0);
                prop_assert_eq!(easy_starts.get(&head.id), off_starts.get(&head.id));
            }
        }

        /// When no node and no lease has a bound, EASY decides exactly as
        /// conservative backfill does.
        #[test]
        fn with_every_bound_unknown_easy_is_conservative(
            tickets in arb_tickets(),
            leases in arb_leases(),
            objective in arb_objective(),
            depth in 0u32..=3,
            max_wait in arb_max_wait(),
            now in 0u64..120_000,
        ) {
            let tickets: Vec<Waiting> = tickets
                .into_iter()
                .map(|t| t.with_timeout_ms(None).with_estimate(None))
                .collect();
            let leases: Vec<LeaseView> = leases
                .into_iter()
                .map(|l| LeaseView { timeout_ms: None, p80_ms: None, ..l })
                .collect();
            let cap = host();
            let easy = policy_of(objective, BackfillMode::Easy, depth, max_wait);
            let conservative = Policy { backfill: BackfillMode::Conservative, ..easy };
            for me in &tickets {
                let e = decide_at(&cap, &leases, &tickets, me, now, &easy);
                let c = decide_at(&cap, &leases, &tickets, me, now, &conservative);
                prop_assert_eq!(&e, &c, "{}", me.id);
            }
        }

        /// Every starving ticket ahead is protected whatever the depth, only
        /// tickets ahead are, and at most `reserve_depth` others get a
        /// shadow time.
        #[test]
        fn starving_tickets_are_always_protected(
            tickets in arb_tickets(),
            leases in arb_leases(),
            objective in arb_objective(),
            depth in 0u32..=2,
            max_wait in arb_max_wait(),
            now in 0u64..120_000,
            pick in any::<prop::sample::Index>(),
        ) {
            let policy = policy_of(objective, BackfillMode::Easy, depth, max_wait);
            let cap = host();
            let me = &tickets[pick.index(tickets.len())];
            let ctx = ctx(&cap, &leases, &tickets, now);
            let order = queue_order(&ctx, &policy);
            let at = order.iter().position(|t| t.id == me.id).expect("me is waiting");
            let ahead: Vec<&Waiting> = order[..at].iter().copied().filter(|t| !t.held).collect();
            let plan = Plan::new(me, &ctx, &policy, &ahead);
            for t in &ahead {
                if starvation::is_starving(t, &policy, now) {
                    let p = plan.protected.iter().find(|p| p.id == t.id);
                    prop_assert!(p.is_some_and(|p| p.starving), "{} starves", t.id);
                }
            }
            for p in &plan.protected {
                prop_assert!(ahead.iter().any(|t| t.id == p.id), "{} is not ahead", p.id);
            }
            let shadowed = plan
                .protected
                .iter()
                .filter(|p| !p.starving && p.start_ms.is_some_and(|s| s > now))
                .count();
            prop_assert!(shadowed <= depth as usize, "{:?}", plan.protected);
        }
    }
}
