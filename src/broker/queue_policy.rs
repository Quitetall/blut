// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue ordering policy (#138, P138-ledger): which waiting ledger entry is
//! admitted next, by queue class and arrival.
//!
//! `decide` is pure: the ledger reads its files, calls it for one waiting
//! node and acts on the answer. The rules:
//! - tickets are ordered by class rank ([`QueueClass::rank`]), less one rank
//!   per `age_step` waited (never below 0), then by arrival (FIFO);
//! - a node is admitted all-or-nothing: every resource it needs must fit what
//!   the live leases leave free;
//! - conservative backfill: a node behind others starts only when it still
//!   fits after reserving the needs of every ticket ahead of it that is not
//!   held by an earlier layer, so it never delays them;
//! - a ticket held by an earlier layer (an ambient rule, a pause) keeps its
//!   place but reserves nothing;
//! - a node whose needs exceed the host's whole capacity is refused.

use std::collections::BTreeMap;

use blut_types::admission::{HoldKind, HoldReason, QueueClass, ResourceNeeds};

/// The rule name of a queue-order hold.
pub(crate) const QUEUE_ORDER: &str = "queue.order";

/// One waiting ticket as the policy sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Waiting {
    /// Unique key of the ticket (its file stem).
    pub(crate) id: String,
    pub(crate) class: QueueClass,
    pub(crate) needs: ResourceNeeds,
    pub(crate) enqueued_ms: u64,
    /// Held by an earlier layer: keeps its place, reserves nothing.
    pub(crate) held: bool,
}

/// The `[queue]` settings the policy reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Policy {
    /// One class rank of ageing per this many milliseconds; `0` is no ageing.
    pub(crate) age_step_ms: u64,
    pub(crate) backfill: bool,
}

impl Policy {
    /// The policy of a `[queue]` table.
    pub(crate) fn from_config(queue: &crate::config::broker::pools::QueueConfig) -> Self {
        Self {
            age_step_ms: queue.age_step_secs().saturating_mul(1000),
            backfill: queue.backfill(),
        }
    }
}

/// The policy's answer for one node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Decision {
    /// Start now.
    Admit,
    /// Not yet, for these reasons.
    Hold(Vec<HoldReason>),
    /// Never: the needs exceed the host's capacity.
    Refuse(String),
}

/// Sort key of a ticket at `now_ms`: aged class rank, then arrival, then id.
fn order_key<'a>(ticket: &'a Waiting, now_ms: u64, policy: &Policy) -> (u64, u64, &'a str) {
    let rank = u64::from(ticket.class.rank());
    let steps = now_ms
        .saturating_sub(ticket.enqueued_ms)
        .checked_div(policy.age_step_ms)
        .unwrap_or(0);
    (rank.saturating_sub(steps), ticket.enqueued_ms, &ticket.id)
}

/// `tickets` in queue order at `now_ms`.
pub(crate) fn queue_order<'a>(
    tickets: &'a [Waiting],
    now_ms: u64,
    policy: &Policy,
) -> Vec<&'a Waiting> {
    let mut ordered: Vec<&Waiting> = tickets.iter().collect();
    ordered.sort_by(|a, b| order_key(a, now_ms, policy).cmp(&order_key(b, now_ms, policy)));
    ordered
}

/// The tickets ahead of `candidate` (not including it).
fn ahead<'a>(
    tickets: &'a [Waiting],
    candidate: &Waiting,
    now_ms: u64,
    policy: &Policy,
) -> Vec<&'a Waiting> {
    let key = order_key(candidate, now_ms, policy);
    tickets
        .iter()
        .filter(|t| t.id != candidate.id && order_key(t, now_ms, policy) < key)
        .collect()
}

/// One admitted resource: its rule name, the hold kind and the unit it is
/// shown in.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Dim {
    Cpu,
    Ram,
    Gpu,
    Pool(String),
}

impl Dim {
    fn rule(&self) -> String {
        match self {
            Dim::Cpu => "capacity.cpu".into(),
            Dim::Ram => "capacity.ram".into(),
            Dim::Gpu => "capacity.gpu".into(),
            Dim::Pool(name) => format!("pool.{name}"),
        }
    }

    fn resource(&self) -> String {
        match self {
            Dim::Cpu => "cpu".into(),
            Dim::Ram => "ram".into(),
            Dim::Gpu => "gpu".into(),
            Dim::Pool(name) => name.clone(),
        }
    }

    /// A raw amount in the unit holds print, and that unit.
    fn shown(&self, amount: u64) -> (f64, &'static str) {
        match self {
            Dim::Cpu => (amount as f64 / 1000.0, ""),
            Dim::Ram => (amount as f64 / (1u64 << 30) as f64, "G"),
            Dim::Gpu | Dim::Pool(_) => (amount as f64, ""),
        }
    }

    fn get(&self, needs: &ResourceNeeds) -> u64 {
        match self {
            Dim::Cpu => u64::from(needs.cpu_millis),
            Dim::Ram => needs.ram_bytes,
            Dim::Gpu => u64::from(needs.gpu.count),
            Dim::Pool(name) => u64::from(needs.pools.get(name).copied().unwrap_or(0)),
        }
    }
}

/// The resources a decision compares: cpu, ram, gpu and every pool any of
/// the inputs names.
fn dims<'a>(all: impl IntoIterator<Item = &'a ResourceNeeds>) -> Vec<Dim> {
    let mut pools: BTreeMap<String, ()> = BTreeMap::new();
    for needs in all {
        for name in needs.pools.keys() {
            pools.insert(name.clone(), ());
        }
    }
    let mut dims = vec![Dim::Cpu, Dim::Ram, Dim::Gpu];
    dims.extend(pools.into_keys().map(Dim::Pool));
    dims
}

fn sum<'a>(dim: &Dim, needs: impl IntoIterator<Item = &'a ResourceNeeds>) -> u64 {
    needs
        .into_iter()
        .fold(0u64, |acc, n| acc.saturating_add(dim.get(n)))
}

/// A reading as holds print it: whole numbers bare, else two decimals at most.
fn fmt_amount(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// The hold of a resource that does not fit: `used` of `capacity` in use.
fn capacity_hold(dim: &Dim, used: u64, capacity: u64, need: u64) -> HoldReason {
    let (current, unit) = dim.shown(used);
    let (limit, _) = dim.shown(capacity);
    let (needed, _) = dim.shown(need);
    let kind = match dim {
        Dim::Pool(_) => HoldKind::Pool,
        _ => HoldKind::Capacity,
    };
    HoldReason::new(dim.rule(), kind)
        .with_resource(dim.resource())
        .with_current(current)
        .with_limit("<=", limit)
        .with_unit(unit)
        .with_reason(format!("needs {}{unit}", fmt_amount(needed)))
}

/// The hold of a node behind `n` others.
pub(crate) fn queue_hold(n: usize) -> HoldReason {
    HoldReason::new(QUEUE_ORDER, HoldKind::Queue)
        .with_resource("queue")
        .with_reason(format!("behind {n} higher-priority node(s)"))
}

/// Decide whether `candidate` may start now.
///
/// `capacity` is what the host may hand out (its `pools` holds each pool's
/// slot count, `gpu.min_vram_mib` the largest device's VRAM); `leases` are
/// the needs of every live lease, plus any use outside the ledger (legacy
/// slot holders); `tickets` are the waiting tickets, which may include
/// `candidate` itself.
pub(crate) fn decide(
    capacity: &ResourceNeeds,
    leases: &[ResourceNeeds],
    tickets: &[Waiting],
    candidate: &Waiting,
    now_ms: u64,
    policy: &Policy,
) -> Decision {
    if let Err(over) = candidate.needs.fits_within(capacity) {
        return Decision::Refuse(format!(
            "needs {} can never fit this host ({})",
            candidate.needs,
            over.join("; ")
        ));
    }
    let ahead = ahead(tickets, candidate, now_ms, policy);
    if candidate.held {
        return Decision::Hold(vec![queue_hold(ahead.len())]);
    }
    let blocking: Vec<&Waiting> = ahead.into_iter().filter(|t| !t.held).collect();
    let dims = dims(
        std::iter::once(capacity)
            .chain(leases)
            .chain(std::iter::once(&candidate.needs))
            .chain(blocking.iter().map(|t| &t.needs)),
    );

    let mut holds = Vec::new();
    for dim in &dims {
        let need = dim.get(&candidate.needs);
        if need == 0 {
            continue;
        }
        let cap = dim.get(capacity);
        let used = sum(dim, leases);
        if used.saturating_add(need) > cap {
            holds.push(capacity_hold(dim, used, cap, need));
        }
    }
    if blocking.is_empty() {
        return if holds.is_empty() {
            Decision::Admit
        } else {
            Decision::Hold(holds)
        };
    }
    let behind = queue_hold(blocking.len());
    if !holds.is_empty() {
        holds.push(behind);
        return Decision::Hold(holds);
    }
    if !policy.backfill {
        return Decision::Hold(vec![behind]);
    }
    // Conservative backfill: fit after reserving every unheld ticket ahead.
    let fits = dims.iter().all(|dim| {
        let need = dim.get(&candidate.needs);
        need == 0
            || sum(dim, leases)
                .saturating_add(sum(dim, blocking.iter().map(|t| &t.needs)))
                .saturating_add(need)
                <= dim.get(capacity)
    });
    if fits {
        Decision::Admit
    } else {
        Decision::Hold(vec![behind])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const POLICY: Policy = Policy {
        age_step_ms: 300_000,
        backfill: true,
    };

    fn cap(cpu: u32, gpu: u32) -> ResourceNeeds {
        let mut cap = ResourceNeeds::new()
            .with_cpu_millis(cpu * 1000)
            .with_ram_bytes(64 << 30)
            .with_gpu(gpu, u64::MAX);
        cap.pools.insert("lic".into(), 1);
        cap
    }

    fn cpu(n: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(n * 1000)
    }

    fn ticket(id: &str, class: QueueClass, needs: ResourceNeeds, at: u64) -> Waiting {
        Waiting {
            id: id.into(),
            class,
            needs,
            enqueued_ms: at,
            held: false,
        }
    }

    fn rules(d: &Decision) -> Vec<String> {
        match d {
            Decision::Hold(h) => h.iter().map(|h| h.rule.clone()).collect(),
            Decision::Admit => vec!["admit".into()],
            Decision::Refuse(m) => vec![format!("refuse: {m}")],
        }
    }

    #[test]
    fn a_lone_ticket_is_admitted_when_it_fits_and_held_when_not() {
        let me = ticket("a", QueueClass::Batch, cpu(3), 0);
        assert_eq!(
            decide(&cap(4, 0), &[], std::slice::from_ref(&me), &me, 0, &POLICY),
            Decision::Admit
        );
        match decide(
            &cap(4, 0),
            &[cpu(2)],
            std::slice::from_ref(&me),
            &me,
            0,
            &POLICY,
        ) {
            Decision::Hold(h) => {
                assert_eq!(h.len(), 1);
                assert_eq!(h[0].rule, "capacity.cpu");
                assert_eq!(h[0].kind, HoldKind::Capacity);
                assert_eq!(h[0].current, Some(2.0));
                assert_eq!(h[0].limit, Some(4.0));
                assert_eq!(
                    h[0].to_string(),
                    "held by capacity.cpu: 2 (limit <= 4) - needs 3"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn needs_beyond_capacity_are_refused() {
        let me = ticket("a", QueueClass::Batch, cpu(5), 0);
        assert!(matches!(
            decide(&cap(4, 0), &[], &[], &me, 0, &POLICY),
            Decision::Refuse(m) if m.contains("cpu")
        ));
        let pool = ticket(
            "b",
            QueueClass::Batch,
            ResourceNeeds::new().with_pool("nope", 1),
            0,
        );
        assert!(matches!(
            decide(&cap(4, 0), &[], &[], &pool, 0, &POLICY),
            Decision::Refuse(m) if m.contains("pool nope: not configured")
        ));
    }

    #[test]
    fn pools_hold_with_their_use() {
        let mut lic = ResourceNeeds::new();
        lic.pools.insert("lic".into(), 1);
        let me = ticket("a", QueueClass::Batch, lic.clone(), 0);
        match decide(&cap(4, 0), &[lic], &[], &me, 0, &POLICY) {
            Decision::Hold(h) => {
                assert_eq!(h[0].rule, "pool.lic");
                assert_eq!(h[0].kind, HoldKind::Pool);
                assert_eq!((h[0].current, h[0].limit), (Some(1.0), Some(1.0)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn class_then_age_then_fifo() {
        let batch = ticket("b", QueueClass::Batch, cpu(4), 0);
        let ci = ticket("c", QueueClass::Ci, cpu(4), 10);
        let tickets = [batch.clone(), ci.clone()];
        // Both fit only one at a time: the CI ticket goes first.
        assert_eq!(
            decide(&cap(4, 0), &[], &tickets, &ci, 20, &POLICY),
            Decision::Admit
        );
        assert_eq!(
            rules(&decide(&cap(4, 0), &[], &tickets, &batch, 20, &POLICY)),
            [QUEUE_ORDER]
        );
        // One age step later the batch ticket ranks with CI and is older.
        let later = 300_000 + 5;
        assert_eq!(
            decide(&cap(4, 0), &[], &tickets, &batch, later, &POLICY),
            Decision::Admit
        );
    }

    #[test]
    fn backfill_never_delays_a_ticket_ahead() {
        let mut lic = cpu(1);
        lic.pools.insert("lic".into(), 1);
        let head = ticket("h", QueueClass::Interactive, lic.clone(), 0);
        let small = ticket("s", QueueClass::Batch, cpu(1), 1);
        let big = ticket("g", QueueClass::Batch, cpu(3), 2);
        let tickets = [head.clone(), small.clone(), big.clone()];
        let leases = [lic];
        assert_eq!(
            rules(&decide(&cap(4, 0), &leases, &tickets, &head, 3, &POLICY)),
            ["pool.lic"]
        );
        assert_eq!(
            decide(&cap(4, 0), &leases, &tickets, &small, 3, &POLICY),
            Decision::Admit
        );
        assert_eq!(
            rules(&decide(&cap(4, 0), &leases, &tickets, &big, 3, &POLICY)),
            [QUEUE_ORDER]
        );
        let no_backfill = Policy {
            backfill: false,
            ..POLICY
        };
        assert_eq!(
            rules(&decide(
                &cap(4, 0),
                &leases,
                &tickets,
                &small,
                3,
                &no_backfill
            )),
            [QUEUE_ORDER]
        );
    }

    #[test]
    fn a_held_ticket_keeps_its_place_but_reserves_nothing() {
        let mut held = ticket("h", QueueClass::Interactive, cpu(2), 0);
        held.held = true;
        let big = ticket("g", QueueClass::Batch, cpu(3), 2);
        let tickets = [held.clone(), big.clone()];
        assert_eq!(
            decide(&cap(4, 0), &[cpu(1)], &tickets, &big, 3, &POLICY),
            Decision::Admit
        );
        assert_eq!(ahead(&tickets, &big, 3, &POLICY).len(), 1);
        match decide(&cap(4, 0), &[], &tickets, &held, 3, &POLICY) {
            Decision::Hold(h) => {
                assert_eq!(h.len(), 1);
                assert_eq!(
                    h[0].to_string(),
                    "held by queue.order - behind 0 higher-priority node(s)"
                );
            }
            other => panic!("{other:?}"),
        }
    }

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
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

    fn arb_tickets() -> impl Strategy<Value = Vec<Waiting>> {
        prop::collection::vec(
            (arb_class(), arb_needs(), 0u64..2_000_000, any::<bool>()),
            1..8,
        )
        .prop_map(|v| {
            v.into_iter()
                .enumerate()
                .map(|(i, (class, needs, at, held))| Waiting {
                    id: format!("t{i}"),
                    class,
                    needs,
                    enqueued_ms: at,
                    held,
                })
                .collect()
        })
    }

    fn host() -> ResourceNeeds {
        let mut cap = ResourceNeeds::new()
            .with_cpu_millis(4000)
            .with_ram_bytes(16 << 30)
            .with_gpu(2, u64::MAX);
        cap.pools.insert("lic".into(), 1);
        cap
    }

    fn within(used: &[ResourceNeeds], cap: &ResourceNeeds) -> bool {
        dims(std::iter::once(cap).chain(used))
            .iter()
            .all(|d| sum(d, used) <= d.get(cap))
    }

    proptest! {
        /// Admitting every ticket the policy admits, in any order of asking,
        /// never puts more in use than the capacity.
        #[test]
        fn never_over_commits(mut tickets in arb_tickets(), backfill in any::<bool>(), now in 0u64..4_000_000) {
            let policy = Policy { age_step_ms: 300_000, backfill };
            let cap = host();
            let mut leases: Vec<ResourceNeeds> = Vec::new();
            for _round in 0..3 {
                let mut i = 0;
                while i < tickets.len() {
                    let candidate = tickets[i].clone();
                    if let Decision::Admit = decide(&cap, &leases, &tickets, &candidate, now, &policy) {
                        leases.push(candidate.needs.clone());
                        tickets.remove(i);
                        prop_assert!(within(&leases, &cap), "{leases:?}");
                    } else {
                        i += 1;
                    }
                }
            }
        }

        /// Under steady release, the unheld head of the queue is admitted
        /// once enough leases have ended.
        #[test]
        fn the_head_is_admitted_under_steady_release(
            tickets in arb_tickets(),
            mut leases in prop::collection::vec(arb_needs(), 0..6),
            now in 0u64..4_000_000,
        ) {
            let cap = host();
            let mut tickets: Vec<Waiting> = tickets
                .into_iter()
                .filter(|t| t.needs.fits_within(&cap).is_ok())
                .map(|mut t| { t.held = false; t })
                .collect();
            prop_assume!(!tickets.is_empty());
            let head = queue_order(&tickets, now, &POLICY)[0].clone();
            tickets.retain(|t| t.id != head.id);
            tickets.push(head.clone());
            let mut admitted = false;
            for _ in 0..=leases.len() {
                if decide(&cap, &leases, &tickets, &head, now, &POLICY) == Decision::Admit {
                    admitted = true;
                    break;
                }
                leases.pop();
            }
            prop_assert!(admitted, "head {head:?} never admitted");
        }

        /// A later interactive ticket goes ahead of a batch one exactly while
        /// the batch ticket has waited less than two age steps.
        #[test]
        fn interactive_overtakes_batch_within_the_ageing_bound(
            t0 in 0u64..1_000_000,
            gap in 0u64..1_000_000,
            wait in 0u64..2_000_000,
        ) {
            let t1 = t0 + gap;
            let now = t1 + wait;
            let batch = ticket("b", QueueClass::Batch, cpu(4), t0);
            let inter = ticket("i", QueueClass::Interactive, cpu(4), t1);
            let tickets = [batch.clone(), inter.clone()];
            let first = &queue_order(&tickets, now, &POLICY)[0].id;
            let bound = 2 * POLICY.age_step_ms;
            if now - t0 < bound {
                prop_assert_eq!(first, "i");
                prop_assert_eq!(decide(&cap(4, 0), &[], &tickets, &inter, now, &POLICY), Decision::Admit);
            } else {
                prop_assert_eq!(first, "b");
            }
        }
    }
}
