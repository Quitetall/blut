// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue ordering policy (#138, P138-ledger; 0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): which waiting ledger entry is admitted next.
//!
//! `decide` is pure: the ledger reads its files, builds an `OrderCtx` and
//! calls it for one waiting node, then acts on the answer. The rules:
//! - tickets are ordered by a starving ticket first (`broker::starvation`),
//!   then class rank ([`QueueClass::rank`]) less one rank per `age_step`
//!   waited (never below 0), then fair share (`broker::fair_share`), then the
//!   policy's objective (`broker::objective`; `fifo` is higher priority
//!   first), then arrival (FIFO). With every new key at its default this is
//!   the 0.3 order;
//! - a node is admitted all-or-nothing: every resource it needs must fit what
//!   the live leases leave free;
//! - conservative backfill: a node behind others starts only when it still
//!   fits after reserving the needs of every ticket ahead of it that is not
//!   held by an earlier layer, so it never delays them; EASY backfill asks
//!   `broker::backfill` instead;
//! - a ticket held by an earlier layer (an ambient rule, a pause, presence, a
//!   dependency) or over its fair-share cap keeps its place but reserves
//!   nothing;
//! - a node whose needs exceed the host's whole capacity is refused.

use std::collections::BTreeMap;
use std::fmt;

use blut_types::admission::{HoldKind, HoldReason, QueueClass, ResourceNeeds};
use blut_types::queue::Estimate;
use blut_types::sched::{BackfillMode, QueuePolicyName, TicketMeta};

use super::fair_share::{self, FairUsage};
use super::objective::{self, ObjectiveKey};
use super::starvation;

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
    /// What the ticket carries besides class and needs.
    pub(crate) meta: TicketMeta,
    /// Its duration estimate, when known.
    pub(crate) estimate: Option<Estimate>,
    /// Its remaining critical path (ms), when known.
    pub(crate) cp_ms: Option<u64>,
    /// Its declared hard timeout (ms).
    pub(crate) timeout_ms: Option<u64>,
    /// Filed by a nested launch under a parent lease.
    pub(crate) nested: bool,
}

impl Waiting {
    /// An unheld ticket with no metadata, estimate or timeout.
    pub(crate) fn new(
        id: impl Into<String>,
        class: QueueClass,
        needs: ResourceNeeds,
        enqueued_ms: u64,
    ) -> Self {
        Self {
            id: id.into(),
            class,
            needs,
            enqueued_ms,
            held: false,
            meta: TicketMeta::default(),
            estimate: None,
            cp_ms: None,
            timeout_ms: None,
            nested: false,
        }
    }

    /// Mark it held (or not) by an earlier layer.
    pub(crate) fn with_held(mut self, held: bool) -> Self {
        self.held = held;
        self
    }

    /// Set its metadata.
    pub(crate) fn with_meta(mut self, meta: TicketMeta) -> Self {
        self.meta = meta;
        self
    }

    /// Set its estimate.
    pub(crate) fn with_estimate(mut self, estimate: Option<Estimate>) -> Self {
        self.estimate = estimate;
        self
    }

    /// Set its remaining critical path.
    pub(crate) fn with_cp_ms(mut self, cp_ms: Option<u64>) -> Self {
        self.cp_ms = cp_ms;
        self
    }

    /// Set its hard timeout.
    pub(crate) fn with_timeout_ms(mut self, timeout_ms: Option<u64>) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Mark it nested (or not).
    pub(crate) fn with_nested(mut self, nested: bool) -> Self {
        self.nested = nested;
        self
    }
}

/// One live lease as the policy sees it. Use outside the ledger (legacy
/// slot holders) is a view with only `needs`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LeaseView {
    pub(crate) needs: ResourceNeeds,
    pub(crate) class: Option<QueueClass>,
    pub(crate) project: Option<String>,
    pub(crate) admitted_ms: Option<u64>,
    pub(crate) p80_ms: Option<u64>,
    pub(crate) timeout_ms: Option<u64>,
}

impl LeaseView {
    /// Use of `needs` with nothing else known.
    pub(crate) fn of_needs(needs: ResourceNeeds) -> Self {
        Self {
            needs,
            ..Self::default()
        }
    }
}

/// What one decision reads: the host's capacity (its `pools` holds each
/// pool's slot count, `gpu.min_vram_mib` the largest device's VRAM), the
/// live leases and use outside the ledger, the waiting tickets (which may
/// include the candidate) and the fair-share usage.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OrderCtx<'a> {
    pub(crate) capacity: &'a ResourceNeeds,
    pub(crate) leases: &'a [LeaseView],
    pub(crate) waiting: &'a [Waiting],
    pub(crate) fair: &'a FairUsage,
    pub(crate) now_ms: u64,
}

/// Fair-share settings the policy carries. Per-project weights travel in
/// [`FairUsage`], so this stays `Copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FairPolicy {
    pub(crate) enabled: bool,
    pub(crate) half_life_ms: u64,
    pub(crate) default_weight: u32,
    pub(crate) cap_permille: Option<u16>,
}

/// The `[queue]` settings the policy reads. Arrays indexed by class are in
/// [`QueueClass::rank`] order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Policy {
    /// One class rank of ageing per this many milliseconds; `0` is no ageing.
    pub(crate) age_step_ms: u64,
    pub(crate) objective: QueuePolicyName,
    pub(crate) backfill: BackfillMode,
    /// Starvation bound per class.
    pub(crate) max_wait_ms: [Option<u64>; 3],
    /// Class weights (interactive, ci, batch).
    pub(crate) class_weights: [u32; 3],
    /// `hybrid` weights (time, dependency, pack, age, fair).
    pub(crate) hybrid: [u32; 5],
    pub(crate) reserve_depth: u32,
    pub(crate) unknown_estimate_ms: u64,
    pub(crate) fair: FairPolicy,
}

/// A `[queue]` setting this build refuses to run with: an objective or a
/// backfill mode whose package has not landed. Every refusal of
/// `Policy::from_config` is this type, so a caller classifies it by a
/// downcast through `anyhow::Error::chain()`, never by its text.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostConfigRefusal {
    /// Why, naming the package that implements the setting.
    pub reason: String,
}

impl HostConfigRefusal {
    /// A refusal for `reason`.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for HostConfigRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for HostConfigRefusal {}

/// Whether a hold of `kind` comes from a layer outside the queue (an ambient
/// rule, a pause, presence or a dependency). A ticket carrying one keeps its
/// place but reserves nothing, and never starves.
pub(crate) fn is_external_hold(kind: HoldKind) -> bool {
    matches!(
        kind,
        HoldKind::Ambient | HoldKind::Paused | HoldKind::Presence | HoldKind::Dependency
    )
}

/// The index of `class` in the per-class arrays of [`Policy`].
pub(crate) fn class_index(class: QueueClass) -> usize {
    usize::from(class.rank()).min(2)
}

impl Policy {
    /// The policy of an empty `[queue]` table: ageing every 300 s, fifo,
    /// conservative backfill, no starvation bound, fair share off.
    pub(crate) const fn legacy() -> Self {
        Self {
            age_step_ms: 300_000,
            objective: QueuePolicyName::Fifo,
            backfill: BackfillMode::Conservative,
            max_wait_ms: [None; 3],
            class_weights: [4, 2, 1],
            hybrid: [1; 5],
            reserve_depth: 1,
            unknown_estimate_ms: 30 * 60 * 1000,
            fair: FairPolicy {
                enabled: false,
                half_life_ms: 6 * 3600 * 1000,
                default_weight: 1,
                cap_permille: None,
            },
        }
    }

    /// The policy of a `[queue]` table. An objective or backfill mode this
    /// build does not implement is refused, naming the package that does.
    pub(crate) fn from_config(
        queue: &crate::config::broker::pools::QueueConfig,
    ) -> Result<Self, HostConfigRefusal> {
        let objective = queue.policy();
        if !objective::implemented(objective) {
            return Err(HostConfigRefusal::new(format!(
                "[queue] policy = \"{objective}\" is not implemented in this build ({})",
                objective::package(objective)
            )));
        }
        let backfill = queue.backfill_mode();
        if backfill == BackfillMode::Easy && !super::backfill::IMPLEMENTED {
            return Err(HostConfigRefusal::new(format!(
                "[queue] backfill = \"easy\" is not implemented in this build ({})",
                super::backfill::PACKAGE
            )));
        }
        let ms = |d: std::time::Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let classes = [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch];
        let fair = queue.fair_share();
        let hybrid = queue.hybrid().as_array();
        Ok(Self {
            age_step_ms: queue.age_step_secs().saturating_mul(1000),
            objective,
            backfill,
            max_wait_ms: classes.map(|c| queue.max_wait(c).map(ms)),
            class_weights: classes.map(|c| queue.class_weight(c)),
            hybrid,
            reserve_depth: queue.reserve_depth(),
            unknown_estimate_ms: ms(queue.unknown_estimate()),
            fair: FairPolicy {
                enabled: fair.enabled,
                half_life_ms: fair.half_life.as_millis_u64(),
                default_weight: fair.default_weight,
                cap_permille: fair.cap_permille,
            },
        })
    }

    /// The starvation bound of `class`.
    pub(crate) fn max_wait_ms(&self, class: QueueClass) -> Option<u64> {
        self.max_wait_ms[class_index(class)]
    }
}

/// The policy's answer for one node.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Decision {
    /// Start now. `backfilled` is true exactly when unheld tickets were ahead
    /// of it.
    Admit { backfilled: bool },
    /// Not yet, for these reasons.
    Hold(Vec<HoldReason>),
    /// Never: the needs exceed the host's capacity.
    Refuse(String),
}

/// The sort key of a ticket: starving first, then the aged class band, fair
/// share, the objective, arrival and id.
type OrderKey<'a> = (u8, u64, u128, ObjectiveKey, u64, &'a str);

/// Sort key of `ticket` at `ctx.now_ms`.
fn order_key<'a>(ticket: &'a Waiting, ctx: &OrderCtx<'_>, policy: &Policy) -> OrderKey<'a> {
    let starving = u8::from(!starvation::is_starving(ticket, policy, ctx.now_ms));
    let rank = u64::from(ticket.class.rank());
    let steps = ctx
        .now_ms
        .saturating_sub(ticket.enqueued_ms)
        .checked_div(policy.age_step_ms)
        .unwrap_or(0);
    let fair = fair_share::rank(
        ticket.class,
        ticket.meta.project.as_deref(),
        ctx.fair,
        policy,
    );
    (
        starving,
        rank.saturating_sub(steps),
        fair,
        objective::key(policy, ticket, ctx),
        ticket.enqueued_ms,
        &ticket.id,
    )
}

/// The waiting tickets of `ctx` in queue order.
pub(crate) fn queue_order<'a>(ctx: &OrderCtx<'a>, policy: &Policy) -> Vec<&'a Waiting> {
    let waiting: &'a [Waiting] = ctx.waiting;
    let mut keyed: Vec<(OrderKey<'a>, &'a Waiting)> = waiting
        .iter()
        .map(|t| (order_key(t, ctx, policy), t))
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, t)| t).collect()
}

/// The tickets of `ctx` ahead of `candidate` (not including it).
fn ahead<'a>(ctx: &OrderCtx<'a>, candidate: &Waiting, policy: &Policy) -> Vec<&'a Waiting> {
    let key = order_key(candidate, ctx, policy);
    let waiting: &'a [Waiting] = ctx.waiting;
    waiting
        .iter()
        .filter(|t| t.id != candidate.id && order_key(t, ctx, policy) < key)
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

/// The queue holds of a held ticket behind `n` others: none when nothing is
/// ahead, since its own holds are what keep it waiting (S2a: no hold says
/// "behind 0").
fn held_queue_holds(n: usize) -> Vec<HoldReason> {
    if n == 0 {
        Vec::new()
    } else {
        vec![queue_hold(n)]
    }
}

/// Decide whether `candidate` may start now against `ctx`: its leases are
/// every live lease plus any use outside the ledger, its tickets the waiting
/// ones (which may include `candidate` itself).
pub(crate) fn decide(ctx: &OrderCtx<'_>, candidate: &Waiting, policy: &Policy) -> Decision {
    let capacity = ctx.capacity;
    if let Err(over) = candidate.needs.fits_within(capacity) {
        return Decision::Refuse(format!(
            "needs {} can never fit this host ({})",
            candidate.needs,
            over.join("; ")
        ));
    }
    let ahead = ahead(ctx, candidate, policy);
    if candidate.held {
        return Decision::Hold(held_queue_holds(ahead.len()));
    }
    let capped = fair_share::cap_holds(candidate, ctx, policy);
    if !capped.is_empty() {
        return Decision::Hold(capped);
    }
    // A ticket over its fair-share cap counts as held: it keeps its place
    // and reserves nothing.
    let blocking: Vec<&Waiting> = ahead
        .into_iter()
        .filter(|t| !t.held && fair_share::cap_holds(t, ctx, policy).is_empty())
        .collect();
    let leases: Vec<&ResourceNeeds> = ctx.leases.iter().map(|l| &l.needs).collect();
    let dims = dims(
        std::iter::once(capacity)
            .chain(leases.iter().copied())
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
        let used = sum(dim, leases.iter().copied());
        if used.saturating_add(need) > cap {
            holds.push(capacity_hold(dim, used, cap, need));
        }
    }
    if blocking.is_empty() {
        return if holds.is_empty() {
            Decision::Admit { backfilled: false }
        } else {
            Decision::Hold(holds)
        };
    }
    let behind = queue_hold(blocking.len());
    if !holds.is_empty() {
        holds.push(behind);
        return Decision::Hold(holds);
    }
    match policy.backfill {
        BackfillMode::Off => Decision::Hold(vec![behind]),
        BackfillMode::Easy => match super::backfill::check(candidate, ctx, policy, &blocking) {
            Ok(()) => Decision::Admit { backfilled: true },
            Err(holds) => Decision::Hold(holds),
        },
        // Conservative backfill: fit after reserving every unheld ticket
        // ahead.
        _ => {
            let fits = dims.iter().all(|dim| {
                let need = dim.get(&candidate.needs);
                need == 0
                    || sum(dim, leases.iter().copied())
                        .saturating_add(sum(dim, blocking.iter().map(|t| &t.needs)))
                        .saturating_add(need)
                        <= dim.get(capacity)
            });
            if fits {
                Decision::Admit { backfilled: true }
            } else {
                Decision::Hold(vec![behind])
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const POLICY: Policy = Policy::legacy();
    static NO_FAIR: std::sync::LazyLock<FairUsage> = std::sync::LazyLock::new(FairUsage::default);
    /// Ordering never reads the capacity.
    static NO_CAPACITY: std::sync::LazyLock<ResourceNeeds> =
        std::sync::LazyLock::new(ResourceNeeds::new);

    /// [`decide`] with the leases as bare needs, as the 0.3 signature took
    /// them.
    fn decide_at(
        capacity: &ResourceNeeds,
        leases: &[ResourceNeeds],
        tickets: &[Waiting],
        candidate: &Waiting,
        now_ms: u64,
        policy: &Policy,
    ) -> Decision {
        let leases: Vec<LeaseView> = leases.iter().cloned().map(LeaseView::of_needs).collect();
        let ctx = OrderCtx {
            capacity,
            leases: &leases,
            waiting: tickets,
            fair: &NO_FAIR,
            now_ms,
        };
        decide(&ctx, candidate, policy)
    }

    /// [`queue_order`] of `tickets` at `now_ms`, nothing leased.
    fn order_at<'a>(tickets: &'a [Waiting], now_ms: u64, policy: &Policy) -> Vec<&'a Waiting> {
        let ctx = OrderCtx {
            capacity: &NO_CAPACITY,
            leases: &[],
            waiting: tickets,
            fair: &NO_FAIR,
            now_ms,
        };
        queue_order(&ctx, policy)
    }

    fn ahead_at<'a>(
        tickets: &'a [Waiting],
        candidate: &Waiting,
        now_ms: u64,
        policy: &Policy,
    ) -> Vec<&'a Waiting> {
        let ctx = OrderCtx {
            capacity: &NO_CAPACITY,
            leases: &[],
            waiting: tickets,
            fair: &NO_FAIR,
            now_ms,
        };
        ahead(&ctx, candidate, policy)
    }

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
        Waiting::new(id, class, needs, at)
    }

    fn rules(d: &Decision) -> Vec<String> {
        match d {
            Decision::Hold(h) => h.iter().map(|h| h.rule.clone()).collect(),
            Decision::Admit { .. } => vec!["admit".into()],
            Decision::Refuse(m) => vec![format!("refuse: {m}")],
        }
    }

    #[test]
    fn a_lone_ticket_is_admitted_when_it_fits_and_held_when_not() {
        let me = ticket("a", QueueClass::Batch, cpu(3), 0);
        assert!(matches!(
            decide_at(&cap(4, 0), &[], std::slice::from_ref(&me), &me, 0, &POLICY),
            Decision::Admit { .. }
        ));
        match decide_at(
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
            decide_at(&cap(4, 0), &[], &[], &me, 0, &POLICY),
            Decision::Refuse(m) if m.contains("cpu")
        ));
        let pool = ticket(
            "b",
            QueueClass::Batch,
            ResourceNeeds::new().with_pool("nope", 1),
            0,
        );
        assert!(matches!(
            decide_at(&cap(4, 0), &[], &[], &pool, 0, &POLICY),
            Decision::Refuse(m) if m.contains("pool nope: not configured")
        ));
    }

    #[test]
    fn pools_hold_with_their_use() {
        let mut lic = ResourceNeeds::new();
        lic.pools.insert("lic".into(), 1);
        let me = ticket("a", QueueClass::Batch, lic.clone(), 0);
        match decide_at(&cap(4, 0), &[lic], &[], &me, 0, &POLICY) {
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
        assert!(matches!(
            decide_at(&cap(4, 0), &[], &tickets, &ci, 20, &POLICY),
            Decision::Admit { .. }
        ));
        assert_eq!(
            rules(&decide_at(&cap(4, 0), &[], &tickets, &batch, 20, &POLICY)),
            [QUEUE_ORDER]
        );
        // One age step later the batch ticket ranks with CI and is older.
        let later = 300_000 + 5;
        assert!(matches!(
            decide_at(&cap(4, 0), &[], &tickets, &batch, later, &POLICY),
            Decision::Admit { .. }
        ));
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
            rules(&decide_at(&cap(4, 0), &leases, &tickets, &head, 3, &POLICY)),
            ["pool.lic"]
        );
        assert!(matches!(
            decide_at(&cap(4, 0), &leases, &tickets, &small, 3, &POLICY),
            Decision::Admit { .. }
        ));
        assert_eq!(
            rules(&decide_at(&cap(4, 0), &leases, &tickets, &big, 3, &POLICY)),
            [QUEUE_ORDER]
        );
        let no_backfill = Policy {
            backfill: BackfillMode::Off,
            ..POLICY
        };
        assert_eq!(
            rules(&decide_at(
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
        assert!(matches!(
            decide_at(&cap(4, 0), &[cpu(1)], &tickets, &big, 3, &POLICY),
            Decision::Admit { .. }
        ));
        assert_eq!(ahead_at(&tickets, &big, 3, &POLICY).len(), 1);
        // Nothing is ahead of the held ticket: it waits on its own holds
        // only, and the queue adds none (no "behind 0").
        match decide_at(&cap(4, 0), &[], &tickets, &held, 3, &POLICY) {
            Decision::Hold(h) => assert!(h.is_empty(), "{h:?}"),
            other => panic!("{other:?}"),
        }
        let mut late = ticket("l", QueueClass::Batch, cpu(1), 9);
        late.held = true;
        let tickets = [held, big, late.clone()];
        match decide_at(&cap(4, 0), &[], &tickets, &late, 9, &POLICY) {
            Decision::Hold(h) => assert_eq!(
                h.iter().map(ToString::to_string).collect::<Vec<_>>(),
                ["held by queue.order - behind 2 higher-priority node(s)"]
            ),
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
                .map(|(i, (class, needs, at, held))| {
                    Waiting::new(format!("t{i}"), class, needs, at).with_held(held)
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
            let policy = Policy { backfill: BackfillMode::from_bool(backfill), ..Policy::legacy() };
            let cap = host();
            let mut leases: Vec<ResourceNeeds> = Vec::new();
            for _round in 0..3 {
                let mut i = 0;
                while i < tickets.len() {
                    let candidate = tickets[i].clone();
                    if let Decision::Admit { .. } = decide_at(&cap, &leases, &tickets, &candidate, now, &policy) {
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
            let head = order_at(&tickets, now, &POLICY)[0].clone();
            tickets.retain(|t| t.id != head.id);
            tickets.push(head.clone());
            let mut admitted = false;
            for _ in 0..=leases.len() {
                if matches!(decide_at(&cap, &leases, &tickets, &head, now, &POLICY), Decision::Admit { .. }) {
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
            let first = &order_at(&tickets, now, &POLICY)[0].id;
            let bound = 2 * POLICY.age_step_ms;
            if now - t0 < bound {
                prop_assert_eq!(first, "i");
                let admitted = matches!(decide_at(&cap(4, 0), &[], &tickets, &inter, now, &POLICY), Decision::Admit { .. });
                prop_assert!(admitted);
            } else {
                prop_assert_eq!(first, "b");
            }
        }
    }

    /// The 0.3 order and decision, frozen as they were before SCH-FND, for
    /// [`fifo_matches_legacy_order`].
    mod legacy {
        use super::super::{capacity_hold, dims, held_queue_holds, queue_hold, sum};
        use blut_types::admission::{QueueClass, ResourceNeeds};

        #[derive(Debug, Clone)]
        pub(super) struct Ticket {
            pub(super) id: String,
            pub(super) class: QueueClass,
            pub(super) needs: ResourceNeeds,
            pub(super) enqueued_ms: u64,
            pub(super) held: bool,
        }

        #[derive(Debug, Clone, PartialEq)]
        pub(super) enum Decision {
            Admit,
            Hold(Vec<blut_types::admission::HoldReason>),
            Refuse(String),
        }

        fn order_key(t: &Ticket, now_ms: u64, age_step_ms: u64) -> (u64, u64, &str) {
            let rank = u64::from(t.class.rank());
            let steps = now_ms
                .saturating_sub(t.enqueued_ms)
                .checked_div(age_step_ms)
                .unwrap_or(0);
            (rank.saturating_sub(steps), t.enqueued_ms, &t.id)
        }

        pub(super) fn queue_order(
            tickets: &[Ticket],
            now_ms: u64,
            age_step_ms: u64,
        ) -> Vec<&Ticket> {
            let mut ordered: Vec<&Ticket> = tickets.iter().collect();
            ordered.sort_by(|a, b| {
                order_key(a, now_ms, age_step_ms).cmp(&order_key(b, now_ms, age_step_ms))
            });
            ordered
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn decide(
            capacity: &ResourceNeeds,
            leases: &[ResourceNeeds],
            tickets: &[Ticket],
            candidate: &Ticket,
            now_ms: u64,
            age_step_ms: u64,
            backfill: bool,
        ) -> Decision {
            if let Err(over) = candidate.needs.fits_within(capacity) {
                return Decision::Refuse(format!(
                    "needs {} can never fit this host ({})",
                    candidate.needs,
                    over.join("; ")
                ));
            }
            let key = order_key(candidate, now_ms, age_step_ms);
            let ahead: Vec<&Ticket> = tickets
                .iter()
                .filter(|t| t.id != candidate.id && order_key(t, now_ms, age_step_ms) < key)
                .collect();
            // S2a: a held ticket with nothing ahead has no queue hold.
            if candidate.held {
                return Decision::Hold(held_queue_holds(ahead.len()));
            }
            let blocking: Vec<&Ticket> = ahead.into_iter().filter(|t| !t.held).collect();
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
            if !backfill {
                return Decision::Hold(vec![behind]);
            }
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
    }

    fn as_legacy(t: &Waiting) -> legacy::Ticket {
        legacy::Ticket {
            id: t.id.clone(),
            class: t.class,
            needs: t.needs.clone(),
            enqueued_ms: t.enqueued_ms,
            held: t.held,
        }
    }

    /// `Admit { .. }` compared as the 0.3 `Admit`.
    fn same(now: &Decision, then: &legacy::Decision) -> bool {
        match (now, then) {
            (Decision::Admit { .. }, legacy::Decision::Admit) => true,
            (Decision::Hold(a), legacy::Decision::Hold(b)) => a == b,
            (Decision::Refuse(a), legacy::Decision::Refuse(b)) => a == b,
            _ => false,
        }
    }

    proptest! {
        /// With default metadata, no estimates and no starvation bound, the
        /// order and every decision are the 0.3 ones, backfill on or off.
        #[test]
        fn fifo_matches_legacy_order(
            tickets in arb_tickets(),
            leases in prop::collection::vec(arb_needs(), 0..4),
            backfill in any::<bool>(),
            now in 0u64..4_000_000,
        ) {
            let policy = Policy { backfill: BackfillMode::from_bool(backfill), ..Policy::legacy() };
            let cap = host();
            let frozen: Vec<legacy::Ticket> = tickets.iter().map(as_legacy).collect();
            let ours: Vec<&str> = order_at(&tickets, now, &policy).iter().map(|t| t.id.as_str()).collect();
            let theirs: Vec<&str> = legacy::queue_order(&frozen, now, policy.age_step_ms)
                .iter()
                .map(|t| t.id.as_str())
                .collect();
            prop_assert_eq!(ours, theirs);
            for (candidate, old) in tickets.iter().zip(&frozen) {
                let now_d = decide_at(&cap, &leases, &tickets, candidate, now, &policy);
                let then_d = legacy::decide(&cap, &leases, &frozen, old, now, policy.age_step_ms, backfill);
                prop_assert!(same(&now_d, &then_d), "{now_d:?} vs {then_d:?}");
            }
        }
    }

    #[test]
    fn legacy_is_the_policy_of_an_empty_queue_table() {
        let empty = crate::config::broker::pools::QueueConfig::new();
        assert_eq!(Policy::from_config(&empty).unwrap(), Policy::legacy());
    }

    #[test]
    fn an_unimplemented_objective_is_a_refusal_naming_its_package() {
        use blut_types::sched::QueuePolicyName;
        let queue =
            crate::config::broker::pools::QueueConfig::new().with_policy(QueuePolicyName::Wspt);
        let refusal = Policy::from_config(&queue).unwrap_err();
        assert!(refusal.reason.contains("S3-wspt-cp"), "{refusal}");
        let err = anyhow::Error::new(refusal).context("host admission");
        let found = err
            .chain()
            .find_map(|cause| cause.downcast_ref::<crate::broker::HostConfigRefusal>())
            .expect("a HostConfigRefusal in the chain");
        assert!(found.reason.contains("S3-wspt-cp"));
        for (name, package) in [
            (QueuePolicyName::CriticalPath, "S3-wspt-cp"),
            (QueuePolicyName::Pack, "S3-pack"),
            (QueuePolicyName::Hybrid, "S3-hybrid"),
        ] {
            let queue = crate::config::broker::pools::QueueConfig::new().with_policy(name);
            let refusal = Policy::from_config(&queue).unwrap_err();
            assert!(refusal.reason.contains(package), "{refusal}");
        }
        let easy =
            crate::config::broker::pools::QueueConfig::new().with_backfill_mode(BackfillMode::Easy);
        let refusal = Policy::from_config(&easy).unwrap_err();
        assert!(refusal.reason.contains("S3-easy"), "{refusal}");
    }

    #[test]
    fn priority_orders_tickets_within_a_band() {
        let low = ticket("a", QueueClass::Batch, cpu(1), 0);
        let high = ticket("b", QueueClass::Batch, cpu(1), 5)
            .with_meta(TicketMeta::new().with_priority(5).unwrap());
        let tickets = [low, high];
        let order: Vec<&str> = order_at(&tickets, 10, &POLICY)
            .iter()
            .map(|t| t.id.as_str())
            .collect();
        assert_eq!(order, ["b", "a"], "higher priority first");
        let ci = ticket("c", QueueClass::Ci, cpu(1), 9);
        let tickets = [tickets[1].clone(), ci];
        assert_eq!(
            order_at(&tickets, 10, &POLICY)[0].id,
            "c",
            "class before priority"
        );
    }

    #[test]
    fn admit_says_whether_it_backfilled() {
        let mut lic = cpu(1);
        lic.pools.insert("lic".into(), 1);
        let head = ticket("h", QueueClass::Interactive, lic.clone(), 0);
        let small = ticket("s", QueueClass::Batch, cpu(1), 1);
        let tickets = [head.clone(), small.clone()];
        assert_eq!(
            decide_at(&cap(4, 0), &[lic], &tickets, &small, 3, &POLICY),
            Decision::Admit { backfilled: true }
        );
        assert_eq!(
            decide_at(
                &cap(4, 0),
                &[],
                std::slice::from_ref(&small),
                &small,
                3,
                &POLICY
            ),
            Decision::Admit { backfilled: false }
        );
    }
}
