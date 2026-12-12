// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `pack` objective ("resources"; 0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): Tetris alignment. A ticket's alignment is
//!
//! ```text
//! A = Σ_d  need_d / cap_d  ×  free_d / cap_d
//! ```
//!
//! over the dimensions it needs: cpu, ram, gpu (devices) and each pool. `cap`
//! is the host's capacity (`OrderCtx::capacity`) and `free` what the live
//! leases and use outside the ledger leave of it (`OrderCtx::leases`). `A` is
//! a whole number of parts per million: each term is the exact floor of
//! `10^6 × need × free / cap²`, at most 10^6. A ticket that does not fit what
//! is free (some `need_d > free_d`, or more VRAM than the largest device
//! has) gets `A = 0`.
//!
//! Tickets run in this order: higher priority first, then every ticket that
//! fits ahead of every one that does not, then descending `A`, then the
//! `wspt` order. The key packs the four into one `u128`, most significant
//! first:
//! - 5 bits of `8 - priority`;
//! - 1 bit, set when the ticket does not fit;
//! - 41 bits of `ALIGN_MAX - A` (`A` capped at `ALIGN_MAX`, about 2.2
//!   million whole dimensions);
//! - 81 bits of the `wspt` tie-break `est × L / class weight`, as in
//!   `critical_path`: exact whenever every class weight is at most 2^19, and
//!   otherwise shifted right, so nearly equal ratios may tie but never swap.
//!
//! Ordering decides which ticket runs next, not how much work there is:
//! `pack` lowers stranded capacity and the makespan, never the total
//! resource-hours.

use blut_types::admission::ResourceNeeds;

use super::ObjectiveKey;
use super::wspt;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = true;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-pack";

/// One whole in alignment units: the term of a dimension whose need, free
/// room and capacity are equal.
pub(super) const PER_MILLION: u64 = 1_000_000;

/// Bits of the priority field: `8 - priority` is 0..=16.
const PRIORITY_BITS: u32 = 5;

/// Bits of the does-not-fit flag.
const UNFIT_BITS: u32 = 1;

/// Bits of the alignment field.
const ALIGN_BITS: u32 = 41;

/// The largest alignment the key tells apart.
const ALIGN_MAX: u64 = (1 << ALIGN_BITS) - 1;

/// Bits left for the `wspt` tie-break.
const TIE_BITS: u32 = u128::BITS - PRIORITY_BITS - UNFIT_BITS - ALIGN_BITS;

/// The tie-break of a class that weighs 0: after every other.
const TIE_NEVER: u128 = (1 << TIE_BITS) - 1;

/// The key of `t`: higher priority, then fitting, then the larger alignment,
/// then the `wspt` order; smaller runs first.
pub(super) fn key(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> ObjectiveKey {
    let priority = u128::from(wspt::from_top(t));
    let (unfit, align) = match fit(&t.needs, ctx) {
        Some(a) => (0u128, ALIGN_MAX - a.min(ALIGN_MAX)),
        None => (1u128, ALIGN_MAX),
    };
    ObjectiveKey(
        (priority << (UNFIT_BITS + ALIGN_BITS + TIE_BITS))
            | (unfit << (ALIGN_BITS + TIE_BITS))
            | (u128::from(align) << TIE_BITS)
            | tie(policy, t),
    )
}

/// The alignment `A` of `t` in parts per million: 0 when it does not fit
/// what the leases of `ctx` leave free.
#[allow(dead_code)] // read by S3-hybrid's pack term, `A / max A`
pub(super) fn alignment(t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    fit(&t.needs, ctx).unwrap_or(0)
}

/// `Some(A)` when `needs` fits what the leases of `ctx` leave free of its
/// capacity, else `None`.
fn fit(needs: &ResourceNeeds, ctx: &OrderCtx<'_>) -> Option<u64> {
    if needs.gpu.count > 0 && needs.gpu.min_vram_mib > ctx.capacity.gpu.min_vram_mib {
        return None;
    }
    let cpu = term(u64::from(needs.cpu_millis), ctx, |n| {
        u64::from(n.cpu_millis)
    })?;
    let ram = term(needs.ram_bytes, ctx, |n| n.ram_bytes)?;
    let gpu = term(u64::from(needs.gpu.count), ctx, |n| u64::from(n.gpu.count))?;
    let mut a = cpu.saturating_add(ram).saturating_add(gpu);
    for (name, &slots) in &needs.pools {
        let held = |n: &ResourceNeeds| u64::from(n.pools.get(name).copied().unwrap_or(0));
        a = a.saturating_add(term(u64::from(slots), ctx, held)?);
    }
    Some(a)
}

/// One dimension's term, `need × free / cap²` in parts per million, with
/// `get` reading that dimension: `Some(0)` when nothing is needed, `None`
/// when the need exceeds what is free.
fn term(need: u64, ctx: &OrderCtx<'_>, get: impl Fn(&ResourceNeeds) -> u64) -> Option<u64> {
    if need == 0 {
        return Some(0);
    }
    let cap = get(ctx.capacity);
    let used = ctx
        .leases
        .iter()
        .fold(0u64, |acc, l| acc.saturating_add(get(&l.needs)));
    let free = cap.saturating_sub(used);
    (need <= free).then(|| per_million(need, free, cap))
}

/// `⌊10^6 × need × free / cap²⌋`, exactly, for `need ≤ cap` and
/// `free ≤ cap` (0 when `cap` is 0). With `10^6 × need = q₁ × cap + r₁` and
/// `r₁ × free = q₂ × cap + r₂`, the numerator is `(q₁ × free + q₂) × cap +
/// r₂` with `r₂ < cap`, so the result is `⌊(q₁ × free + q₂) / cap⌋`. Every
/// step fits a `u128`: `10^6 × need < 2^84` and `r₁ × free < 2^128`.
fn per_million(need: u64, free: u64, cap: u64) -> u64 {
    if cap == 0 {
        return 0;
    }
    let (free, cap) = (u128::from(free), u128::from(cap));
    let scaled = u128::from(PER_MILLION) * u128::from(need);
    let (q1, r1) = (scaled / cap, scaled % cap);
    let q2 = r1 * free / cap;
    u64::try_from((q1 * free + q2) / cap).unwrap_or(u64::MAX)
}

/// The `wspt` tie-break of `t`, below `2^TIE_BITS`.
fn tie(policy: &Policy, t: &Waiting) -> u128 {
    match wspt::scaled_time(policy, t) {
        None => TIE_NEVER,
        Some(time) => {
            let excess = wspt::scaled_time_bits(policy).saturating_sub(TIE_BITS);
            (time >> excess).min(TIE_NEVER - 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use blut_types::admission::{QueueClass, ResourceNeeds};
    use blut_types::queue::Estimate;
    use blut_types::sched::{BackfillMode, QueuePolicyName, TicketMeta};
    use proptest::prelude::*;

    use super::super::wspt::sim::{self, Job};
    use super::*;
    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy::{self, Decision, LeaseView, class_index};

    static NO_FAIR: std::sync::LazyLock<FairUsage> = std::sync::LazyLock::new(FairUsage::default);

    const GIB: u64 = 1 << 30;

    fn policy() -> Policy {
        Policy {
            objective: QueuePolicyName::Pack,
            ..Policy::legacy()
        }
    }

    fn fifo() -> Policy {
        Policy::legacy()
    }

    /// `cores` whole cores and `gib` GiB of RAM.
    fn shape(cores: u32, gib: u64) -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(cores * 1000)
            .with_ram_bytes(gib * GIB)
    }

    /// 8 cores and 32 GiB, no GPU.
    fn host() -> ResourceNeeds {
        shape(8, 32)
    }

    /// A batch ticket at priority 0 filed at `enqueued_ms`.
    fn ticket(id: &str, needs: ResourceNeeds, enqueued_ms: u64) -> Waiting {
        Waiting::new(id, QueueClass::Batch, needs, enqueued_ms)
    }

    fn with_priority(t: Waiting, priority: i8) -> Waiting {
        t.with_meta(TicketMeta::new().with_priority(priority).unwrap())
    }

    fn with_est(t: Waiting, ms: u64) -> Waiting {
        t.with_estimate(Some(Estimate::known(3, ms, ms, None)))
    }

    fn views(leases: &[ResourceNeeds]) -> Vec<LeaseView> {
        leases.iter().cloned().map(LeaseView::of_needs).collect()
    }

    fn ctx<'a>(
        capacity: &'a ResourceNeeds,
        leases: &'a [LeaseView],
        waiting: &'a [Waiting],
    ) -> OrderCtx<'a> {
        OrderCtx {
            capacity,
            leases,
            waiting,
            fair: &NO_FAIR,
            now_ms: 10,
        }
    }

    /// The ids of `waiting` in queue order under `policy`.
    fn order(
        policy: &Policy,
        capacity: &ResourceNeeds,
        leases: &[ResourceNeeds],
        waiting: &[Waiting],
    ) -> Vec<String> {
        let leases = views(leases);
        queue_policy::queue_order(&ctx(capacity, &leases, waiting), policy)
            .iter()
            .map(|t| t.id.clone())
            .collect()
    }

    fn align(capacity: &ResourceNeeds, leases: &[ResourceNeeds], t: &Waiting) -> u64 {
        let leases = views(leases);
        alignment(t, &ctx(capacity, &leases, std::slice::from_ref(t)))
    }

    fn decide(
        policy: &Policy,
        capacity: &ResourceNeeds,
        leases: &[ResourceNeeds],
        waiting: &[Waiting],
        candidate: &Waiting,
    ) -> Decision {
        let leases = views(leases);
        queue_policy::decide(&ctx(capacity, &leases, waiting), candidate, policy)
    }

    #[test]
    fn pack_is_accepted_at_config_load() {
        let queue =
            crate::config::broker::pools::QueueConfig::new().with_policy(QueuePolicyName::Pack);
        let policy = Policy::from_config(&queue).expect("implemented");
        assert_eq!(policy.objective, QueuePolicyName::Pack);
        assert!(super::super::implemented(QueuePolicyName::Pack));
        assert_eq!(super::super::package(QueuePolicyName::Pack), PACKAGE);
    }

    #[test]
    fn alignment_is_need_times_free_over_capacity_squared_per_dimension() {
        // 6 of 8 cores and 2 of 32 GiB leased: 2 cores and 30 GiB free.
        let leases = [shape(6, 2)];
        // (2/8)(2/8) + (2/32)(30/32) = 0.0625 + 0.05859375, floored per term.
        let cpu_heavy = ticket("c", shape(2, 2), 0);
        assert_eq!(align(&host(), &leases, &cpu_heavy), 62_500 + 58_593);
        // (1/8)(2/8) + (24/32)(30/32) = 0.03125 + 0.703125.
        let ram_heavy = ticket("r", shape(1, 24), 0);
        assert_eq!(align(&host(), &leases, &ram_heavy), 31_250 + 703_125);
        // A whole free GPU is 10^6; one of two pool slots with one held is
        // (1/2)(1/2).
        let gpu_host = host().with_gpu(1, 24_000).with_pool("lic", 2);
        let gpu = ticket("g", ResourceNeeds::new().with_gpu(1, 16_000), 0);
        assert_eq!(align(&gpu_host, &[], &gpu), PER_MILLION);
        let lic = ticket("l", ResourceNeeds::new().with_pool("lic", 1), 0);
        let held = ResourceNeeds::new().with_pool("lic", 1);
        assert_eq!(align(&gpu_host, &[held], &lic), 250_000);
        // Needing nothing aligns with nothing.
        let none = ticket("z", ResourceNeeds::new(), 0);
        assert_eq!(align(&host(), &[], &none), 0);
    }

    #[test]
    fn with_a_cpu_heavy_lease_a_ram_heavy_ticket_goes_first() {
        // Filed first: a cpu-heavy ticket; then a ram-heavy one.
        let waiting = [ticket("c", shape(2, 2), 0), ticket("r", shape(1, 24), 1)];
        let leases = [shape(6, 2)];
        assert_eq!(order(&fifo(), &host(), &leases, &waiting), ["c", "r"]);
        assert_eq!(order(&policy(), &host(), &leases, &waiting), ["r", "c"]);
        // Both fit, and with backfill off only the first in order starts.
        let off = Policy {
            backfill: BackfillMode::Off,
            ..policy()
        };
        assert_eq!(
            decide(&off, &host(), &leases, &waiting, &waiting[1]),
            Decision::Admit { backfilled: false }
        );
        assert_eq!(
            decide(&off, &host(), &leases, &waiting, &waiting[0]),
            Decision::Hold(vec![queue_policy::queue_hold(1)])
        );
        let fifo_off = Policy {
            backfill: BackfillMode::Off,
            ..fifo()
        };
        assert_eq!(
            decide(&fifo_off, &host(), &leases, &waiting, &waiting[1]),
            Decision::Hold(vec![queue_policy::queue_hold(1)])
        );
    }

    #[test]
    fn the_running_lease_decides_which_shape_goes_first() {
        // Both tickets fit beside either lease.
        let waiting = [ticket("c", shape(3, 2), 0), ticket("r", shape(1, 12), 1)];
        // cpu-heavy lease: 4 cores and 30 GiB free.
        assert_eq!(
            order(&policy(), &host(), &[shape(4, 2)], &waiting),
            ["r", "c"]
        );
        // ram-heavy lease: 7 cores and 14 GiB free.
        assert_eq!(
            order(&policy(), &host(), &[shape(1, 18)], &waiting),
            ["c", "r"]
        );
        // On an idle host the larger share of the host goes first.
        assert_eq!(order(&policy(), &host(), &[], &waiting), ["r", "c"]);
    }

    #[test]
    fn a_ticket_that_does_not_fit_sorts_after_one_that_does() {
        let leases = [shape(6, 2)];
        let big = ticket("big", shape(4, 1), 0);
        let small = ticket("small", shape(1, 1), 1);
        assert_eq!(align(&host(), &leases, &big), 0, "no fit, no alignment");
        let waiting = [big.clone(), small];
        assert_eq!(
            order(&policy(), &host(), &leases, &waiting),
            ["small", "big"]
        );
        assert_eq!(order(&fifo(), &host(), &leases, &waiting), ["big", "small"]);
        // A fitting ticket whose alignment floors to 0 (one byte of a
        // terabyte), or that needs nothing, still goes first.
        let huge = shape(8, 1024);
        let byte = ticket("byte", ResourceNeeds::new().with_ram_bytes(1), 2);
        let nothing = ticket("nothing", ResourceNeeds::new(), 3);
        assert_eq!(align(&huge, &leases, &byte), 0);
        let waiting = [big, byte, nothing];
        assert_eq!(
            order(&policy(), &huge, &leases, &waiting),
            ["byte", "nothing", "big"]
        );
        // Beyond the host's capacity, more VRAM than any device has, or a
        // pool the host does not have: never fits.
        let gpu_host = host().with_gpu(1, 8_000);
        let vram = ticket("vram", ResourceNeeds::new().with_gpu(1, 16_000), 0);
        let wide = ticket("wide", shape(16, 1), 0);
        let pool = ticket("pool", ResourceNeeds::new().with_pool("lic", 1), 0);
        let fits = ticket("fits", shape(1, 1), 9);
        let waiting = [vram, wide, pool, fits];
        let ids = order(&policy(), &gpu_host, &[], &waiting);
        assert_eq!(ids[0], "fits", "{ids:?}");
        for t in &waiting[..3] {
            assert_eq!(align(&gpu_host, &[], t), 0, "{}", t.id);
        }
    }

    #[test]
    fn priority_is_compared_before_fit_and_alignment() {
        // 2 cores and 30 GiB free.
        let leases = [shape(6, 2)];
        let aligned = ticket("aligned", shape(1, 24), 0);
        let unfit = with_priority(ticket("unfit", shape(4, 1), 1), 1);
        let low = with_priority(ticket("low", shape(2, 30), 2), -1);
        assert!(align(&host(), &leases, &low) > align(&host(), &leases, &aligned));
        let waiting = [aligned, unfit, low];
        assert_eq!(
            order(&policy(), &host(), &leases, &waiting),
            ["unfit", "aligned", "low"]
        );
    }

    #[test]
    fn equal_alignment_falls_to_wspt_then_arrival() {
        let long = with_est(ticket("long", shape(2, 4), 0), 60_000);
        let short = with_est(ticket("short", shape(2, 4), 1), 1_000);
        let same = with_est(ticket("same", shape(2, 4), 2), 1_000);
        let waiting = [long, short, same];
        assert_eq!(
            order(&policy(), &host(), &[], &waiting),
            ["short", "same", "long"]
        );
    }

    // ── Exactness and overflow ─────────────────────────────────────────────

    /// `a × b` as the (high, low) halves of 256 bits.
    fn wide_mul(a: u128, b: u128) -> (u128, u128) {
        let mask = u128::from(u64::MAX);
        let (a1, a0) = (a >> 64, a & mask);
        let (b1, b0) = (b >> 64, b & mask);
        let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
        let mid = (p00 >> 64) + (p01 & mask) + (p10 & mask);
        let low = (p00 & mask) | (mid << 64);
        let high = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        (high, low)
    }

    /// Whether `term` is `⌊10^6 × need × free / cap²⌋`, checked in 256 bits:
    /// `term × cap² ≤ 10^6 × need × free < (term + 1) × cap²`.
    fn is_exact_floor(term: u64, need: u64, free: u64, cap: u64) -> bool {
        let numerator = wide_mul(u128::from(PER_MILLION) * u128::from(need), u128::from(free));
        let square = u128::from(cap) * u128::from(cap);
        wide_mul(u128::from(term), square) <= numerator
            && numerator < wide_mul(u128::from(term) + 1, square)
    }

    /// The reference alignment: each dimension in u128 with nothing
    /// saturating, for amounts below 2^42.
    fn reference_fit(
        needs: &ResourceNeeds,
        capacity: &ResourceNeeds,
        leases: &[ResourceNeeds],
    ) -> Option<u64> {
        if needs.gpu.count > 0 && needs.gpu.min_vram_mib > capacity.gpu.min_vram_mib {
            return None;
        }
        let cpu = |n: &ResourceNeeds| u128::from(n.cpu_millis);
        let ram = |n: &ResourceNeeds| u128::from(n.ram_bytes);
        let gpu = |n: &ResourceNeeds| u128::from(n.gpu.count);
        let mut dims: Vec<(u128, u128, u128)> = Vec::new();
        for get in [&cpu as &dyn Fn(&ResourceNeeds) -> u128, &ram, &gpu] {
            dims.push((get(needs), get(capacity), leases.iter().map(get).sum()));
        }
        for (name, &slots) in &needs.pools {
            let get = |n: &ResourceNeeds| u128::from(n.pools.get(name).copied().unwrap_or(0));
            dims.push((
                u128::from(slots),
                get(capacity),
                leases.iter().map(get).sum(),
            ));
        }
        let mut a = 0u128;
        for (need, cap, used) in dims {
            if need == 0 {
                continue;
            }
            let free = cap.saturating_sub(used);
            if need > free {
                return None;
            }
            a += 1_000_000 * need * free / (cap * cap);
        }
        Some(u64::try_from(a).unwrap())
    }

    /// The reference order: higher priority, then fitting, then the larger
    /// alignment, then `est_a × w_b` against `est_b × w_a` (a weight of 0
    /// last).
    fn reference(
        policy: &Policy,
        capacity: &ResourceNeeds,
        leases: &[ResourceNeeds],
        a: &Waiting,
        b: &Waiting,
    ) -> Ordering {
        let weight = |t: &Waiting| -> u128 {
            let shift = u32::try_from(i32::from(t.meta.priority) + 8).unwrap();
            u128::from(policy.class_weights[class_index(t.class)]) << shift
        };
        let est = |t: &Waiting| u128::from(wspt::est_ms(policy, t));
        let (wa, wb) = (weight(a), weight(b));
        let by_wspt = match (wa, wb) {
            (0, 0) => Ordering::Equal,
            (0, _) => Ordering::Greater,
            (_, 0) => Ordering::Less,
            _ => (est(a) * wb).cmp(&(est(b) * wa)),
        };
        let fa = reference_fit(&a.needs, capacity, leases);
        let fb = reference_fit(&b.needs, capacity, leases);
        b.meta
            .priority
            .cmp(&a.meta.priority)
            .then(fa.is_none().cmp(&fb.is_none()))
            .then(fb.unwrap_or(0).cmp(&fa.unwrap_or(0)))
            .then(by_wspt)
    }

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
        ]
    }

    /// A host of 1 to 64 cores, up to 1 TiB, 0 to 4 GPUs, and pools `a`
    /// and `b` of 0 to 4 slots.
    fn arb_capacity() -> impl Strategy<Value = ResourceNeeds> {
        (
            1u32..=64,
            0u64..=1 << 40,
            0u32..=4,
            1u64..=80_000,
            0u32..=4,
            0u32..=4,
        )
            .prop_map(|(cores, ram, gpus, vram, a, b)| {
                ResourceNeeds::new()
                    .with_cpu_millis(cores * 1000)
                    .with_ram_bytes(ram)
                    .with_gpu(gpus, vram)
                    .with_pool("a", a)
                    .with_pool("b", b)
            })
    }

    /// An amount against a capacity of `max`: often 0, mostly at most half
    /// of it, sometimes beyond it.
    fn arb_amount(max: u64) -> impl Strategy<Value = u64> {
        prop_oneof![
            3 => Just(0u64),
            6 => 0..=max / 2,
            1 => 0..=max.saturating_add(max / 4).saturating_add(1),
        ]
    }

    /// Needs drawn against `cap`, a few naming a pool `c` no host has.
    fn arb_needs_on(cap: &ResourceNeeds) -> impl Strategy<Value = ResourceNeeds> + use<> {
        let pool = |name: &str| u64::from(cap.pools.get(name).copied().unwrap_or(0));
        let narrow = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
        (
            arb_amount(u64::from(cap.cpu_millis)),
            arb_amount(cap.ram_bytes),
            arb_amount(u64::from(cap.gpu.count)),
            arb_amount(cap.gpu.min_vram_mib),
            arb_amount(pool("a")),
            arb_amount(pool("b")),
            prop_oneof![9 => Just(0u64), 1 => 1u64..=2],
        )
            .prop_map(move |(cpu, ram, gpus, vram, a, b, c)| {
                let mut needs = ResourceNeeds::new()
                    .with_cpu_millis(narrow(cpu))
                    .with_ram_bytes(ram)
                    .with_gpu(narrow(gpus), vram);
                for (name, slots) in [("a", a), ("b", b), ("c", c)] {
                    if slots > 0 {
                        needs = needs.with_pool(name, narrow(slots));
                    }
                }
                needs
            })
    }

    /// A host, up to 3 leases on it and up to 10 tickets waiting for it,
    /// with distinct ids and priorities -1..=1, so that many pairs of
    /// fitting tickets tie on priority and differ in alignment.
    fn arb_case() -> impl Strategy<Value = (ResourceNeeds, Vec<ResourceNeeds>, Vec<Waiting>)> {
        arb_capacity().prop_flat_map(|cap| {
            let leases = prop::collection::vec(arb_needs_on(&cap), 0..=3);
            let waiting = prop::collection::vec(
                (
                    arb_class(),
                    arb_needs_on(&cap),
                    -1i8..=1,
                    prop::option::of(0u64..=5_000),
                    0u64..=1_000,
                ),
                1..=10,
            )
            .prop_map(|specs| {
                specs
                    .into_iter()
                    .enumerate()
                    .map(|(i, (class, needs, p, est, at))| {
                        Waiting::new(format!("t{i}"), class, needs, at)
                            .with_meta(TicketMeta::new().with_priority(p).unwrap())
                            .with_estimate(est.map(|ms| Estimate::known(3, ms, ms, None)))
                    })
                    .collect::<Vec<_>>()
            });
            (Just(cap), leases, waiting)
        })
    }

    #[test]
    fn extreme_capacities_neither_overflow_nor_exceed_a_million_per_dimension() {
        let max = ResourceNeeds::new()
            .with_cpu_millis(u32::MAX)
            .with_ram_bytes(u64::MAX)
            .with_gpu(u32::MAX, u64::MAX)
            .with_pool("a", u32::MAX);
        // Everything free: each dimension is exactly a million.
        let all = ticket("all", max.clone(), 0);
        assert_eq!(align(&max, &[], &all), 4 * PER_MILLION);
        // Leases summing past u64::MAX leave nothing free.
        let leases = [max.clone(), max.clone(), max.clone()];
        let one = ticket("one", shape(1, 1), 0);
        assert_eq!(align(&max, &leases, &one), 0);
        assert_eq!(align(&max, &leases, &all), 0);
        // Half of everything needed, with half of it free.
        let half = ResourceNeeds::new()
            .with_cpu_millis(u32::MAX / 2)
            .with_ram_bytes(u64::MAX / 2)
            .with_gpu(u32::MAX / 2, 0)
            .with_pool("a", u32::MAX / 2);
        let t = ticket("half", half.clone(), 0);
        let a = align(&max, std::slice::from_ref(&half), &t);
        assert!((4 * 249_999..=4 * 250_000).contains(&a), "{a}");
        for (need, free, cap) in [
            (u64::MAX, u64::MAX, u64::MAX),
            (1, u64::MAX, u64::MAX),
            (u64::MAX - 1, u64::MAX - 1, u64::MAX),
            (1, 1, u64::MAX),
            (u64::MAX / 3, u64::MAX / 7, u64::MAX / 2),
        ] {
            let term = per_million(need, free, cap);
            assert!(term <= PER_MILLION);
            assert!(
                is_exact_floor(term, need, free, cap),
                "{need} {free} {cap}: {term}"
            );
        }
        assert_eq!(per_million(u64::MAX, u64::MAX, u64::MAX), PER_MILLION);
        // The key of a ticket at the bottom of every field still fits.
        let mut wide = policy();
        wide.class_weights = [u32::MAX, u32::MAX - 1, u32::MAX - 2];
        let last = with_est(with_priority(ticket("last", shape(16, 1), 0), -8), u64::MAX);
        let capacity = host();
        let k = key(
            &wide,
            &last,
            &ctx(&capacity, &[], std::slice::from_ref(&last)),
        );
        assert!(k < ObjectiveKey(u128::MAX));
    }

    proptest! {
        /// Each term is the exact floor of `10^6 × need × free / cap²`, for
        /// any 64-bit amounts.
        #[test]
        fn per_million_is_the_exact_floor(
            cap in prop_oneof![1u64..=1_000, any::<u64>().prop_map(|c| c.max(1))],
            need_pick in any::<u64>(),
            free_pick in any::<u64>(),
        ) {
            let need = need_pick % cap + 1;
            let free = free_pick % cap + 1;
            let term = per_million(need, free, cap);
            prop_assert!(term <= PER_MILLION);
            prop_assert!(is_exact_floor(term, need, free, cap), "{need} {free} {cap}: {term}");
        }

        /// Any capacities, leases and needs at all: no arithmetic overflows
        /// (tests build with overflow checks), and the alignment is at most a
        /// million per dimension.
        #[test]
        fn no_overflow_at_any_capacity(
            cap in (any::<u32>(), any::<u64>(), any::<u32>(), any::<u64>(), any::<u32>()),
            leases in prop::collection::vec(
                (any::<u32>(), any::<u64>(), any::<u32>(), any::<u32>()),
                0..=4,
            ),
            needs in (any::<u32>(), any::<u64>(), any::<u32>(), any::<u64>(), any::<u32>()),
            priority in -8i8..=8,
            weights in prop::array::uniform3(any::<u32>()),
            est in any::<u64>(),
        ) {
            let capacity = ResourceNeeds::new()
                .with_cpu_millis(cap.0)
                .with_ram_bytes(cap.1)
                .with_gpu(cap.2, cap.3)
                .with_pool("a", cap.4);
            let leases: Vec<ResourceNeeds> = leases
                .iter()
                .map(|&(cpu, ram, gpu, a)| {
                    ResourceNeeds::new()
                        .with_cpu_millis(cpu)
                        .with_ram_bytes(ram)
                        .with_gpu(gpu, 0)
                        .with_pool("a", a)
                })
                .collect();
            let needs = ResourceNeeds::new()
                .with_cpu_millis(needs.0)
                .with_ram_bytes(needs.1)
                .with_gpu(needs.2, needs.3)
                .with_pool("a", needs.4);
            let t = with_est(with_priority(ticket("t", needs, 0), priority), est);
            let policy = Policy { class_weights: weights, ..policy() };
            let views = views(&leases);
            let ctx = ctx(&capacity, &views, std::slice::from_ref(&t));
            prop_assert!(alignment(&t, &ctx) <= 4 * PER_MILLION);
            prop_assert!(key(&policy, &t, &ctx) < ObjectiveKey(u128::MAX));
        }

        /// Two keys compare exactly as the reference order: priority, fit,
        /// alignment (recomputed in u128, nothing saturating), then wspt.
        #[test]
        fn keys_compare_as_the_reference(
            (capacity, leases, waiting) in arb_case(),
            weights in prop::array::uniform3(prop_oneof![Just(0u32), 1u32..=16]),
        ) {
            let policy = Policy { class_weights: weights, ..policy() };
            let views = views(&leases);
            let ctx = ctx(&capacity, &views, &waiting);
            for a in &waiting {
                prop_assert_eq!(
                    fit(&a.needs, &ctx),
                    reference_fit(&a.needs, &capacity, &leases),
                    "{:?}", a.needs
                );
                for b in &waiting {
                    let got = key(&policy, a, &ctx).cmp(&key(&policy, b, &ctx));
                    let want = reference(&policy, &capacity, &leases, a, b);
                    prop_assert_eq!(got, want, "{} vs {}", a.id, b.id);
                }
            }
        }

        /// The queue order depends neither on the order the tickets are read
        /// in nor on the order of the leases.
        #[test]
        fn queue_order_is_permutation_deterministic(
            (capacity, leases, shuffled_leases, waiting, shuffled) in arb_case()
                .prop_flat_map(|(cap, leases, waiting)| {
                    (
                        Just(cap),
                        Just(leases.clone()),
                        Just(leases).prop_shuffle(),
                        Just(waiting.clone()),
                        Just(waiting).prop_shuffle(),
                    )
                }),
        ) {
            prop_assert_eq!(
                order(&policy(), &capacity, &leases, &waiting),
                order(&policy(), &capacity, &shuffled_leases, &shuffled)
            );
        }
    }

    // ── Schedules ──────────────────────────────────────────────────────────

    fn arb_backfill() -> impl Strategy<Value = BackfillMode> {
        prop_oneof![Just(BackfillMode::Off), Just(BackfillMode::Conservative)]
    }

    /// 4 cores, 16 GiB, 2 GPUs and one `lic` slot.
    fn sim_host() -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(4000)
            .with_ram_bytes(16 * GIB)
            .with_gpu(2, u64::MAX)
            .with_pool("lic", 1)
    }

    /// Needs that fit [`sim_host`] on their own, cpu-heavy and ram-heavy
    /// shapes among them.
    fn arb_sim_needs() -> impl Strategy<Value = ResourceNeeds> {
        (1u32..=8, 0u64..=16, 0u32..=2, 0u32..=1).prop_map(|(cpu, ram, gpu, lic)| {
            let needs = ResourceNeeds::new()
                .with_cpu_millis(cpu * 500)
                .with_ram_bytes(ram * GIB)
                .with_gpu(gpu, 0);
            if lic > 0 {
                needs.with_pool("lic", lic)
            } else {
                needs
            }
        })
    }

    /// Up to 9 jobs of random shape, priority and release, each with
    /// predecessors among the jobs before it.
    fn arb_jobs() -> impl Strategy<Value = Vec<Job>> {
        prop::collection::vec(
            (
                arb_class(),
                arb_sim_needs(),
                -8i8..=8,
                1u64..=500,
                0u64..=600,
                prop::collection::vec(any::<prop::sample::Index>(), 0..=2),
            ),
            1..=9,
        )
        .prop_map(|specs| {
            specs
                .into_iter()
                .enumerate()
                .map(|(i, (class, needs, p, d, r, picks))| {
                    let mut preds: Vec<usize> = if i == 0 {
                        Vec::new()
                    } else {
                        picks.iter().map(|x| x.index(i)).collect()
                    };
                    preds.sort_unstable();
                    preds.dedup();
                    Job::new(d)
                        .class(class)
                        .needs(needs)
                        .priority(p)
                        .release(r)
                        .after(preds)
                })
                .collect()
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        /// Starting what `decide` admits, at every arrival and finish, never
        /// puts more in use than the capacity and runs every job (the
        /// simulator asserts both), with backfill off and conservative.
        #[test]
        fn never_over_commits(backfill in arb_backfill(), jobs in arb_jobs()) {
            let policy = Policy { backfill, ..policy() };
            let runs = sim::run(&policy, &sim_host(), &jobs, false);
            for (job, run) in jobs.iter().zip(&runs) {
                for &p in &job.preds {
                    prop_assert!(runs[p].end_ms <= run.start_ms);
                }
                prop_assert!(run.start_ms >= job.release_ms);
            }
        }

        /// A whole schedule is the same whichever order each decision reads
        /// the waiting tickets in.
        #[test]
        fn schedules_are_permutation_deterministic(
            backfill in arb_backfill(),
            jobs in arb_jobs(),
        ) {
            let policy = Policy { backfill, ..policy() };
            prop_assert_eq!(
                sim::run(&policy, &sim_host(), &jobs, false),
                sim::run(&policy, &sim_host(), &jobs, true)
            );
        }
    }

    /// The case the doc gives: on 4 cores and 16 GiB a 3-core lease runs
    /// for 100 ms; at 1 ms a cpu-heavy ticket (2 cores, 100 ms) and then a
    /// ram-heavy one (1 core, 12 GiB, 150 ms) are filed. fifo holds the
    /// ram-heavy one behind the cpu-heavy one, which does not fit, so both
    /// start at 100; pack starts the ram-heavy one at 1, beside the lease.
    #[test]
    fn complementary_shapes_shorten_the_makespan_not_the_work() {
        let host = shape(4, 16);
        let jobs = [
            Job::new(100).needs(shape(3, 2)),
            Job::new(100).needs(shape(2, 2)).release(1),
            Job::new(150).needs(shape(1, 12)).release(1),
        ];
        let work = |runs: &[sim::Run]| -> u64 { runs.iter().map(|r| r.end_ms - r.start_ms).sum() };
        for backfill in [BackfillMode::Off, BackfillMode::Conservative] {
            let fifo_runs = sim::run(&Policy { backfill, ..fifo() }, &host, &jobs, false);
            assert_eq!(fifo_runs[2].start_ms, 100, "{backfill:?}");
            assert_eq!(sim::makespan(&fifo_runs), 250, "{backfill:?}");
            let pack_runs = sim::run(
                &Policy {
                    backfill,
                    ..policy()
                },
                &host,
                &jobs,
                false,
            );
            assert_eq!(pack_runs[2].start_ms, 1, "{backfill:?}");
            assert_eq!(sim::makespan(&pack_runs), 200, "{backfill:?}");
            assert_eq!(work(&fifo_runs), work(&pack_runs), "{backfill:?}");
        }
    }

    /// The cost the doc names: a ticket that needs the whole host does not
    /// fit while anything runs, so every smaller ticket that fits goes ahead
    /// of it. Without `[queue.max_wait]` it waits out the stream; with one it
    /// starts within `max_wait` and one stream run.
    #[test]
    fn a_wide_ticket_waits_behind_tickets_that_fit_until_max_wait() {
        let host = shape(4, 16);
        let mut jobs = vec![
            Job::new(100).needs(shape(2, 1)),
            Job::new(10).needs(shape(4, 1)).release(1),
        ];
        jobs.extend((0..20u64).map(|i| Job::new(50).needs(shape(1, 1)).release(2 + 25 * i)));
        let stream_end = 2 + 25 * 19 + 50;
        let fifo_runs = sim::run(&fifo(), &host, &jobs, false);
        assert_eq!(
            fifo_runs[1].start_ms, 100,
            "fifo reserves for the wide ticket"
        );
        // Two stream tickets run at every moment after the lease ends, so the
        // wide one fits only once the stream is over.
        let starved = sim::run(&policy(), &host, &jobs, false);
        assert_eq!(starved[1].start_ms, stream_end, "pack lets the stream pass");
        // It starves from 201 ms; the first decision after that (202 ms)
        // puts it first and reserves for it, and it starts when the one
        // stream ticket still running ends (227 ms).
        let mut bounded = Policy {
            age_step_ms: 0,
            ..policy()
        };
        bounded.max_wait_ms = [Some(200); 3];
        let runs = sim::run(&bounded, &host, &jobs, false);
        assert_eq!(runs[1].start_ms, 227, "max_wait puts it first");
        assert!(
            runs[1].start_ms <= 1 + 200 + 50,
            "within max_wait and one stream run"
        );
    }
}
