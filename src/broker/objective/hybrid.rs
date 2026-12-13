// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `hybrid` objective (0.4 scheduling track, docs/HOST_SCHEDULING.md): a
//! weighted score over five terms, with the weights of `[queue.hybrid]`.
//!
//! ```text
//! S = w_time·time + w_dependency·dependency + w_pack·pack + w_age·age + w_fair·fair
//! ```
//!
//! Each term is a whole number in `0..=TERM_MAX` (10^6 is "one"), measured
//! against the tickets waiting with it (`OrderCtx::waiting`, plus the ticket
//! itself when the context lacks it):
//! - **time** = `min(est/w) / (est/w)`. `est/w` is wspt's exact ratio
//!   (`wspt::key`), whose weight includes the class weight and the priority.
//!   The ticket with the smallest ratio scores one. A class that weighs 0
//!   scores 0, and an estimate of 0 scores one.
//! - **dependency** = `cp / max cp`, with `cp` as `critical_path` reads it
//!   (`cp_ms`, else the ticket's own estimate).
//! - **pack** = `A / max A`, with `A` the Tetris alignment of `pack`
//!   (`pack::alignment`; 0 for a ticket that does not fit what is free).
//! - **age** = `min(1, waited / max_wait)`, with the `[queue.max_wait]` of
//!   the ticket's class. A class without one divides by the longest wait
//!   among the waiting tickets.
//! - **fair** = `1 − rank / max rank`, with the fair-share rank of
//!   `fair_share::rank` (the project's decayed use in the class per weight,
//!   from `FairUsage`). Without fair share every rank is 0 and the term is
//!   one for everyone.
//!
//! Each ratio is the exact floor of `10^6 × n / d` ([`fraction`]). A higher
//! score runs first. Equal scores fall to the higher priority, then to
//! arrival and id, which follow every objective in the order key. With every
//! weight 0 the score is 0 for everyone, so the order is `fifo`'s.
//!
//! The key packs `SCORE_MAX − S` above 5 bits of `8 − priority`. With
//! weights up to `u32::MAX`, `S < 2^55`, so the key never overflows.
//!
//! Every term reads the whole waiting set, so one key costs `O(n)` and a
//! queue order `O(n²)`, with `n` the tickets waiting on one host.

use super::ObjectiveKey;
use super::{critical_path, pack, wspt};
use crate::broker::fair_share;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = true;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-hybrid";

/// One whole term.
pub(super) const TERM_MAX: u64 = 1_000_000;

/// The number of terms, in the order of `HybridWeights::as_array`.
const TERMS: usize = 5;

/// The largest score: every weight `u32::MAX`, every term one. Below 2^55.
const SCORE_MAX: u64 = TERMS as u64 * u32::MAX as u64 * TERM_MAX;

/// Bits of the priority field: `8 - priority` is 0..=16.
const PRIORITY_BITS: u32 = 5;

/// The key of `t`: the higher score, then the higher priority; smaller runs
/// first.
pub(super) fn key(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> ObjectiveKey {
    let rest = u128::from(SCORE_MAX - score(policy, t, ctx));
    ObjectiveKey((rest << PRIORITY_BITS) | u128::from(wspt::from_top(t)))
}

/// The score `S` of `t`: each term times its weight, summed. A term whose
/// weight is 0 is not computed.
pub(super) fn score(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    policy
        .hybrid
        .iter()
        .enumerate()
        .filter(|&(_, &w)| w > 0)
        .map(|(i, &w)| u64::from(w) * term(i, policy, t, ctx))
        .sum()
}

/// The five terms of `t` (time, dependency, pack, age, fair), each in
/// `0..=TERM_MAX`.
#[cfg(test)]
fn terms(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> [u64; TERMS] {
    std::array::from_fn(|i| term(i, policy, t, ctx))
}

/// Term `i` of `t`, in `0..=TERM_MAX`.
fn term(i: usize, policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    match i {
        0 => time(policy, t, ctx),
        1 => share_of_max(t, ctx, |w| u128::from(critical_path::cp_ms(policy, w))),
        2 => share_of_max(t, ctx, |w| u128::from(pack::alignment(w, ctx))),
        3 => age(policy, t, ctx),
        _ => fair(policy, t, ctx),
    }
}

/// The tickets a term is measured against: the waiting tickets, and `t`
/// itself when the context lacks it.
fn population<'a>(t: &'a Waiting, ctx: &OrderCtx<'a>) -> impl Iterator<Item = &'a Waiting> {
    let waiting: &'a [Waiting] = ctx.waiting;
    let missing = !waiting.iter().any(|w| w.id == t.id);
    waiting.iter().chain(missing.then_some(t))
}

/// `min(est/w) / (est/w)`.
fn time(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    let ratio = |w: &Waiting| wspt::key(policy, w, ctx).0;
    let own = ratio(t);
    if own == u128::MAX {
        return 0; // a class that weighs 0: the ratio is infinite
    }
    if own == 0 {
        return TERM_MAX;
    }
    let best = population(t, ctx).map(ratio).min().unwrap_or(own).min(own);
    fraction(best, own)
}

/// `value(t) / max value`; 0 when every value is 0.
fn share_of_max(t: &Waiting, ctx: &OrderCtx<'_>, value: impl Fn(&Waiting) -> u128) -> u64 {
    let own = value(t);
    let max = population(t, ctx).map(&value).max().unwrap_or(own).max(own);
    fraction(own, max)
}

/// `min(1, waited / max_wait)`.
fn age(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    let waited = |w: &Waiting| ctx.now_ms.saturating_sub(w.enqueued_ms);
    let bound = policy
        .max_wait_ms(t.class)
        .filter(|&ms| ms > 0)
        .unwrap_or_else(|| population(t, ctx).map(waited).max().unwrap_or(0));
    fraction(u128::from(waited(t).min(bound)), u128::from(bound))
}

/// `1 − rank / max rank`.
fn fair(policy: &Policy, t: &Waiting, ctx: &OrderCtx<'_>) -> u64 {
    let rank = |w: &Waiting| fair_share::rank(w.class, w.meta.project.as_deref(), ctx.fair, policy);
    let own = rank(t);
    let max = population(t, ctx).map(rank).max().unwrap_or(own).max(own);
    if max == 0 {
        TERM_MAX
    } else {
        TERM_MAX - fraction(own, max)
    }
}

/// `⌊TERM_MAX × n / d⌋`, exactly, for `n ≤ d` (a larger `n` counts as `d`;
/// 0 when `d` is 0). It is long multiplication over the bits of `TERM_MAX`
/// that keeps `q × d + r = n × k` with `r < d` for each leading part `k` of
/// `TERM_MAX`, so no step exceeds `d` and every `u128` works.
pub(super) fn fraction(n: u128, d: u128) -> u64 {
    if d == 0 {
        return 0;
    }
    let n = n.min(d);
    let (mut q, mut r) = (0u64, 0u128);
    for bit in (0..u64::BITS - TERM_MAX.leading_zeros()).rev() {
        // n × 2k = 2q × d + 2r
        q <<= 1;
        if r >= d - r {
            r -= d - r;
            q += 1;
        } else {
            r += r;
        }
        // n × (2k + 1) = 2q × d + 2r + n
        if (TERM_MAX >> bit) & 1 == 1 {
            if r >= d - n {
                r -= d - n;
                q += 1;
            } else {
                r += n;
            }
        }
    }
    q
}

#[cfg(test)]
mod tests {
    use blut_types::admission::{QueueClass, ResourceNeeds};
    use blut_types::queue::Estimate;
    use blut_types::sched::{BackfillMode, QueuePolicyName};
    use proptest::prelude::*;

    use super::super::wspt::sim::{self, Job};
    use super::*;
    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy::{self, LeaseView};

    static NO_FAIR: std::sync::LazyLock<FairUsage> = std::sync::LazyLock::new(FairUsage::default);

    const GIB: u64 = 1 << 30;

    /// `hybrid` with these weights (time, dependency, pack, age, fair).
    fn hybrid(weights: [u32; TERMS]) -> Policy {
        Policy {
            objective: QueuePolicyName::Hybrid,
            hybrid: weights,
            ..Policy::legacy()
        }
    }

    fn with(policy: Policy, objective: QueuePolicyName) -> Policy {
        Policy {
            objective,
            ..policy
        }
    }

    fn shape(cores: u32, gib: u64) -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(cores * 1000)
            .with_ram_bytes(gib * GIB)
    }

    /// 16 cores, 64 GiB, 2 GPUs and 4 `lic` slots.
    fn host() -> ResourceNeeds {
        shape(16, 64).with_gpu(2, u64::MAX).with_pool("lic", 4)
    }

    fn ticket(id: &str, class: QueueClass, enqueued_ms: u64) -> Waiting {
        Waiting::new(id, class, shape(1, 1), enqueued_ms)
    }

    fn with_est(t: Waiting, ms: u64) -> Waiting {
        t.with_estimate(Some(Estimate::known(3, ms, ms, None)))
    }

    fn with_priority(t: Waiting, priority: i8) -> Waiting {
        let meta = t.meta.clone().with_priority(priority).expect("a priority");
        t.with_meta(meta)
    }

    fn in_project(t: Waiting, project: &str) -> Waiting {
        let meta = t.meta.clone().with_project(project);
        t.with_meta(meta)
    }

    fn views(leases: &[ResourceNeeds]) -> Vec<LeaseView> {
        leases.iter().cloned().map(LeaseView::of_needs).collect()
    }

    fn ctx<'a>(
        capacity: &'a ResourceNeeds,
        leases: &'a [LeaseView],
        waiting: &'a [Waiting],
        fair: &'a FairUsage,
        now_ms: u64,
    ) -> OrderCtx<'a> {
        OrderCtx {
            capacity,
            leases,
            waiting,
            fair,
            now_ms,
        }
    }

    /// One queue: what a decision reads.
    #[derive(Debug, Clone)]
    struct Case {
        capacity: ResourceNeeds,
        leases: Vec<ResourceNeeds>,
        waiting: Vec<Waiting>,
        now_ms: u64,
    }

    impl Case {
        fn new(waiting: Vec<Waiting>) -> Self {
            Self {
                capacity: host(),
                leases: Vec::new(),
                waiting,
                now_ms: 1_000,
            }
        }

        /// The ids of the waiting tickets in queue order under `policy`.
        fn order(&self, policy: &Policy) -> Vec<String> {
            self.order_with(policy, &NO_FAIR)
        }

        fn order_with(&self, policy: &Policy, fair: &FairUsage) -> Vec<String> {
            let leases = views(&self.leases);
            let ctx = ctx(&self.capacity, &leases, &self.waiting, fair, self.now_ms);
            queue_policy::queue_order(&ctx, policy)
                .iter()
                .map(|t| t.id.clone())
                .collect()
        }

        /// The terms of the ticket `id` under `policy`.
        fn terms(&self, policy: &Policy, id: &str) -> [u64; TERMS] {
            self.terms_with(policy, &NO_FAIR, id)
        }

        fn terms_with(&self, policy: &Policy, fair: &FairUsage, id: &str) -> [u64; TERMS] {
            let leases = views(&self.leases);
            let ctx = ctx(&self.capacity, &leases, &self.waiting, fair, self.now_ms);
            let t = self.waiting.iter().find(|t| t.id == id).expect("a ticket");
            terms(policy, t, &ctx)
        }
    }

    // ── Config and the terms ───────────────────────────────────────────────

    #[test]
    fn hybrid_is_accepted_at_config_load_with_its_weights() {
        let cfg: crate::config::broker::BrokerConfig =
            toml::from_str("[queue]\npolicy = \"hybrid\"\n[queue.hybrid]\ntime = 3\nfair = 0\n")
                .unwrap();
        let policy = Policy::from_config(&cfg.queue).expect("implemented");
        assert_eq!(policy.objective, QueuePolicyName::Hybrid);
        assert_eq!(policy.hybrid, [3, 1, 1, 1, 0]);
    }

    #[test]
    fn each_term_is_its_ratio_in_millionths() {
        let mut case = Case::new(vec![
            // est 100, path 400, waited 900, 2 of 8 cores.
            with_est(Waiting::new("a", QueueClass::Batch, shape(2, 0), 100), 100)
                .with_cp_ms(Some(400)),
            // est 400, path 100, waited 300, 4 of 8 cores.
            with_est(Waiting::new("b", QueueClass::Batch, shape(4, 0), 700), 400)
                .with_cp_ms(Some(100)),
        ]);
        case.capacity = shape(8, 32);
        let policy = hybrid([1; TERMS]);
        // time: a has the smallest ratio, b's is 4×. dependency: a has the
        // longest path. pack: A = need/cap × free/cap with nothing leased,
        // 250_000 for a and 500_000 for b. age: no max_wait, so divided by
        // the longest wait (900 ms). fair: off, one for both.
        assert_eq!(
            case.terms(&policy, "a"),
            [TERM_MAX, TERM_MAX, 500_000, TERM_MAX, TERM_MAX]
        );
        assert_eq!(
            case.terms(&policy, "b"),
            [250_000, 250_000, TERM_MAX, 333_333, TERM_MAX]
        );
        // S(a) = 4.5 and S(b) ≈ 2.83: a runs first.
        assert_eq!(case.order(&policy), ["a", "b"]);
        // Pack ×3 and age only: b's 3 + 0.33 beats a's 1.5 + 1.
        assert_eq!(case.order(&hybrid([0, 0, 3, 1, 0])), ["b", "a"]);
    }

    #[test]
    fn age_is_capped_at_its_class_max_wait() {
        let mut policy = hybrid([0, 0, 0, 1, 0]);
        policy.max_wait_ms[queue_policy::class_index(QueueClass::Batch)] = Some(400);
        let case = Case::new(vec![
            ticket("old", QueueClass::Batch, 0),
            ticket("mid", QueueClass::Batch, 800),
        ]);
        assert_eq!(case.terms(&policy, "old")[3], TERM_MAX, "past max_wait");
        assert_eq!(case.terms(&policy, "mid")[3], 500_000, "200 of 400 ms");
    }

    #[test]
    fn fair_is_one_minus_the_rank_over_the_largest() {
        let mut policy = hybrid([0, 0, 0, 0, 1]);
        policy.fair.enabled = true;
        let mut fair = FairUsage {
            default_weight: 1,
            ..FairUsage::default()
        };
        let batch = fair.per_class.entry(QueueClass::Batch).or_default();
        batch.insert("heavy".into(), 400);
        batch.insert("light".into(), 100);
        let case = Case::new(vec![
            in_project(ticket("h", QueueClass::Batch, 0), "heavy"),
            in_project(ticket("l", QueueClass::Batch, 1), "light"),
            in_project(ticket("n", QueueClass::Batch, 2), "new"),
        ]);
        assert_eq!(case.terms_with(&policy, &fair, "h")[4], 0);
        assert_eq!(case.terms_with(&policy, &fair, "l")[4], 750_000);
        assert_eq!(case.terms_with(&policy, &fair, "n")[4], TERM_MAX);
        // Off: every rank is 0, every term one.
        let off = hybrid([0, 0, 0, 0, 1]);
        assert_eq!(case.terms_with(&off, &fair, "h")[4], TERM_MAX);
    }

    #[test]
    fn a_class_that_weighs_zero_scores_no_time() {
        let mut policy = hybrid([1, 0, 0, 0, 0]);
        policy.class_weights = [4, 2, 0];
        let case = Case::new(vec![
            with_est(ticket("b", QueueClass::Batch, 0), 1),
            with_est(ticket("c", QueueClass::Ci, 1), 1_000),
        ]);
        assert_eq!(case.terms(&policy, "b")[0], 0);
        assert_eq!(case.terms(&policy, "c")[0], TERM_MAX);
    }

    #[test]
    fn equal_scores_fall_to_priority_then_arrival() {
        let policy = hybrid([0, 1, 0, 0, 0]);
        let case = Case::new(vec![
            ticket("a", QueueClass::Batch, 0).with_cp_ms(Some(50)),
            with_priority(ticket("b", QueueClass::Batch, 1), 3).with_cp_ms(Some(50)),
            ticket("c", QueueClass::Batch, 2).with_cp_ms(Some(50)),
            ticket("d", QueueClass::Batch, 3).with_cp_ms(Some(60)),
        ]);
        assert_eq!(case.order(&policy), ["d", "b", "a", "c"]);
    }

    /// The counter-example the differential test leaves out: two priority-0
    /// tickets whose `est/w` differ by less than one part in 10^6 (`a` and
    /// `b`, beside a short `s` that sets the scale) get the same time term,
    /// so unit time weights order them by arrival while wspt compares the
    /// ratios exactly. Their orders may differ; nothing is asserted about
    /// the orders.
    #[test]
    fn nearly_equal_ratios_are_outside_the_differential() {
        let case = Case::new(vec![
            with_est(ticket("s", QueueClass::Batch, 0), 1),
            with_est(ticket("a", QueueClass::Batch, 1), 3_000_001),
            with_est(ticket("b", QueueClass::Batch, 2), 3_000_000),
        ]);
        let policy = hybrid([1, 0, 0, 0, 0]);
        assert_eq!(case.terms(&policy, "a")[0], case.terms(&policy, "b")[0]);
        let ratios: Vec<u128> = case.waiting.iter().map(|t| ratio(&policy, t)).collect();
        assert!(!reciprocals_separated(&ratios), "{ratios:?}");
    }

    // ── fraction ───────────────────────────────────────────────────────────

    /// `a × b` as (high, low) 128-bit halves.
    fn wide_mul(a: u128, b: u128) -> (u128, u128) {
        let (a1, a0) = (a >> 64, a & u128::from(u64::MAX));
        let (b1, b0) = (b >> 64, b & u128::from(u64::MAX));
        let (lo, mid1, mid2, hi) = (a0 * b0, a1 * b0, a0 * b1, a1 * b1);
        let (mid, carry) = mid1.overflowing_add(mid2);
        let (low, c1) = lo.overflowing_add(mid << 64);
        let high = hi + (mid >> 64) + (u128::from(carry) << 64) + u128::from(c1);
        (high, low)
    }

    /// Whether `q = ⌊TERM_MAX × n / d⌋`: `q × d ≤ TERM_MAX × n < (q + 1) × d`.
    fn is_exact_floor(q: u64, n: u128, d: u128) -> bool {
        let num = wide_mul(u128::from(TERM_MAX), n);
        wide_mul(u128::from(q), d) <= num && num < wide_mul(u128::from(q) + 1, d)
    }

    #[test]
    fn fraction_at_the_edges() {
        assert_eq!(fraction(0, 0), 0);
        assert_eq!(fraction(0, 7), 0);
        assert_eq!(fraction(7, 7), TERM_MAX);
        assert_eq!(fraction(8, 7), TERM_MAX);
        assert_eq!(fraction(u128::MAX, u128::MAX), TERM_MAX);
        assert_eq!(fraction(u128::MAX - 1, u128::MAX), TERM_MAX - 1);
        assert_eq!(fraction(1, u128::MAX), 0);
        assert_eq!(fraction(1, 3), 333_333);
        assert_eq!(fraction(2, 3), 666_666);
        assert_eq!(fraction(u128::MAX / 2, u128::MAX), 499_999);
        let third = u128::MAX / 3;
        assert!(is_exact_floor(fraction(third, u128::MAX), third, u128::MAX));
    }

    proptest! {
        #[test]
        fn fraction_is_the_exact_floor(d in 1u128.., n in any::<u128>()) {
            let n = n % d.saturating_add(1);
            let q = fraction(n, d);
            prop_assert!(q <= TERM_MAX);
            prop_assert!(is_exact_floor(q, n, d), "{} / {} -> {}", n, d, q);
        }

        #[test]
        fn fraction_matches_plain_arithmetic_on_small_values(d in 1u64.., n in any::<u64>()) {
            let n = n % d.saturating_add(1);
            let want = u128::from(TERM_MAX) * u128::from(n) / u128::from(d);
            prop_assert_eq!(u128::from(fraction(u128::from(n), u128::from(d))), want);
        }
    }

    // ── Generators ─────────────────────────────────────────────────────────

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch),
        ]
    }

    fn arb_needs() -> impl Strategy<Value = ResourceNeeds> {
        (0u32..=16, 0u64..=64, 0u32..=2, 0u32..=4).prop_map(|(cpu, ram, gpu, lic)| {
            let needs = shape(cpu, ram).with_gpu(gpu, 0);
            if lic > 0 {
                needs.with_pool("lic", lic)
            } else {
                needs
            }
        })
    }

    /// A ticket with everything random: class, priority, needs, estimate,
    /// path, arrival and project.
    fn arb_ticket() -> impl Strategy<Value = Waiting> {
        (
            arb_class(),
            -8i8..=8,
            arb_needs(),
            prop::option::of(0u64..=1 << 32),
            prop::option::of(0u64..=1 << 40),
            0u64..=2_000,
            prop::option::of(0u8..3),
        )
            .prop_map(|(class, priority, needs, est, cp, at, project)| {
                let mut t = with_priority(Waiting::new("", class, needs, at), priority)
                    .with_estimate(est.map(|ms| Estimate::known(3, ms, ms, None)))
                    .with_cp_ms(cp);
                if let Some(p) = project {
                    t = in_project(t, &format!("p{p}"));
                }
                t
            })
    }

    /// `tickets` with ids `t000`, `t001`, ...
    fn named(tickets: Vec<Waiting>) -> Vec<Waiting> {
        tickets
            .into_iter()
            .enumerate()
            .map(|(i, t)| Waiting {
                id: format!("t{i:03}"),
                ..t
            })
            .collect()
    }

    /// Any queue: up to 3 leases and 1..=12 tickets.
    fn arb_case() -> impl Strategy<Value = Case> {
        (
            prop::collection::vec(arb_needs(), 0..=3),
            prop::collection::vec(arb_ticket(), 1..=12),
            0u64..=4_000,
        )
            .prop_map(|(leases, waiting, now_ms)| Case {
                capacity: host(),
                leases,
                waiting: named(waiting),
                now_ms,
            })
    }

    fn arb_weights() -> impl Strategy<Value = [u32; TERMS]> {
        prop::array::uniform5(prop_oneof![Just(0u32), 1u32..=4, Just(u32::MAX)])
    }

    fn arb_class_weights() -> impl Strategy<Value = [u32; 3]> {
        prop::array::uniform3(0u32..=8)
    }

    /// Fair share on or off, with random use and weights for the projects
    /// `p0`, `p1` and `p2`.
    fn arb_fair() -> impl Strategy<Value = (bool, FairUsage)> {
        (
            any::<bool>(),
            prop::collection::vec((arb_class(), 0u8..3, 0u64..=1 << 40), 0..=6),
            prop::collection::vec((0u8..3, 0u32..=3), 0..=3),
        )
            .prop_map(|(enabled, used, weights)| {
                let mut fair = FairUsage {
                    default_weight: 1,
                    ..FairUsage::default()
                };
                for (class, p, v) in used {
                    fair.per_class
                        .entry(class)
                        .or_default()
                        .insert(format!("p{p}"), v);
                }
                for (p, w) in weights {
                    fair.weights.insert(format!("p{p}"), w);
                }
                (enabled, fair)
            })
    }

    // ── The differential test's sets ───────────────────────────────────────

    /// The tickets at priority 0, named.
    fn priority_zero(tickets: Vec<Waiting>) -> Vec<Waiting> {
        named(tickets.into_iter().map(|t| with_priority(t, 0)).collect())
    }

    /// wspt's exact `est/w` of `t`, scaled as `wspt::key` scales it.
    fn ratio(policy: &Policy, t: &Waiting) -> u128 {
        let cap = host();
        wspt::key(policy, t, &ctx(&cap, &[], &[], &NO_FAIR, 0)).0
    }

    /// Whether the `w/est` of `ratios` (their reciprocals) are pairwise
    /// separated by more than one part in 10^6 of the largest: `10^6 × min ×
    /// (b − a) > a × b` for each pair `a < b`. Then the time terms all
    /// differ. Callers keep each product below 2^128.
    fn reciprocals_separated(ratios: &[u128]) -> bool {
        let mut sorted = ratios.to_vec();
        sorted.sort_unstable();
        let Some(&min) = sorted.first() else {
            return true;
        };
        min > 0
            && sorted
                .windows(2)
                .all(|p| u128::from(TERM_MAX) * min * (p[1] - p[0]) > p[0] * p[1])
    }

    /// Whether `values` are pairwise separated by more than one part in
    /// 10^6 of the largest: `10^6 × (b − a) > max` for each pair. Then the
    /// `value / max` terms all differ.
    fn separated(values: &[u128]) -> bool {
        let mut sorted = values.to_vec();
        sorted.sort_unstable();
        let Some(&max) = sorted.last() else {
            return true;
        };
        sorted
            .windows(2)
            .all(|p| u128::from(TERM_MAX) * (p[1] - p[0]) > max)
    }

    /// The tickets of `tickets` that stay pairwise separated under `ok`,
    /// taken greedily in descending `rank`.
    fn keep_separated(
        mut tickets: Vec<Waiting>,
        rank: impl Fn(&Waiting) -> u128,
        value: impl Fn(&Waiting) -> u128,
        ok: impl Fn(&[u128]) -> bool,
    ) -> Vec<Waiting> {
        tickets.sort_by_key(|t| std::cmp::Reverse(rank(t)));
        let mut kept: Vec<Waiting> = Vec::new();
        for t in tickets {
            let mut values: Vec<u128> = kept.iter().map(&value).collect();
            values.push(value(&t));
            if ok(&values) {
                kept.push(t);
            }
        }
        kept
    }

    /// Priority-0 tickets with estimates of 1..=2^30 ms under random class
    /// weights, kept so their `w/est` are separated. Every ratio is below
    /// 2^47, so the separation check fits a `u128`.
    fn arb_time_set() -> impl Strategy<Value = (Policy, Vec<Waiting>)> {
        (
            prop::array::uniform3(1u32..=8),
            prop::collection::vec((arb_ticket(), 1u64..=1 << 30), 2..=12),
        )
            .prop_map(|(class_weights, tickets)| {
                let policy = Policy {
                    class_weights,
                    ..hybrid([1, 0, 0, 0, 0])
                };
                let tickets =
                    priority_zero(tickets.into_iter().map(|(t, ms)| with_est(t, ms)).collect());
                let kept = keep_separated(
                    tickets,
                    |t| u128::MAX - ratio(&policy, t),
                    |t| ratio(&policy, t),
                    reciprocals_separated,
                );
                (policy, kept)
            })
    }

    /// Priority-0 tickets with paths of 1..=2^40 ms, kept so the paths are
    /// separated.
    fn arb_dependency_set() -> impl Strategy<Value = Vec<Waiting>> {
        prop::collection::vec((arb_ticket(), 1u64..=1 << 40), 2..=12).prop_map(|tickets| {
            let tickets = priority_zero(
                tickets
                    .into_iter()
                    .map(|(t, cp)| t.with_cp_ms(Some(cp)))
                    .collect(),
            );
            let path = |t: &Waiting| u128::from(t.cp_ms.unwrap_or(0));
            keep_separated(tickets, path, path, separated)
        })
    }

    /// Priority-0 tickets of random shape beside up to 3 random leases,
    /// kept so their alignments are separated.
    fn arb_pack_set() -> impl Strategy<Value = Case> {
        (
            prop::collection::vec(arb_needs(), 0..=3),
            prop::collection::vec(arb_ticket(), 2..=12),
        )
            .prop_map(|(leases, tickets)| {
                let mut case = Case::new(priority_zero(tickets));
                case.leases = leases;
                let lease_views = views(&case.leases);
                let align = |t: &Waiting| {
                    let c = ctx(&case.capacity, &lease_views, &[], &NO_FAIR, 0);
                    u128::from(pack::alignment(t, &c))
                };
                case.waiting = keep_separated(case.waiting.clone(), align, align, separated);
                case
            })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        /// Unit time weights order a separated priority-0 set as wspt does.
        #[test]
        fn unit_time_weights_equal_wspt((policy, waiting) in arb_time_set()) {
            prop_assume!(waiting.len() >= 2);
            let case = Case::new(waiting);
            prop_assert_eq!(
                case.order(&policy),
                case.order(&with(policy, QueuePolicyName::Wspt))
            );
        }

        /// Unit dependency weights order a separated priority-0 set as
        /// critical_path does.
        #[test]
        fn unit_dependency_weights_equal_critical_path(waiting in arb_dependency_set()) {
            prop_assume!(waiting.len() >= 2);
            let case = Case::new(waiting);
            let policy = hybrid([0, 1, 0, 0, 0]);
            prop_assert_eq!(
                case.order(&policy),
                case.order(&with(policy, QueuePolicyName::CriticalPath))
            );
        }

        /// Unit pack weights order a separated priority-0 set as pack does.
        #[test]
        fn unit_pack_weights_equal_pack(case in arb_pack_set()) {
            prop_assume!(case.waiting.len() >= 2);
            let policy = hybrid([0, 0, 1, 0, 0]);
            prop_assert_eq!(
                case.order(&policy),
                case.order(&with(policy, QueuePolicyName::Pack))
            );
        }

        /// All-zero weights order any set as fifo does, with priorities,
        /// classes, ageing and fair share in play.
        #[test]
        fn zero_weights_equal_fifo(
            case in arb_case(),
            class_weights in arb_class_weights(),
            (enabled, fair) in arb_fair(),
        ) {
            let mut policy = hybrid([0; TERMS]);
            policy.class_weights = class_weights;
            policy.fair.enabled = enabled;
            policy.age_step_ms = 500;
            prop_assert_eq!(
                case.order_with(&policy, &fair),
                case.order_with(&with(policy, QueuePolicyName::Fifo), &fair)
            );
        }
    }

    // ── Safety ─────────────────────────────────────────────────────────────

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        /// Every term is in `0..=TERM_MAX` and no score overflows, with any
        /// weights, class weights and fair usage (overflow checks are on in
        /// tests).
        #[test]
        fn terms_stay_in_range_and_scores_never_overflow(
            case in arb_case(),
            weights in arb_weights(),
            class_weights in arb_class_weights(),
            (enabled, fair) in arb_fair(),
        ) {
            let mut policy = hybrid(weights);
            policy.class_weights = class_weights;
            policy.fair.enabled = enabled;
            policy.max_wait_ms = [Some(0), None, Some(700)];
            let leases = views(&case.leases);
            let c = ctx(&case.capacity, &leases, &case.waiting, &fair, case.now_ms);
            for t in &case.waiting {
                for term in terms(&policy, t, &c) {
                    prop_assert!(term <= TERM_MAX);
                }
                prop_assert!(score(&policy, t, &c) <= SCORE_MAX);
            }
        }

        /// The queue order depends neither on the order the tickets are read
        /// in nor on the order of the leases.
        #[test]
        fn queue_order_is_permutation_deterministic(
            (case, shuffled_waiting, shuffled_leases) in arb_case().prop_flat_map(|case| {
                (
                    Just(case.clone()),
                    Just(case.waiting.clone()).prop_shuffle(),
                    Just(case.leases).prop_shuffle(),
                )
            }),
            weights in arb_weights(),
            (enabled, fair) in arb_fair(),
        ) {
            let mut policy = hybrid(weights);
            policy.fair.enabled = enabled;
            let shuffled = Case {
                waiting: shuffled_waiting,
                leases: shuffled_leases,
                ..case.clone()
            };
            prop_assert_eq!(case.order_with(&policy, &fair), shuffled.order_with(&policy, &fair));
        }
    }

    #[test]
    fn extreme_inputs_neither_overflow_nor_exceed_one_per_term() {
        let all = ResourceNeeds::new()
            .with_cpu_millis(u32::MAX)
            .with_ram_bytes(u64::MAX)
            .with_gpu(u32::MAX, u64::MAX)
            .with_pool("lic", u32::MAX);
        let leases = views(&[all.clone(), all.clone()]);
        let nothing = ResourceNeeds::new();
        let waiting = vec![
            with_est(
                Waiting::new("a", QueueClass::Batch, all.clone(), 0),
                u64::MAX,
            )
            .with_cp_ms(Some(u64::MAX)),
            with_priority(
                with_est(
                    Waiting::new("b", QueueClass::Interactive, nothing, u64::MAX),
                    0,
                ),
                -8,
            ),
            with_priority(
                with_est(Waiting::new("c", QueueClass::Ci, all.clone(), 7), 1).with_cp_ms(Some(0)),
                8,
            ),
        ];
        let mut fair = FairUsage::default();
        fair.per_class
            .entry(QueueClass::Batch)
            .or_default()
            .insert(String::new(), u64::MAX);
        let mut policy = hybrid([u32::MAX; TERMS]);
        policy.class_weights = [u32::MAX, u32::MAX - 1, u32::MAX - 2];
        policy.max_wait_ms = [Some(u64::MAX), Some(1), None];
        policy.fair.enabled = true;
        for now_ms in [0, u64::MAX] {
            for leases in [&leases[..], &[]] {
                let c = ctx(&all, leases, &waiting, &fair, now_ms);
                for t in &waiting {
                    assert!(terms(&policy, t, &c).iter().all(|&x| x <= TERM_MAX));
                    assert!(score(&policy, t, &c) <= SCORE_MAX);
                }
                assert_eq!(queue_policy::queue_order(&c, &policy).len(), 3);
            }
        }
    }

    // ── Schedules ──────────────────────────────────────────────────────────

    fn arb_backfill() -> impl Strategy<Value = BackfillMode> {
        prop_oneof![Just(BackfillMode::Off), Just(BackfillMode::Conservative)]
    }

    /// 4 cores, 16 GiB, 2 GPUs and one `lic` slot.
    fn sim_host() -> ResourceNeeds {
        shape(4, 16).with_gpu(2, u64::MAX).with_pool("lic", 1)
    }

    /// Needs that fit [`sim_host`] on their own.
    fn arb_sim_needs() -> impl Strategy<Value = ResourceNeeds> {
        (1u32..=8, 0u64..=16, 0u32..=2, 0u32..=1).prop_map(|(cpu, ram, gpu, lic)| {
            let needs = shape(0, ram).with_cpu_millis(cpu * 500).with_gpu(gpu, 0);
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
        /// simulator asserts both), with backfill off and conservative and
        /// any weights.
        #[test]
        fn never_over_commits(
            backfill in arb_backfill(),
            weights in arb_weights(),
            jobs in arb_jobs(),
        ) {
            let policy = Policy { backfill, ..hybrid(weights) };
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
            weights in arb_weights(),
            jobs in arb_jobs(),
        ) {
            let policy = Policy { backfill, ..hybrid(weights) };
            prop_assert_eq!(
                sim::run(&policy, &sim_host(), &jobs, false),
                sim::run(&policy, &sim_host(), &jobs, true)
            );
        }
    }
}
