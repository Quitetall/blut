// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `critical_path` objective ("dependency order"; 0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): the longest remaining critical path first,
//! HLFET's upward rank applied across every waiting ticket. A ticket's path
//! is `Waiting::cp_ms`, its own estimate plus the longest path of its
//! successors in its plan (`broker::sched`); a ticket without one counts its
//! own estimate (`wspt::est_ms`). Equal paths go to the higher priority, and
//! then to the `wspt` order.
//!
//! The key packs the three into one `u128`, most significant first:
//! - 42 bits of `TIME_MAX_MS - cp` (paths are capped at `TIME_MAX_MS`,
//!   about 139 years), so a longer path sorts first;
//! - 5 bits of `8 - priority`;
//! - 81 bits of the `wspt` tie-break `est × L / class weight`
//!   (`wspt::scaled_time`; at equal priority the `2^(priority + 8)` factor of
//!   the weight cancels). It is exact while `L / lightest class weight` is
//!   below 2^39, which holds whenever every class weight is at most 2^19.
//!   Beyond that it is shifted right by the excess bits, so two nearly equal
//!   ratios may tie and fall to arrival, but they never invert. A class
//!   weight of 0 sorts last among equal paths and priorities.

use super::ObjectiveKey;
use super::wspt::{self, TIME_BITS, TIME_MAX_MS};
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = true;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-wspt-cp";

/// Bits of the priority field: `8 - priority` is 0..=16.
const PRIORITY_BITS: u32 = 5;

/// Bits left for the `wspt` tie-break.
const TIE_BITS: u32 = u128::BITS - TIME_BITS - PRIORITY_BITS;

/// The tie-break of a class that weighs 0: after every other.
const TIE_NEVER: u128 = (1 << TIE_BITS) - 1;

/// The key of `t`: descending path, then descending priority, then the
/// `wspt` order; smaller runs first.
pub(super) fn key(policy: &Policy, t: &Waiting, _ctx: &OrderCtx<'_>) -> ObjectiveKey {
    let path = u128::from(TIME_MAX_MS - cp_ms(policy, t));
    let priority = u128::from(wspt::from_top(t));
    ObjectiveKey((path << (PRIORITY_BITS + TIE_BITS)) | (priority << TIE_BITS) | tie(policy, t))
}

/// The remaining critical path of `t` (ms): its `cp_ms`, else its own
/// estimate, capped at [`TIME_MAX_MS`].
pub(super) fn cp_ms(policy: &Policy, t: &Waiting) -> u64 {
    t.cp_ms
        .unwrap_or_else(|| wspt::est_ms(policy, t))
        .min(TIME_MAX_MS)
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
    use std::collections::BTreeSet;

    use blut_types::admission::{QueueClass, ResourceNeeds};
    use blut_types::queue::Estimate;
    use blut_types::sched::{BackfillMode, QueuePolicyName, TicketMeta};
    use proptest::prelude::*;

    use super::super::wspt::sim::{self, Job};
    use super::*;
    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy::class_index;

    static NO_FAIR: std::sync::LazyLock<FairUsage> = std::sync::LazyLock::new(FairUsage::default);
    static NO_CAPACITY: std::sync::LazyLock<ResourceNeeds> =
        std::sync::LazyLock::new(ResourceNeeds::new);

    fn policy() -> Policy {
        Policy {
            objective: QueuePolicyName::CriticalPath,
            ..Policy::legacy()
        }
    }

    fn ticket(class: QueueClass, priority: i8, est_ms: Option<u64>, cp_ms: Option<u64>) -> Waiting {
        Waiting::new("t", class, ResourceNeeds::new(), 0)
            .with_meta(TicketMeta::new().with_priority(priority).unwrap())
            .with_estimate(est_ms.map(|ms| Estimate::known(3, ms, ms, None)))
            .with_cp_ms(cp_ms)
    }

    fn key_of(policy: &Policy, t: &Waiting) -> ObjectiveKey {
        let ctx = OrderCtx {
            capacity: &NO_CAPACITY,
            leases: &[],
            waiting: std::slice::from_ref(t),
            fair: &NO_FAIR,
            now_ms: 0,
        };
        key(policy, t, &ctx)
    }

    /// The reference order: `Reverse(cp)`, then `Reverse(priority)`, then
    /// `est_a × w_b` against `est_b × w_a` with `w = class weight ×
    /// 2^(priority + 8)` (a weight of 0 last).
    fn reference(policy: &Policy, a: &Waiting, b: &Waiting) -> Ordering {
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
        cp_ms(policy, b)
            .cmp(&cp_ms(policy, a))
            .then(b.meta.priority.cmp(&a.meta.priority))
            .then(by_wspt)
    }

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
        ]
    }

    fn arb_ticket() -> impl Strategy<Value = Waiting> {
        (
            arb_class(),
            -8i8..=8,
            prop::option::of(prop_oneof![0u64..=50, 0u64..=TIME_MAX_MS]),
            prop::option::of(prop_oneof![0u64..=50, 0u64..=TIME_MAX_MS]),
        )
            .prop_map(|(class, p, est, cp)| ticket(class, p, est, cp))
    }

    #[test]
    fn longer_path_then_higher_priority_then_wspt() {
        let policy = policy();
        let long = ticket(QueueClass::Batch, -8, Some(10_000), Some(90_000));
        let short_urgent = ticket(QueueClass::Interactive, 8, Some(1), Some(50_000));
        assert!(key_of(&policy, &long) < key_of(&policy, &short_urgent));
        // Equal paths: priority first, even against a much shorter estimate.
        let high = ticket(QueueClass::Batch, 1, Some(10_000), Some(50_000));
        let quick = ticket(QueueClass::Batch, 0, Some(1), Some(50_000));
        assert!(key_of(&policy, &high) < key_of(&policy, &quick));
        // Equal paths and priorities: wspt, class weight included.
        let batch = ticket(QueueClass::Batch, 0, Some(10_000), Some(50_000));
        let inter = ticket(QueueClass::Interactive, 0, Some(20_000), Some(50_000));
        assert!(key_of(&policy, &inter) < key_of(&policy, &batch));
        let tied = ticket(QueueClass::Interactive, 0, Some(40_000), Some(50_000));
        assert_eq!(key_of(&policy, &tied), key_of(&policy, &batch));
    }

    #[test]
    fn a_missing_path_counts_the_ticket_alone() {
        let policy = Policy {
            unknown_estimate_ms: 600_000,
            ..policy()
        };
        let known = ticket(QueueClass::Ci, 0, Some(7_000), None);
        assert_eq!(cp_ms(&policy, &known), 7_000);
        assert_eq!(
            key_of(&policy, &known),
            key_of(
                &policy,
                &ticket(QueueClass::Ci, 0, Some(7_000), Some(7_000))
            )
        );
        let unknown = ticket(QueueClass::Ci, 0, None, None);
        assert_eq!(cp_ms(&policy, &unknown), 600_000);
        let capped = ticket(QueueClass::Ci, 0, None, Some(u64::MAX));
        assert_eq!(cp_ms(&policy, &capped), TIME_MAX_MS);
        assert!(key_of(&policy, &capped) < key_of(&policy, &unknown));
    }

    #[test]
    fn wide_weights_never_overflow_or_invert() {
        let wide = Policy {
            class_weights: [u32::MAX, u32::MAX - 1, 0],
            ..policy()
        };
        let a = ticket(QueueClass::Interactive, -8, Some(TIME_MAX_MS), Some(0));
        let b = ticket(QueueClass::Ci, -8, Some(TIME_MAX_MS), Some(0));
        let zero = ticket(QueueClass::Batch, -8, Some(0), Some(0));
        assert!(key_of(&wide, &a) <= key_of(&wide, &b));
        assert!(key_of(&wide, &b) < key_of(&wide, &zero));
        assert!(key_of(&wide, &zero) < ObjectiveKey(u128::MAX));
    }

    proptest! {
        /// With class weights up to 2^19 the key is exactly the reference
        /// order.
        #[test]
        fn keys_follow_the_reference_exactly(
            weights in prop::array::uniform3(prop_oneof![Just(0u32), 1u32..=16, 1u32..=(1 << 19)]),
            a in arb_ticket(),
            b in arb_ticket(),
        ) {
            let policy = Policy { class_weights: weights, ..policy() };
            prop_assert_eq!(key_of(&policy, &a).cmp(&key_of(&policy, &b)), reference(&policy, &a, &b));
        }

        /// With any class weights the key may tie two tickets the reference
        /// tells apart, but never inverts them.
        #[test]
        fn keys_never_invert_the_reference(
            weights in prop::array::uniform3(any::<u32>()),
            a in arb_ticket(),
            b in arb_ticket(),
        ) {
            let policy = Policy { class_weights: weights, ..policy() };
            let (ka, kb) = (key_of(&policy, &a), key_of(&policy, &b));
            match reference(&policy, &a, &b) {
                Ordering::Less => prop_assert!(ka <= kb),
                Ordering::Greater => prop_assert!(ka >= kb),
                Ordering::Equal => prop_assert_eq!(ka, kb),
            }
        }
    }

    // ── Schedules ──────────────────────────────────────────────────────────

    fn cores(n: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(n * 1000)
    }

    /// A fan of four 15 ms jobs (0..=3) and a chain of four 10 ms jobs
    /// (4 -> 5 -> 6 -> 7), filed after the fan.
    fn chain_plus_fan() -> Vec<Job> {
        let mut jobs: Vec<Job> = (0..4).map(|_| Job::new(15)).collect();
        jobs.push(Job::new(10));
        jobs.extend((5..8).map(|i| Job::new(10).after(vec![i - 1])));
        jobs
    }

    #[test]
    fn the_longest_chain_starts_first() {
        let jobs = chain_plus_fan();
        let fifo = Policy::legacy();
        for backfill in [BackfillMode::Off, BackfillMode::Conservative] {
            let cp = Policy {
                backfill,
                ..policy()
            };
            let runs = sim::run(&cp, &cores(2), &jobs, false);
            // The chain's head (path 40 ms) goes ahead of every fan job (15).
            assert_eq!(runs[4].start_ms, 0);
            assert_eq!(runs[4].passed, BTreeSet::from([0, 1, 2, 3]));
            // Its successor (path 30) goes ahead of the fan as well.
            assert_eq!(runs[5].start_ms, runs[4].end_ms);
            // FIFO starts the fan first (it was filed first) and finishes
            // later.
            let fifo_runs = sim::run(&Policy { backfill, ..fifo }, &cores(2), &jobs, false);
            assert!(fifo_runs[4].start_ms > 0);
            assert!(sim::makespan(&runs) < sim::makespan(&fifo_runs));
        }
    }

    /// The makespan of list-scheduling `durations` on `machines` identical
    /// machines in priority list `order`: at every finish each free machine
    /// takes the first ready job of the list.
    fn list_makespan(
        order: &[usize],
        durations: &[u64],
        preds: &[Vec<usize>],
        machines: usize,
    ) -> u64 {
        let mut end: Vec<Option<u64>> = vec![None; durations.len()];
        let mut running: Vec<usize> = Vec::new();
        let mut now = 0;
        loop {
            running.retain(|&j| end[j].is_some_and(|e| e > now));
            for &j in order {
                if running.len() >= machines {
                    break;
                }
                let ready = preds[j].iter().all(|&p| end[p].is_some_and(|e| e <= now));
                if end[j].is_none() && ready {
                    end[j] = Some(now + durations[j]);
                    running.push(j);
                }
            }
            match running.iter().filter_map(|&j| end[j]).min() {
                Some(next) => now = next,
                None => break,
            }
        }
        end.into_iter()
            .map(|e| e.expect("every job ran"))
            .max()
            .unwrap_or(0)
    }

    /// The least makespan over every priority list.
    fn brute_force_list_optimum(durations: &[u64], preds: &[Vec<usize>], machines: usize) -> u64 {
        fn permute(
            k: usize,
            order: &mut Vec<usize>,
            best: &mut u64,
            makespan_of: &dyn Fn(&[usize]) -> u64,
        ) {
            if k == order.len() {
                *best = (*best).min(makespan_of(order));
                return;
            }
            for i in k..order.len() {
                order.swap(k, i);
                permute(k + 1, order, best, makespan_of);
                order.swap(k, i);
            }
        }
        let mut order: Vec<usize> = (0..durations.len()).collect();
        let mut best = u64::MAX;
        permute(0, &mut order, &mut best, &|o| {
            list_makespan(o, durations, preds, machines)
        });
        best
    }

    #[test]
    fn a_unit_chain_plus_fan_meets_the_brute_force_optimum() {
        // A chain of four and a fan of three, every job 10 ms, on two cores.
        let mut jobs: Vec<Job> = (0..3).map(|_| Job::new(10)).collect();
        jobs.push(Job::new(10));
        jobs.extend((4..7).map(|i| Job::new(10).after(vec![i - 1])));
        let durations: Vec<u64> = jobs.iter().map(|j| j.duration_ms).collect();
        let preds: Vec<Vec<usize>> = jobs.iter().map(|j| j.preds.clone()).collect();
        let runs = sim::run(&policy(), &cores(2), &jobs, false);
        assert_eq!(
            sim::makespan(&runs),
            brute_force_list_optimum(&durations, &preds, 2)
        );
        assert_eq!(sim::makespan(&runs), 40);
    }

    #[test]
    fn critical_path_is_not_optimal_in_general() {
        // The counter-example in docs/HOST_SCHEDULING.md: two cores, a chain
        // 0 -> 1 of 1 ms jobs and two independent 5 ms jobs.
        let jobs = vec![
            Job::new(1),
            Job::new(1).after(vec![0]),
            Job::new(5),
            Job::new(5),
        ];
        let durations: Vec<u64> = jobs.iter().map(|j| j.duration_ms).collect();
        let preds: Vec<Vec<usize>> = jobs.iter().map(|j| j.preds.clone()).collect();
        let runs = sim::run(&policy(), &cores(2), &jobs, false);
        assert_eq!((runs[2].start_ms, runs[3].start_ms), (0, 0));
        assert_eq!(sim::makespan(&runs), 7);
        assert_eq!(brute_force_list_optimum(&durations, &preds, 2), 6);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Hu's theorem: on unit-time in-forests (each job has at most one
        /// successor), highest level first is optimal on any number of
        /// identical machines, so the critical_path schedule's makespan
        /// equals the best list schedule's over every priority list.
        #[test]
        fn unit_in_forests_meet_the_brute_force_optimum(
            successors in prop::collection::vec(prop::option::of(any::<prop::sample::Index>()), 1..=7),
            machines in 1usize..=3,
            backfill in prop_oneof![Just(BackfillMode::Off), Just(BackfillMode::Conservative)],
        ) {
            let n = successors.len();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (i, succ) in successors.iter().enumerate() {
                if let Some(pick) = succ
                    && i + 1 < n
                {
                    preds[i + 1 + pick.index(n - i - 1)].push(i);
                }
            }
            let jobs: Vec<Job> = preds.iter().map(|p| Job::new(10).after(p.clone())).collect();
            let durations = vec![10; n];
            let cp = Policy { backfill, ..policy() };
            let n_cores = u32::try_from(machines).unwrap();
            let runs = sim::run(&cp, &cores(n_cores), &jobs, false);
            prop_assert_eq!(
                sim::makespan(&runs),
                brute_force_list_optimum(&durations, &preds, machines)
            );
        }
    }
}
