// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `wspt` objective ("time saved"): weighted shortest processing time,
//! Smith's rule (0.4 scheduling track, docs/HOST_SCHEDULING.md).
//!
//! A ticket's weight is `w = [queue.weights].<class> × 2^(priority + 8)`, so
//! each priority step doubles it, and tickets run in ascending `est / w`.
//! `est` is the median of the ticket's estimate (`broker::sched`), else
//! `[queue] unknown_estimate`. On one resource with exact estimates this
//! order minimises Σ w·C, the weighted sum of completion times. Priority is
//! a factor of the weight, never a key of its own.
//!
//! The comparison is exact and integer-only: `est_a / w_a < est_b / w_b` is
//! `est_a × w_b < est_b × w_a`. A ticket's key is its `est / w` scaled by
//! `L × 2^16`, where `L` is the least common multiple of the positive class
//! weights, which makes every key a whole number (`est × 2^(8 - priority) ×
//! L / class weight`), so two keys compare exactly as the cross-multiplication
//! would. Estimates are capped at [`TIME_MAX_MS`] (about 139 years) so a key
//! always fits a `u128`. A class weight of 0 makes `est / w` infinite: such a
//! ticket sorts after every ticket whose class weighs more.

use blut_types::queue::Estimate;
use blut_types::sched::{PRIORITY_MAX, PRIORITY_MIN};

use super::ObjectiveKey;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting, class_index};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = true;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-wspt-cp";

/// The longest duration the objectives tell apart: 2^42 - 1 ms, about 139
/// years. A longer estimate or critical path counts as this.
pub(super) const TIME_MAX_MS: u64 = (1 << TIME_BITS) - 1;

/// Bits of [`TIME_MAX_MS`].
pub(super) const TIME_BITS: u32 = 42;

/// The key of `t`: its `est / w` scaled to a whole number; smaller runs
/// first.
pub(super) fn key(policy: &Policy, t: &Waiting, _ctx: &OrderCtx<'_>) -> ObjectiveKey {
    ObjectiveKey(scaled_time(policy, t).map_or(u128::MAX, |time| time << from_top(t)))
}

/// The estimate `t` is ordered by (ms): the median of a known estimate, else
/// `[queue] unknown_estimate`, capped at [`TIME_MAX_MS`].
pub(super) fn est_ms(policy: &Policy, t: &Waiting) -> u64 {
    let ms = match &t.estimate {
        Some(Estimate::Known { median_ms, .. }) => *median_ms,
        _ => policy.unknown_estimate_ms,
    };
    ms.min(TIME_MAX_MS)
}

/// Priority steps below the top: `8 - priority`, 0..=16.
pub(super) fn from_top(t: &Waiting) -> u32 {
    let priority = t.meta.priority.clamp(PRIORITY_MIN, PRIORITY_MAX);
    u32::from((PRIORITY_MAX - priority).unsigned_abs())
}

/// `est / class weight` of `t` scaled by `L`, the least common multiple of
/// the positive class weights: `est × L / class weight`, a whole number
/// below `2^`[`scaled_time_bits`]. `None` when the class weighs 0.
pub(super) fn scaled_time(policy: &Policy, t: &Waiting) -> Option<u128> {
    let class = u128::from(policy.class_weights[class_index(t.class)]);
    if class == 0 {
        return None;
    }
    // est < 2^42, and L / class is at most the product of the other two
    // weights, below 2^64: no overflow.
    Some(u128::from(est_ms(policy, t)) * (weight_lcm(policy) / class))
}

/// A bound on the bit length of [`scaled_time`] under `policy`: every value
/// is below `2^` this.
pub(super) fn scaled_time_bits(policy: &Policy) -> u32 {
    let lightest = policy
        .class_weights
        .iter()
        .copied()
        .filter(|&w| w > 0)
        .min()
        .unwrap_or(1);
    let factor = weight_lcm(policy) / u128::from(lightest);
    TIME_BITS + (u128::BITS - factor.leading_zeros())
}

/// The least common multiple of the positive class weights (1 when none is).
fn weight_lcm(policy: &Policy) -> u128 {
    policy
        .class_weights
        .iter()
        .filter(|&&w| w > 0)
        .fold(1u128, |acc, &w| {
            let w = u128::from(w);
            acc / gcd(acc, w) * w
        })
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A list-scheduling simulator over the real `queue_order` and `decide`, for
/// the objective tests. A job's ticket is filed once it is released and its
/// predecessors have finished; at every arrival and finish a decision pass
/// admits the first ticket in queue order that `decide` admits, again and
/// again until it admits none. Estimates are exact (an oracle), and each
/// ticket's `cp_ms` is its upward rank, as `broker::sched` computes it.
#[cfg(test)]
pub(super) mod sim {
    use std::collections::BTreeSet;

    use blut_types::admission::{QueueClass, ResourceNeeds};
    use blut_types::queue::Estimate;
    use blut_types::sched::TicketMeta;

    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy::{self, Decision, LeaseView, OrderCtx, Policy, Waiting};

    /// One job: a single plan node.
    #[derive(Debug, Clone)]
    pub(crate) struct Job {
        pub(crate) class: QueueClass,
        pub(crate) needs: ResourceNeeds,
        pub(crate) priority: i8,
        pub(crate) duration_ms: u64,
        pub(crate) release_ms: u64,
        /// Jobs that must finish first; each index is below this job's.
        pub(crate) preds: Vec<usize>,
    }

    impl Job {
        /// A batch job of one core, priority 0, released at 0.
        pub(crate) fn new(duration_ms: u64) -> Self {
            Self {
                class: QueueClass::Batch,
                needs: ResourceNeeds::new().with_cpu_millis(1000),
                priority: 0,
                duration_ms,
                release_ms: 0,
                preds: Vec::new(),
            }
        }

        pub(crate) fn class(mut self, class: QueueClass) -> Self {
            self.class = class;
            self
        }

        pub(crate) fn needs(mut self, needs: ResourceNeeds) -> Self {
            self.needs = needs;
            self
        }

        pub(crate) fn priority(mut self, priority: i8) -> Self {
            self.priority = priority;
            self
        }

        pub(crate) fn release(mut self, release_ms: u64) -> Self {
            self.release_ms = release_ms;
            self
        }

        pub(crate) fn after(mut self, preds: Vec<usize>) -> Self {
            self.preds = preds;
            self
        }
    }

    /// When a job ran.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Run {
        pub(crate) filed_ms: u64,
        pub(crate) start_ms: u64,
        pub(crate) end_ms: u64,
        /// The jobs still waiting behind it in queue order when it was
        /// admitted.
        pub(crate) passed: BTreeSet<usize>,
    }

    /// The upward rank of each job: its duration plus the largest rank of
    /// its successors.
    pub(crate) fn upward_ranks(jobs: &[Job]) -> Vec<u64> {
        let mut ranks: Vec<u64> = jobs.iter().map(|j| j.duration_ms).collect();
        for (i, job) in jobs.iter().enumerate().rev() {
            for &p in &job.preds {
                assert!(p < i, "job {i}: predecessor {p} is not earlier");
                ranks[p] = ranks[p].max(jobs[p].duration_ms.saturating_add(ranks[i]));
            }
        }
        ranks
    }

    fn id(job: usize) -> String {
        format!("j{job:04}")
    }

    fn index(id: &str) -> usize {
        id[1..].parse().expect("a simulator ticket id")
    }

    /// Whether `used` fits `capacity` in every dimension.
    fn within(used: &[&ResourceNeeds], capacity: &ResourceNeeds) -> bool {
        let cpu: u64 = used.iter().map(|n| u64::from(n.cpu_millis)).sum();
        let ram: u64 = used.iter().map(|n| n.ram_bytes).sum();
        let gpu: u64 = used.iter().map(|n| u64::from(n.gpu.count)).sum();
        let pools = used.iter().flat_map(|n| n.pools.keys()).all(|name| {
            let held: u64 = used
                .iter()
                .map(|n| u64::from(n.pools.get(name).copied().unwrap_or(0)))
                .sum();
            held <= u64::from(capacity.pools.get(name).copied().unwrap_or(0))
        });
        cpu <= u64::from(capacity.cpu_millis)
            && ram <= capacity.ram_bytes
            && gpu <= u64::from(capacity.gpu.count)
            && pools
    }

    fn ticket(j: usize, job: &Job, filed_ms: u64, cp_ms: u64) -> Waiting {
        let meta = TicketMeta::new()
            .with_priority(job.priority)
            .expect("a valid priority");
        let exact = Estimate::known(3, job.duration_ms, job.duration_ms, None);
        Waiting::new(id(j), job.class, job.needs.clone(), filed_ms)
            .with_meta(meta)
            .with_estimate(Some(exact))
            .with_cp_ms(Some(cp_ms))
    }

    /// Run `jobs` on `capacity` under `policy`. With `reversed`, every
    /// decision reads the waiting tickets in reverse filing order. Panics
    /// when the policy over-commits, refuses a job or leaves one unrun.
    pub(crate) fn run(
        policy: &Policy,
        capacity: &ResourceNeeds,
        jobs: &[Job],
        reversed: bool,
    ) -> Vec<Run> {
        let ranks = upward_ranks(jobs);
        let fair = FairUsage::default();
        let mut runs: Vec<Option<Run>> = vec![None; jobs.len()];
        let mut filed: Vec<Option<u64>> = vec![None; jobs.len()];
        let mut waiting: Vec<usize> = Vec::new();
        let mut running: Vec<usize> = Vec::new();
        let mut now = 0u64;
        loop {
            running.retain(|&j| runs[j].as_ref().is_some_and(|r| r.end_ms > now));
            for (j, job) in jobs.iter().enumerate() {
                let done = |p: &usize| runs[*p].as_ref().is_some_and(|r| r.end_ms <= now);
                if filed[j].is_none() && job.release_ms <= now && job.preds.iter().all(done) {
                    filed[j] = Some(now);
                    waiting.push(j);
                }
            }
            loop {
                let mut order = waiting.clone();
                if reversed {
                    order.reverse();
                }
                let tickets: Vec<Waiting> = order
                    .iter()
                    .map(|&j| ticket(j, &jobs[j], filed[j].unwrap_or(0), ranks[j]))
                    .collect();
                let leases: Vec<LeaseView> = running
                    .iter()
                    .map(|&j| LeaseView {
                        needs: jobs[j].needs.clone(),
                        class: Some(jobs[j].class),
                        project: None,
                        admitted_ms: runs[j].as_ref().map(|r| r.start_ms),
                        p80_ms: Some(jobs[j].duration_ms),
                        timeout_ms: None,
                        ..LeaseView::default()
                    })
                    .collect();
                let ctx = OrderCtx {
                    capacity,
                    leases: &leases,
                    waiting: &tickets,
                    fair: &fair,
                    now_ms: now,
                };
                let queue = queue_policy::queue_order(&ctx, policy);
                let mut admitted = None;
                for (pos, t) in queue.iter().enumerate() {
                    match queue_policy::decide(&ctx, t, policy) {
                        Decision::Admit { .. } => {
                            let passed = queue[pos + 1..].iter().map(|t| index(&t.id)).collect();
                            admitted = Some((index(&t.id), passed));
                            break;
                        }
                        Decision::Refuse(why) => panic!("job {} refused: {why}", t.id),
                        Decision::Hold(_) => {}
                    }
                }
                let Some((j, passed)) = admitted else {
                    break;
                };
                runs[j] = Some(Run {
                    filed_ms: filed[j].unwrap_or(0),
                    start_ms: now,
                    end_ms: now.saturating_add(jobs[j].duration_ms),
                    passed,
                });
                waiting.retain(|&w| w != j);
                running.push(j);
                let used: Vec<&ResourceNeeds> = running.iter().map(|&r| &jobs[r].needs).collect();
                assert!(within(&used, capacity), "over-committed at {now}: {used:?}");
            }
            let next_finish = running
                .iter()
                .filter_map(|&j| runs[j].as_ref().map(|r| r.end_ms))
                .min();
            let next_release = jobs
                .iter()
                .enumerate()
                .filter(|&(j, job)| filed[j].is_none() && job.release_ms > now)
                .map(|(_, job)| job.release_ms)
                .min();
            match next_finish.into_iter().chain(next_release).min() {
                Some(next) => now = next,
                None => break,
            }
        }
        runs.into_iter()
            .enumerate()
            .map(|(j, r)| r.unwrap_or_else(|| panic!("job {j} never ran")))
            .collect()
    }

    /// The latest end of `runs`.
    pub(crate) fn makespan(runs: &[Run]) -> u64 {
        runs.iter().map(|r| r.end_ms).max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use blut_types::admission::{QueueClass, ResourceNeeds};
    use blut_types::sched::{BackfillMode, QueuePolicyName, TicketMeta};
    use proptest::prelude::*;

    use super::sim::{self, Job, Run};
    use super::*;
    use crate::broker::fair_share::FairUsage;
    use crate::broker::queue_policy;

    static NO_FAIR: std::sync::LazyLock<FairUsage> = std::sync::LazyLock::new(FairUsage::default);
    static NO_CAPACITY: std::sync::LazyLock<ResourceNeeds> =
        std::sync::LazyLock::new(ResourceNeeds::new);

    fn policy(objective: QueuePolicyName) -> Policy {
        Policy {
            objective,
            ..Policy::legacy()
        }
    }

    fn ticket(id: &str, class: QueueClass, priority: i8, est_ms: Option<u64>) -> Waiting {
        Waiting::new(id, class, ResourceNeeds::new(), 0)
            .with_meta(TicketMeta::new().with_priority(priority).unwrap())
            .with_estimate(est_ms.map(|ms| Estimate::known(3, ms, ms, None)))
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

    /// `w = class weight × 2^(priority + 8)`, as the brief defines it.
    fn weight(policy: &Policy, class: QueueClass, priority: i8) -> u128 {
        let shift = u32::try_from(i32::from(priority) + 8).unwrap();
        u128::from(policy.class_weights[class_index(class)]) << shift
    }

    /// The reference: `est_a / w_a` against `est_b / w_b` by
    /// cross-multiplication in u128, a weight of 0 being infinitely late.
    fn by_cross_multiplication(est_a: u64, w_a: u128, est_b: u64, w_b: u128) -> Ordering {
        match (w_a, w_b) {
            (0, 0) => Ordering::Equal,
            (0, _) => Ordering::Greater,
            (_, 0) => Ordering::Less,
            _ => (u128::from(est_a) * w_b).cmp(&(u128::from(est_b) * w_a)),
        }
    }

    /// Σ w·C of running `jobs` (duration, weight) back to back in `order`.
    fn weighted_completion(jobs: &[(u64, u128)], order: &[usize]) -> u128 {
        let mut now = 0u128;
        let mut total = 0u128;
        for &j in order {
            now += u128::from(jobs[j].0);
            total += jobs[j].1 * now;
        }
        total
    }

    /// The least Σ w·C over every order of `jobs`.
    fn brute_force_optimum(jobs: &[(u64, u128)]) -> u128 {
        fn permute(k: usize, order: &mut Vec<usize>, jobs: &[(u64, u128)], best: &mut u128) {
            if k == order.len() {
                *best = (*best).min(weighted_completion(jobs, order));
                return;
            }
            for i in k..order.len() {
                order.swap(k, i);
                permute(k + 1, order, jobs, best);
                order.swap(k, i);
            }
        }
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        let mut best = u128::MAX;
        permute(0, &mut order, jobs, &mut best);
        best
    }

    fn arb_class() -> impl Strategy<Value = QueueClass> {
        prop_oneof![
            Just(QueueClass::Interactive),
            Just(QueueClass::Ci),
            Just(QueueClass::Batch)
        ]
    }

    fn cores(n: u32) -> ResourceNeeds {
        ResourceNeeds::new().with_cpu_millis(n * 1000)
    }

    #[test]
    fn both_policies_are_accepted_at_config_load() {
        for name in [QueuePolicyName::Wspt, QueuePolicyName::CriticalPath] {
            let queue = crate::config::broker::pools::QueueConfig::new().with_policy(name);
            let policy = Policy::from_config(&queue).expect("implemented");
            assert_eq!(policy.objective, name);
            assert!(super::super::implemented(name), "{name}");
            assert_eq!(super::super::package(name), PACKAGE);
        }
    }

    #[test]
    fn a_missing_estimate_counts_as_unknown_estimate() {
        let policy = Policy {
            unknown_estimate_ms: 45 * 60 * 1000,
            ..policy(QueuePolicyName::Wspt)
        };
        let known = ticket("k", QueueClass::Batch, 0, Some(45 * 60 * 1000));
        let none = ticket("n", QueueClass::Batch, 0, None);
        let no_history = none.clone().with_estimate(Some(Estimate::no_history(1, 3)));
        let blocked = none.clone().with_estimate(Some(Estimate::blocked("rule")));
        for t in [&none, &no_history, &blocked] {
            assert_eq!(est_ms(&policy, t), 45 * 60 * 1000, "{t:?}");
            assert_eq!(key_of(&policy, t), key_of(&policy, &known), "{t:?}");
        }
    }

    #[test]
    fn each_priority_step_doubles_the_weight() {
        let policy = policy(QueuePolicyName::Wspt);
        // Twice the estimate at one priority step up: the same est / w.
        let low = ticket("a", QueueClass::Batch, 0, Some(1_000));
        let high = ticket("b", QueueClass::Batch, 1, Some(2_000));
        assert_eq!(key_of(&policy, &low), key_of(&policy, &high));
        let higher = ticket("c", QueueClass::Batch, 2, Some(2_000));
        assert!(key_of(&policy, &higher) < key_of(&policy, &high));
        // Interactive weighs 4 and batch 1: four times the estimate ties.
        let inter = ticket("d", QueueClass::Interactive, 0, Some(4_000));
        assert_eq!(key_of(&policy, &inter), key_of(&policy, &low));
        // Priority is folded into the weight: a short low-priority ticket
        // can still go first.
        let short = ticket("e", QueueClass::Batch, -1, Some(100));
        assert!(key_of(&policy, &short) < key_of(&policy, &higher));
    }

    #[test]
    fn a_zero_weight_class_sorts_last_and_estimates_are_capped() {
        let mut policy = policy(QueuePolicyName::Wspt);
        policy.class_weights[class_index(QueueClass::Batch)] = 0;
        let batch = ticket("b", QueueClass::Batch, 8, Some(0));
        let slow = ticket("i", QueueClass::Interactive, -8, Some(TIME_MAX_MS));
        assert!(key_of(&policy, &slow) < key_of(&policy, &batch));
        assert_eq!(key_of(&policy, &batch), ObjectiveKey(u128::MAX));
        let beyond = ticket("x", QueueClass::Ci, 0, Some(u64::MAX));
        let at_cap = ticket("y", QueueClass::Ci, 0, Some(TIME_MAX_MS));
        assert_eq!(key_of(&policy, &beyond), key_of(&policy, &at_cap));
        // The largest key of the widest weights still fits below u128::MAX.
        let wide = Policy {
            class_weights: [u32::MAX, u32::MAX - 1, u32::MAX - 2],
            ..policy
        };
        let t = ticket("w", QueueClass::Batch, -8, Some(u64::MAX));
        assert!(key_of(&wide, &t) < ObjectiveKey(u128::MAX));
        assert!(scaled_time_bits(&wide) <= TIME_BITS + 64);
    }

    proptest! {
        /// The key orders two tickets exactly as `est_a × w_b` against
        /// `est_b × w_a` in u128, for any class weights (0 included).
        #[test]
        fn keys_compare_as_cross_multiplication(
            weights in prop::array::uniform3(prop_oneof![Just(0u32), 1u32..=16, any::<u32>()]),
            a in (arb_class(), -8i8..=8, prop_oneof![0u64..=10_000, 0u64..=TIME_MAX_MS]),
            b in (arb_class(), -8i8..=8, prop_oneof![0u64..=10_000, 0u64..=TIME_MAX_MS]),
        ) {
            let policy = Policy { class_weights: weights, ..policy(QueuePolicyName::Wspt) };
            let ta = ticket("a", a.0, a.1, Some(a.2));
            let tb = ticket("b", b.0, b.1, Some(b.2));
            let want = by_cross_multiplication(
                a.2,
                weight(&policy, a.0, a.1),
                b.2,
                weight(&policy, b.0, b.1),
            );
            prop_assert_eq!(key_of(&policy, &ta).cmp(&key_of(&policy, &tb)), want);
        }

        /// On one resource, with every ticket filed at 0 and exact
        /// estimates, the wspt queue order minimises Σ w·C over every order
        /// (Smith's rule), priorities and class weights included. Ageing
        /// puts every class in one band, so only the objective orders them.
        #[test]
        fn wspt_order_is_the_brute_force_optimum(
            weights in prop::array::uniform3(1u32..=8),
            jobs in prop::collection::vec((arb_class(), -8i8..=8, 1u64..=1_000), 1..=7),
        ) {
            let policy = Policy {
                age_step_ms: 1,
                class_weights: weights,
                ..policy(QueuePolicyName::Wspt)
            };
            let tickets: Vec<Waiting> = jobs
                .iter()
                .enumerate()
                .map(|(i, &(class, p, est))| ticket(&format!("t{i}"), class, p, Some(est)))
                .collect();
            let ctx = OrderCtx {
                capacity: &NO_CAPACITY,
                leases: &[],
                waiting: &tickets,
                fair: &NO_FAIR,
                now_ms: 10,
            };
            let order: Vec<usize> = queue_policy::queue_order(&ctx, &policy)
                .iter()
                .map(|t| t.id[1..].parse().unwrap())
                .collect();
            let costed: Vec<(u64, u128)> = jobs
                .iter()
                .map(|&(class, p, est)| (est, weight(&policy, class, p)))
                .collect();
            prop_assert_eq!(weighted_completion(&costed, &order), brute_force_optimum(&costed));
        }

        /// The same through the simulator: one core, every job one core and
        /// filed at 0, each started when `decide` admits it.
        #[test]
        fn simulated_wspt_schedule_is_the_brute_force_optimum(
            jobs in prop::collection::vec((-8i8..=8, 1u64..=1_000), 1..=7),
            backfill in prop_oneof![Just(BackfillMode::Off), Just(BackfillMode::Conservative)],
        ) {
            let policy = Policy { backfill, ..policy(QueuePolicyName::Wspt) };
            let sim_jobs: Vec<Job> = jobs.iter().map(|&(p, d)| Job::new(d).priority(p)).collect();
            let runs = sim::run(&policy, &cores(1), &sim_jobs, false);
            let costed: Vec<(u64, u128)> = jobs
                .iter()
                .map(|&(p, d)| (d, weight(&policy, QueueClass::Batch, p)))
                .collect();
            let achieved: u128 = runs
                .iter()
                .zip(&costed)
                .map(|(r, &(_, w))| w * u128::from(r.end_ms))
                .sum();
            prop_assert_eq!(achieved, brute_force_optimum(&costed));
        }
    }

    // ── Both objectives ────────────────────────────────────────────────────

    const OBJECTIVES: [QueuePolicyName; 2] = [QueuePolicyName::Wspt, QueuePolicyName::CriticalPath];

    fn arb_objective() -> impl Strategy<Value = QueuePolicyName> {
        prop_oneof![
            Just(QueuePolicyName::Wspt),
            Just(QueuePolicyName::CriticalPath)
        ]
    }

    fn arb_backfill() -> impl Strategy<Value = BackfillMode> {
        prop_oneof![Just(BackfillMode::Off), Just(BackfillMode::Conservative)]
    }

    fn host() -> ResourceNeeds {
        ResourceNeeds::new()
            .with_cpu_millis(4000)
            .with_ram_bytes(16 << 30)
            .with_gpu(2, u64::MAX)
            .with_pool("lic", 1)
    }

    /// Needs that fit [`host`] on their own.
    fn arb_needs() -> impl Strategy<Value = ResourceNeeds> {
        (1u32..=8, 0u64..=16, 0u32..=2, 0u32..=1).prop_map(|(cpu, ram, gpu, lic)| {
            let needs = ResourceNeeds::new()
                .with_cpu_millis(cpu * 500)
                .with_ram_bytes(ram << 30)
                .with_gpu(gpu, 0);
            if lic > 0 {
                needs.with_pool("lic", lic)
            } else {
                needs
            }
        })
    }

    /// Up to 9 jobs of random shape and release, each with predecessors
    /// among the jobs before it.
    fn arb_jobs() -> impl Strategy<Value = Vec<Job>> {
        prop::collection::vec(
            (
                arb_class(),
                arb_needs(),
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

    /// A waiting set with distinct ids, estimates and critical paths.
    fn arb_waiting() -> impl Strategy<Value = Vec<Waiting>> {
        prop::collection::vec(
            (
                arb_class(),
                -8i8..=8,
                prop::option::of(0u64..=5_000),
                prop::option::of(0u64..=20_000),
                0u64..=2_000_000,
            ),
            1..=10,
        )
        .prop_map(|specs| {
            specs
                .into_iter()
                .enumerate()
                .map(|(i, (class, p, est, cp, at))| {
                    Waiting::new(format!("t{i}"), class, ResourceNeeds::new(), at)
                        .with_meta(TicketMeta::new().with_priority(p).unwrap())
                        .with_estimate(est.map(|ms| Estimate::known(3, ms, ms, None)))
                        .with_cp_ms(cp)
                })
                .collect()
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        /// Starting what `decide` admits, at every arrival and finish, never
        /// puts more in use than the capacity and runs every job (the
        /// simulator asserts both), for both objectives with backfill off
        /// and conservative.
        #[test]
        fn never_over_commits(
            objective in arb_objective(),
            backfill in arb_backfill(),
            jobs in arb_jobs(),
        ) {
            let policy = Policy { backfill, ..policy(objective) };
            let runs = sim::run(&policy, &host(), &jobs, false);
            for (job, run) in jobs.iter().zip(&runs) {
                for &p in &job.preds {
                    prop_assert!(runs[p].end_ms <= run.start_ms);
                }
                prop_assert!(run.start_ms >= job.release_ms);
            }
        }

        /// The queue order does not depend on the order the tickets are read
        /// in.
        #[test]
        fn queue_order_is_permutation_deterministic(
            objective in arb_objective(),
            (tickets, shuffled) in arb_waiting().prop_flat_map(|t| {
                let shuffled = Just(t.clone()).prop_shuffle();
                (Just(t), shuffled)
            }),
            now in 0u64..4_000_000,
        ) {
            let policy = policy(objective);
            let ids = |waiting: &[Waiting]| -> Vec<String> {
                let ctx = OrderCtx {
                    capacity: &NO_CAPACITY,
                    leases: &[],
                    waiting,
                    fair: &NO_FAIR,
                    now_ms: now,
                };
                queue_policy::queue_order(&ctx, &policy).iter().map(|t| t.id.clone()).collect()
            };
            prop_assert_eq!(ids(&tickets), ids(&shuffled));
        }

        /// A whole schedule is the same whichever order each decision reads
        /// the waiting tickets in.
        #[test]
        fn schedules_are_permutation_deterministic(
            objective in arb_objective(),
            backfill in arb_backfill(),
            jobs in arb_jobs(),
        ) {
            let policy = Policy { backfill, ..policy(objective) };
            prop_assert_eq!(
                sim::run(&policy, &host(), &jobs, false),
                sim::run(&policy, &host(), &jobs, true)
            );
        }
    }

    // ── Starvation ─────────────────────────────────────────────────────────

    /// The documented starvation bound on `runs`: a job that started more
    /// than `max_wait` after it was filed waited at most `max_wait + R_max +
    /// Σ D_j`. `R_max` is the longest remaining run of the jobs running when
    /// it began to starve, and the sum is over the starving jobs started
    /// ahead of it while it starved: a job that was not starving when it
    /// started counts nothing, so a policy that let one pass would fail.
    fn assert_starvation_bound(jobs: &[Job], runs: &[Run], max_wait: u64) {
        for (k, run) in runs.iter().enumerate() {
            let starving_from = run.filed_ms + max_wait;
            if run.start_ms <= starving_from {
                continue;
            }
            let r_max = runs
                .iter()
                .filter(|r| r.start_ms < starving_from && r.end_ms > starving_from)
                .map(|r| r.end_ms - starving_from)
                .max()
                .unwrap_or(0);
            let ahead: u64 = runs
                .iter()
                .enumerate()
                .filter(|(j, r)| {
                    *j != k
                        && r.start_ms >= starving_from
                        && r.start_ms < run.start_ms
                        && r.passed.contains(&k)
                        && r.start_ms >= r.filed_ms + max_wait
                })
                .map(|(j, _)| jobs[j].duration_ms)
                .sum();
            let waited = run.start_ms - run.filed_ms;
            assert!(
                waited <= max_wait + r_max + ahead,
                "job {k} waited {waited} > max_wait {max_wait} + R_max {r_max} + ahead {ahead}"
            );
        }
    }

    /// `objective` without ageing, every class starving after `max_wait`.
    fn starving_after(
        objective: QueuePolicyName,
        backfill: BackfillMode,
        max_wait: Option<u64>,
    ) -> Policy {
        let mut policy = Policy {
            backfill,
            age_step_ms: 0,
            ..policy(objective)
        };
        policy.max_wait_ms = [max_wait; 3];
        policy
    }

    /// The adversary of each objective on one core: a victim the objective
    /// puts last, filed at 0, against 100 back-to-back high-priority tickets.
    /// Short ones starve the victim under wspt, long ones under
    /// critical_path.
    fn adversary(objective: QueuePolicyName) -> Vec<Job> {
        let (victim, stream) = match objective {
            QueuePolicyName::CriticalPath => (Job::new(10), 100),
            _ => (Job::new(1_000).priority(-8), 10),
        };
        let mut jobs = vec![victim];
        jobs.extend((0..100u64).map(|i| Job::new(stream).priority(8).release(i * stream)));
        jobs
    }

    #[test]
    fn a_stream_starves_the_victim_until_max_wait_puts_it_first() {
        for objective in OBJECTIVES {
            for backfill in [BackfillMode::Off, BackfillMode::Conservative] {
                let jobs = adversary(objective);
                let unbounded = starving_after(objective, backfill, None);
                let stream_end = sim::makespan(&sim::run(&unbounded, &cores(1), &jobs[1..], false));
                let starved = sim::run(&unbounded, &cores(1), &jobs, false);
                assert!(
                    starved[0].start_ms >= stream_end,
                    "{objective}: without max_wait the victim waits out the stream ({} < {stream_end})",
                    starved[0].start_ms
                );
                let bounded = starving_after(objective, backfill, Some(300));
                let runs = sim::run(&bounded, &cores(1), &jobs, false);
                assert!(
                    runs[0].start_ms <= 300 + jobs[1].duration_ms,
                    "{objective}: the victim starts within max_wait and one stream run ({})",
                    runs[0].start_ms
                );
                assert_starvation_bound(&jobs, &runs, 300);
            }
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        /// The bound holds against a random stream of short high-priority
        /// tickets on one resource, where conservative backfill never starts
        /// a ticket past one that does not fit, for both objectives with
        /// backfill off and conservative.
        #[test]
        fn the_starvation_bound_holds_on_one_resource(
            objective in arb_objective(),
            backfill in arb_backfill(),
            cap in 1u32..=3,
            max_wait in 20u64..=400,
            victims in prop::collection::vec((200u64..=2_000, -8i8..=0, 1u32..=3, 0u64..=50), 1..=3),
            stream in prop::collection::vec((0u64..=20, 1u64..=30, 0i8..=8, 1u32..=3), 5..=60),
        ) {
            let mut jobs: Vec<Job> = victims
                .iter()
                .map(|&(d, p, c, r)| Job::new(d).priority(p).needs(cores(c.min(cap))).release(r))
                .collect();
            let mut at = 0;
            for &(gap, d, p, c) in &stream {
                at += gap;
                jobs.push(Job::new(d).priority(p).needs(cores(c.min(cap))).release(at));
            }
            let policy = starving_after(objective, backfill, Some(max_wait));
            let runs = sim::run(&policy, &cores(cap), &jobs, false);
            assert_starvation_bound(&jobs, &runs, max_wait);
        }

        /// With backfill off nothing starts behind a waiting ticket, so the
        /// bound holds with any number of resources.
        #[test]
        fn the_starvation_bound_holds_with_backfill_off(
            objective in arb_objective(),
            max_wait in 20u64..=400,
            jobs in arb_jobs(),
        ) {
            let policy = starving_after(objective, BackfillMode::Off, Some(max_wait));
            let runs = sim::run(&policy, &host(), &jobs, false);
            assert_starvation_bound(&jobs, &runs, max_wait);
        }
    }
}
