// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Percentile bootstrap confidence intervals.
//!
//! The interval of an improvement tested at level `alpha` is the percentile
//! interval at level `1 - 2 * alpha`, so it excludes 0 when the one-sided test
//! would roughly reject. With `B` resamples sorted, its ends are the `k`-th and
//! `(B + 1 - k)`-th, `k = max(1, floor((B + 1) * alpha))`.
//!
//! - Paired: resample units (clusters when there are clusters, else items) and
//!   take their weighted mean.
//! - Seeds: resample each side's seeds. Only with [`MIN_SEEDS_FOR_CI`] seeds a
//!   side: a percentile bootstrap over two to five seeds is far too narrow.

use blut_types::experiment::Interval;

use crate::paired::PairedUnits;
use crate::rng::Rng;

/// The fewest seeds a side for a seed-level interval.
pub const MIN_SEEDS_FOR_CI: usize = 8;

/// The interval of the paired mean difference. `None` without units or
/// resamples.
pub fn paired_ci(units: &PairedUnits, alpha: f64, resamples: u32, seed: u64) -> Option<Interval> {
    let (d, w) = (units.values(), units.weights());
    let n = d.len();
    if n == 0 || resamples == 0 {
        return None;
    }
    let mut rng = Rng::new(seed);
    let mut stats = Vec::with_capacity(resamples as usize);
    for _ in 0..resamples {
        let (mut sw, mut swd) = (0.0, 0.0);
        for _ in 0..n {
            let i = rng.below(n as u64) as usize;
            sw += w[i];
            swd += w[i] * d[i];
        }
        stats.push(swd / sw);
    }
    Some(percentile(stats, alpha))
}

/// The interval of `mean(b) - mean(a)` over seeds. `None` with fewer than
/// [`MIN_SEEDS_FOR_CI`] seeds on a side, or without resamples.
pub fn seeds_ci(a: &[f64], b: &[f64], alpha: f64, resamples: u32, seed: u64) -> Option<Interval> {
    if a.len() < MIN_SEEDS_FOR_CI || b.len() < MIN_SEEDS_FOR_CI || resamples == 0 {
        return None;
    }
    let mut rng = Rng::new(seed);
    let mut stats = Vec::with_capacity(resamples as usize);
    let mean_of = |rng: &mut Rng, x: &[f64]| {
        let mut s = 0.0;
        for _ in 0..x.len() {
            s += x[rng.below(x.len() as u64) as usize];
        }
        s / x.len() as f64
    };
    for _ in 0..resamples {
        let mb = mean_of(&mut rng, b);
        let ma = mean_of(&mut rng, a);
        stats.push(mb - ma);
    }
    Some(percentile(stats, alpha))
}

fn percentile(mut stats: Vec<f64>, alpha: f64) -> Interval {
    stats.sort_by(f64::total_cmp);
    let b = stats.len();
    let k = (((b + 1) as f64 * alpha).floor() as usize).clamp(1, b);
    let lo = stats[k - 1];
    let hi = stats[b - k];
    Interval::new(lo, hi, 1.0 - 2.0 * alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interval_covers_the_mean_of_a_clear_shift() {
        let d: Vec<f64> = (0..50).map(|i| 1.0 + (i % 7) as f64 / 10.0).collect();
        let units = PairedUnits::unweighted(d).unwrap();
        let ci = paired_ci(&units, 0.025, 999, 3).unwrap();
        assert!(ci.lo > 1.0 && ci.hi < 1.6 && ci.lo < units.mean() && units.mean() < ci.hi);
        assert_eq!(ci.level, 0.95);
    }

    #[test]
    fn few_seeds_give_no_interval() {
        let a = [0.0; 7];
        let b = [1.0; 8];
        assert!(seeds_ci(&a, &b, 0.05, 99, 1).is_none());
        let a = [0.0, 0.1, 0.2, 0.0, 0.1, 0.2, 0.0, 0.1];
        let ci = seeds_ci(&a, &b, 0.05, 99, 1).unwrap();
        assert!(ci.lo > 0.7 && ci.hi <= 1.0, "{ci:?}");
    }
}
