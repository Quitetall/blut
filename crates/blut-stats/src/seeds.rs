// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The seed permutation test: two configs over their seeds.
//!
//! The statistic is the difference of the seed means, `mean(b) - mean(a)`. The
//! test relabels the pooled values in every way that keeps the two group sizes,
//! exactly when there are at most [`EXACT_LIMIT`] labellings, else over
//! `resamples` random ones with `p = (1 + #{T* >= T}) / (resamples + 1)`.
//!
//! The smallest exact p-value is `1 / C(n + m, n)`: 1/20 at 3 against 3, 1/70
//! at 4 against 4. A shifted null `H0: mean(b) - mean(a) <= c` is the same test
//! of `b - c` against `a`, exact under a location shift.

use crate::rng::Rng;
use crate::special::choose;
use crate::{Alternative, PermutationTest, StatsError, Tails};

/// Up to this many labellings, every one is counted.
pub const EXACT_LIMIT: u64 = 200_000;

/// The one-sided permutation test of `mean(b) - mean(a)`: `Greater` tests
/// `H0: mean(b) <= mean(a)`, `Less` tests `H0: mean(b) >= mean(a)`. `seed`
/// starts the Monte Carlo stream when the test is not exact.
pub fn seed_permutation(
    a: &[f64],
    b: &[f64],
    alternative: Alternative,
    resamples: u32,
    seed: u64,
) -> Result<PermutationTest, StatsError> {
    tails(a, b, resamples, seed).map(|t| t.one(alternative))
}

/// Both one-sided p-values of [`seed_permutation`] from one pass.
pub fn tails(a: &[f64], b: &[f64], resamples: u32, seed: u64) -> Result<Tails, StatsError> {
    if a.is_empty() || b.is_empty() {
        return Err(StatsError::input(
            "a permutation test needs a value on each side",
        ));
    }
    if a.iter().chain(b).any(|x| !x.is_finite()) {
        return Err(StatsError::input("a permutation test needs finite values"));
    }
    if resamples == 0 {
        return Err(StatsError::input("resamples must be at least 1"));
    }
    // Challenger values first: the identity labelling is the first
    // combination.
    let pooled: Vec<f64> = b.iter().chain(a).copied().collect();
    let (n, total) = (b.len(), pooled.len());
    let scale = pooled.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut chosen = vec![false; total];
    chosen[..n].fill(true);
    let t_obs = difference(&pooled, &chosen, n);
    let tol = 1e-12 * scale;
    let (mut up, mut down) = (0u64, 0u64);
    let mut count = |chosen: &[bool]| {
        let t = difference(&pooled, chosen, n);
        if t >= t_obs - tol {
            up += 1;
        }
        if t <= t_obs + tol {
            down += 1;
        }
    };
    let labellings = choose(total as u64, n as u64).filter(|&c| c <= EXACT_LIMIT);
    if let Some(labellings) = labellings {
        // Lexicographic combinations of n of the pooled indices.
        let mut idx: Vec<usize> = (0..n).collect();
        loop {
            chosen.fill(false);
            for &i in &idx {
                chosen[i] = true;
            }
            count(&chosen);
            let Some(pos) = (0..n).rev().find(|&i| idx[i] != i + total - n) else {
                break;
            };
            idx[pos] += 1;
            for j in pos + 1..n {
                idx[j] = idx[j - 1] + 1;
            }
        }
        let denom = labellings as f64;
        return Ok(Tails::new(
            up as f64 / denom,
            down as f64 / denom,
            true,
            1.0 / denom,
            t_obs,
        ));
    }
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..total).collect();
    for _ in 0..resamples {
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i;
        }
        // A partial Fisher-Yates shuffle draws the first n.
        for j in 0..n {
            let k = j + rng.below((total - j) as u64) as usize;
            order.swap(j, k);
        }
        chosen.fill(false);
        for &i in &order[..n] {
            chosen[i] = true;
        }
        count(&chosen);
    }
    let denom = f64::from(resamples) + 1.0;
    Ok(Tails::new(
        (1.0 + up as f64) / denom,
        (1.0 + down as f64) / denom,
        false,
        1.0 / denom,
        t_obs,
    ))
}

/// `mean(chosen) - mean(rest)`, summed in index order.
fn difference(pooled: &[f64], chosen: &[bool], n: usize) -> f64 {
    let (mut sb, mut sa) = (0.0, 0.0);
    for (&x, &c) in pooled.iter().zip(chosen) {
        if c {
            sb += x;
        } else {
            sa += x;
        }
    }
    sb / n as f64 - sa / (pooled.len() - n) as f64
}

/// The smallest p-value an exact test of `n` against `m` seeds can give,
/// `1 / C(n + m, n)`.
pub fn min_exact_p(n: usize, m: usize) -> f64 {
    crate::special::inv_choose((n + m) as u64, n as u64)
}

/// Whether a test of `n` against `m` seeds counts every labelling.
pub fn is_exact(n: usize, m: usize) -> bool {
    choose((n + m) as u64, n as u64).is_some_and(|c| c <= EXACT_LIMIT)
}
