// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The paired sign-flip test: two checkpoints over the same items.
//!
//! - [`pair`] turns two item tables into units: `d_i = sign(direction) *
//!   (challenger_i - champion_i)`, so a better challenger gives positive `d`.
//!   Items in a cluster become one unit, the weighted mean of their `d`, with
//!   their total weight; a weighted mean is still the metric's own value.
//! - [`statistic`] is `T(d) = mean / se`, with the weighted mean
//!   `sum(w * d) / sum(w)` and `se^2 = n / (n - 1) * sum(w^2 * (d - mean)^2) /
//!   sum(w)^2`; unweighted, that is the usual `sd / sqrt(n)`. When `se = 0`,
//!   `T` is `+inf` for a positive mean, `-inf` for a negative one and 0
//!   otherwise. The same function scores the observed units and every flip.
//! - [`sign_flip`] compares `T` of the observed units with `T` of every sign
//!   assignment: exactly, in Gray-code order, when there are at most
//!   [`EXACT_UNITS`] units, else over `resamples` random assignments with
//!   `p = (1 + #{T* >= T}) / (resamples + 1)`, which is never 0.
//!
//! A null shifted by `c` tests `d_i + c`. That is exact only when the
//! differences are symmetric, so tests against a shifted null (guardrails,
//! equivalence) need [`StatsPolicy::min_units_shifted`] units and are
//! approximate for discrete scores.
//!
//! [`StatsPolicy::min_units_shifted`]: blut_types::experiment::StatsPolicy::min_units_shifted

use std::collections::BTreeMap;

use blut_types::experiment::{Aggregate, Direction, Mismatch};

use crate::items::ItemTable;
use crate::rng::Rng;
use crate::special::sqrt;
use crate::{Alternative, PermutationTest, Tails};

/// Up to this many units, every sign assignment is counted.
pub const EXACT_UNITS: usize = 16;

/// The units of a paired comparison.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PairedUnits {
    d: Vec<f64>,
    w: Vec<f64>,
    n_items: u64,
    clustered: bool,
}

impl PairedUnits {
    /// Units `d` with weights `w`, from `n_items` items. Units of weight 0 are
    /// dropped. Refuses a length mismatch, a non-finite number or a negative
    /// weight.
    pub fn new(
        d: Vec<f64>,
        w: Vec<f64>,
        n_items: u64,
        clustered: bool,
    ) -> Result<Self, crate::StatsError> {
        if d.len() != w.len() {
            return Err(crate::StatsError::input("one weight per unit"));
        }
        if d.iter().chain(&w).any(|x| !x.is_finite()) || w.iter().any(|&x| x < 0.0) {
            return Err(crate::StatsError::input(
                "units and weights must be finite, weights not negative",
            ));
        }
        let (d, w) = d.into_iter().zip(w).filter(|&(_, w)| w > 0.0).unzip();
        Ok(Self {
            d,
            w,
            n_items,
            clustered,
        })
    }

    /// Unweighted units, one item each.
    pub fn unweighted(d: Vec<f64>) -> Result<Self, crate::StatsError> {
        let n = d.len() as u64;
        let w = vec![1.0; d.len()];
        Self::new(d, w, n, false)
    }

    /// How many units.
    pub fn units(&self) -> usize {
        self.d.len()
    }

    /// How many items they come from.
    pub fn n_items(&self) -> u64 {
        self.n_items
    }

    /// Whether items were averaged within clusters.
    pub fn clustered(&self) -> bool {
        self.clustered
    }

    /// The units' differences.
    pub fn values(&self) -> &[f64] {
        &self.d
    }

    /// The units' weights.
    pub fn weights(&self) -> &[f64] {
        &self.w
    }

    /// The weighted mean difference.
    pub fn mean(&self) -> f64 {
        weighted_mean(&self.d, &self.w)
    }

    /// Its standard error, as [`statistic`] computes it; 0 with one unit.
    pub fn se(&self) -> f64 {
        let mean = self.mean();
        se(&self.d, &self.w, mean)
    }
}

/// Pair `metric` of two item tables, better positive in `direction`.
///
/// Fails closed, with the [`Mismatch`] that a verdict reports:
/// - `item_ids`: the two tables are not over the same items;
/// - `missing_items:<metric>`: a table has no scores for it;
/// - `null_item:<metric>`: an item could not be scored (declare a failure
///   value instead);
/// - `cluster_mismatch`: an item's cluster differs, or is on one side only;
/// - `weights_differ` or `weights_missing`: a weighted mean whose item weights
///   are not the same on both sides, as when two tokenizers count different
///   numbers of predicted tokens.
pub fn pair(
    champion: &ItemTable,
    challenger: &ItemTable,
    metric: &str,
    direction: Direction,
    aggregate: Aggregate,
) -> Result<PairedUnits, Mismatch> {
    if champion.ids() != challenger.ids() {
        return Err(Mismatch::new("item_ids")
            .with_champion(Some(format!("{} items", champion.len())))
            .with_challenger(Some(format!("{} items", challenger.len()))));
    }
    let (Some(cp), Some(ch)) = (champion.scores(metric), challenger.scores(metric)) else {
        return Err(Mismatch::new(format!("missing_items:{metric}"))
            .with_champion(champion.scores(metric).map(|_| "present".to_string()))
            .with_challenger(challenger.scores(metric).map(|_| "present".to_string())));
    };
    let ids = champion.ids();
    let sign = match direction {
        Direction::Maximize => 1.0,
        Direction::Minimize => -1.0,
    };
    let weighted = matches!(aggregate, Aggregate::WeightedMean);
    let mut d = Vec::with_capacity(ids.len());
    let mut w = Vec::with_capacity(ids.len());
    for i in 0..ids.len() {
        let (Some(a), Some(b)) = (cp[i], ch[i]) else {
            let null = |s: Option<f64>| s.is_none().then(|| ids[i].clone());
            return Err(Mismatch::new(format!("null_item:{metric}"))
                .with_champion(null(cp[i]))
                .with_challenger(null(ch[i])));
        };
        let (cc, hc) = (&champion.clusters()[i], &challenger.clusters()[i]);
        if cc != hc {
            let name = |c: &Option<String>| Some(c.clone().unwrap_or_else(|| "none".into()));
            return Err(Mismatch::new("cluster_mismatch")
                .with_champion(name(cc))
                .with_challenger(name(hc)));
        }
        let weight = if weighted {
            match (champion.weights()[i], challenger.weights()[i]) {
                (Some(x), Some(y)) if x == y => x,
                (Some(x), Some(y)) => {
                    return Err(Mismatch::new("weights_differ")
                        .with_champion(Some(format!("{}: {x}", ids[i])))
                        .with_challenger(Some(format!("{}: {y}", ids[i]))));
                }
                (x, y) => {
                    return Err(Mismatch::new("weights_missing")
                        .with_champion(x.map(|x| x.to_string()))
                        .with_challenger(y.map(|y| y.to_string())));
                }
            }
        } else {
            1.0
        };
        d.push(sign * (b - a));
        w.push(weight);
    }
    let n_items = ids.len() as u64;
    let clustered = champion.clusters().iter().any(Option::is_some);
    if !clustered {
        let (d, w) = d.into_iter().zip(w).filter(|&(_, w)| w > 0.0).unzip();
        return Ok(PairedUnits {
            d,
            w,
            n_items,
            clustered,
        });
    }
    // One unit per cluster, in the order clusters first appear; an item
    // without a cluster is a unit of its own.
    let mut index: BTreeMap<&str, usize> = BTreeMap::new();
    let mut sums: Vec<(f64, f64)> = Vec::new();
    for (i, cluster) in champion.clusters().iter().enumerate() {
        let unit = match cluster {
            Some(c) => *index.entry(c.as_str()).or_insert_with(|| {
                sums.push((0.0, 0.0));
                sums.len() - 1
            }),
            None => {
                sums.push((0.0, 0.0));
                sums.len() - 1
            }
        };
        sums[unit].0 += w[i] * d[i];
        sums[unit].1 += w[i];
    }
    let (d, w) = sums
        .into_iter()
        .filter(|&(_, total)| total > 0.0)
        .map(|(sum, total)| (sum / total, total))
        .unzip();
    Ok(PairedUnits {
        d,
        w,
        n_items,
        clustered,
    })
}

fn weighted_mean(x: &[f64], w: &[f64]) -> f64 {
    let mut sw = 0.0;
    let mut swx = 0.0;
    for (&x, &w) in x.iter().zip(w) {
        sw += w;
        swx += w * x;
    }
    swx / sw
}

fn se(x: &[f64], w: &[f64], mean: f64) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let mut sw = 0.0;
    let mut ss = 0.0;
    for (&x, &w) in x.iter().zip(w) {
        sw += w;
        let r = x - mean;
        ss += w * w * r * r;
    }
    sqrt(n as f64 / (n - 1) as f64 * ss) / sw
}

/// `T = mean / se` of units `x` with weights `w`; see the module docs for the
/// `se = 0` convention. 0 for no units.
pub fn statistic(x: &[f64], w: &[f64]) -> f64 {
    let Some(&first) = x.first() else {
        return 0.0;
    };
    let mean = weighted_mean(x, w);
    let sign_of = |m: f64| {
        if m > 0.0 {
            f64::INFINITY
        } else if m < 0.0 {
            f64::NEG_INFINITY
        } else {
            0.0
        }
    };
    if x.iter().all(|&v| v == first) {
        return sign_of(first);
    }
    let se = se(x, w, mean);
    if se == 0.0 {
        return sign_of(mean);
    }
    mean / se
}

/// How far below (or above) the observed statistic a resampled one may be and
/// still count as reaching it: rounding must not break a tie.
fn tolerance(t: f64) -> f64 {
    1e-9 * t.abs().max(1.0)
}

/// `t >= t_obs`, allowing for rounding.
pub(crate) fn reaches_up(t: f64, t_obs: f64, tol: f64) -> bool {
    if t_obs.is_infinite() {
        t >= t_obs
    } else {
        t >= t_obs - tol
    }
}

/// `t <= t_obs`, allowing for rounding.
pub(crate) fn reaches_down(t: f64, t_obs: f64, tol: f64) -> bool {
    if t_obs.is_infinite() {
        t <= t_obs
    } else {
        t <= t_obs + tol
    }
}

/// Both one-sided p-values of `units` shifted by `shift`: `greater` for
/// `H0: mean <= -shift`, `less` for `H0: mean >= -shift`. `None` without units.
pub fn sign_flip(units: &PairedUnits, shift: f64, resamples: u32, seed: u64) -> Option<Tails> {
    let n = units.units();
    if n == 0 {
        return None;
    }
    let x: Vec<f64> = units.d.iter().map(|&d| d + shift).collect();
    let w = &units.w;
    let t_obs = statistic(&x, w);
    let tol = tolerance(t_obs);
    let mut y = x.clone();
    let mut up: u64 = 0;
    let mut down: u64 = 0;
    let mut count = |y: &[f64]| {
        let t = statistic(y, w);
        if reaches_up(t, t_obs, tol) {
            up += 1;
        }
        if reaches_down(t, t_obs, tol) {
            down += 1;
        }
    };
    if n <= EXACT_UNITS {
        // Gray-code order: each assignment flips one sign of the previous. The
        // statistic is recomputed from the signs, so the identity's equals the
        // observed one bit for bit.
        count(&y);
        for step in 1u32..(1u32 << n) {
            let bit = step.trailing_zeros() as usize;
            y[bit] = -y[bit];
            count(&y);
        }
        let total = (1u64 << n) as f64;
        let min_p = 1.0 / total;
        return Some(Tails::new(
            up as f64 / total,
            down as f64 / total,
            true,
            min_p,
            t_obs,
        ));
    }
    let mut rng = Rng::new(seed);
    for _ in 0..resamples {
        let mut bits = 0u64;
        for (i, (yi, &xi)) in y.iter_mut().zip(&x).enumerate() {
            if i % 64 == 0 {
                bits = rng.next_u64();
            }
            *yi = if bits & 1 == 1 { -xi } else { xi };
            bits >>= 1;
        }
        count(&y);
    }
    let denom = f64::from(resamples) + 1.0;
    Some(Tails::new(
        (1.0 + up as f64) / denom,
        (1.0 + down as f64) / denom,
        false,
        1.0 / denom,
        t_obs,
    ))
}

/// One p-value of `units` shifted by `shift`, in the direction of
/// `alternative`.
pub fn sign_flip_one(
    units: &PairedUnits,
    shift: f64,
    alternative: Alternative,
    resamples: u32,
    seed: u64,
) -> Option<PermutationTest> {
    sign_flip(units, shift, resamples, seed).map(|tails| tails.one(alternative))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_statistic_is_studentized_and_signed_when_se_is_zero() {
        let ones = [1.0, 1.0];
        assert_eq!(statistic(&[0.5, 0.5, 0.5], &[1.0; 3]), f64::INFINITY);
        assert_eq!(statistic(&[-0.5, -0.5], &ones), f64::NEG_INFINITY);
        assert_eq!(statistic(&[0.0, 0.0], &ones), 0.0);
        // mean 2, sd 1, n 3: se = 1/sqrt(3).
        let t = statistic(&[1.0, 2.0, 3.0], &[1.0; 3]);
        assert!((t - 2.0 * sqrt(3.0)).abs() < 1e-12, "{t}");
    }
}
