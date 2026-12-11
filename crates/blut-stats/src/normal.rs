// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The normal distribution function and its inverse.
//!
//! - [`cdf`]`(x) = 0.5 * erfc(-x / √2)`;
//! - [`ppf`]: Acklam's rational approximation (relative error below 1.15e-9),
//!   then one Halley step through [`cdf`], which brings it to the accuracy of
//!   `erfc`. Above 0.5 it works on the lower tail, `ppf(p) = -ppf(1 - p)`;
//!   `1 - p` is exact there, and the lower tail keeps its relative accuracy.
//!
//! `tests/normal_golden.rs` checks both against values computed with mpmath
//! (`tests/goldens/normal_ref.txt`).

use crate::special::{SQRT_2, SQRT_2PI, erfc, exp, ln, sqrt};

const A: [f64; 6] = [
    -3.969_683_028_665_376e1,
    2.209_460_984_245_205e2,
    -2.759_285_104_469_687e2,
    1.383_577_518_672_69e2,
    -3.066_479_806_614_716e1,
    2.506_628_277_459_239,
];
const B: [f64; 5] = [
    -5.447_609_879_822_406e1,
    1.615_858_368_580_409e2,
    -1.556_989_798_598_866e2,
    6.680_131_188_771_972e1,
    -1.328_068_155_288_572e1,
];
const C: [f64; 6] = [
    -7.784_894_002_430_293e-3,
    -3.223_964_580_411_365e-1,
    -2.400_758_277_161_838,
    -2.549_671_010_738_403,
    4.374_664_141_464_968,
    2.938_163_982_698_783,
];
const D: [f64; 4] = [
    7.784_695_709_041_462e-3,
    3.224_671_290_700_398e-1,
    2.445_134_137_142_996,
    3.754_408_661_907_416,
];
/// Below this, Acklam's tail approximation applies.
const P_LOW: f64 = 0.024_25;

/// The standard normal distribution function, `P(Z <= x)`.
pub fn cdf(x: f64) -> f64 {
    0.5 * erfc(-x / SQRT_2)
}

/// The standard normal quantile: the `x` with `cdf(x) = p`. `-inf` at 0,
/// `+inf` at 1, NaN outside [0, 1].
pub fn ppf(p: f64) -> f64 {
    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    if p > 0.5 {
        // Exact for p in [0.5, 1] (Sterbenz).
        return -lower(1.0 - p);
    }
    lower(p)
}

/// `ppf(p)` for `0 < p <= 0.5`.
fn lower(p: f64) -> f64 {
    let x = if p < P_LOW {
        let q = sqrt(-2.0 * ln(p));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };
    // One Halley step.
    let e = cdf(x) - p;
    let u = e * SQRT_2PI * exp(x * x / 2.0);
    x - u / (1.0 + x * u / 2.0)
}

/// `z_{1-alpha}`, the one-sided critical value at level `alpha`, computed on
/// the tail so a small `alpha` loses nothing to `1 - alpha`.
pub fn z_upper(alpha: f64) -> f64 {
    -ppf(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_edges_are_infinite_and_the_middle_is_zero() {
        assert_eq!(ppf(0.5), 0.0);
        assert_eq!(ppf(0.0), f64::NEG_INFINITY);
        assert_eq!(ppf(1.0), f64::INFINITY);
        assert!(ppf(1.5).is_nan());
        assert!(ppf(f64::NAN).is_nan());
        assert_eq!(cdf(0.0), 0.5);
    }

    #[test]
    fn the_quantile_inverts_the_distribution_function() {
        for p in [
            1e-10, 1e-4, 0.01, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999,
        ] {
            let back = cdf(ppf(p));
            assert!((back - p).abs() <= 1e-15 + 1e-13 * p, "{p}: {back}");
        }
        // 1 - 0.8 is not 0.2 in binary, so the two differ in the last bits.
        assert!((ppf(0.2) + ppf(0.8)).abs() < 1e-15);
    }
}
