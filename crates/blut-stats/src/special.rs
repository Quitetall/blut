// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `ln`, `exp`, `erfc` and `sqrt` from `libm`. No other module may call the
//! standard library's, whose bits differ between platforms.
//!
//! The standard library's `f64::ln`, `exp` and friends call the platform's math
//! library. A verdict records numbers, so this crate uses only these wrappers
//! over the pure-Rust `libm` crate, and `tests/determinism.rs` fails on any
//! standard-library call in `src/`. Constants are written out here for the same
//! reason; `tests/determinism.rs` checks them against the standard library's.

/// √2.
// Written out, not `f64::consts`: the determinism test bans those in `src/`.
#[allow(clippy::approx_constant)]
pub const SQRT_2: f64 = 1.414_213_562_373_095_1;
/// √(2π), correctly rounded.
pub const SQRT_2PI: f64 = 2.506_628_274_631_000_7;
/// The gap between 1 and the next larger `f64`.
pub const EPSILON: f64 = 2.220_446_049_250_313e-16;
/// 2^-53, the step of a uniform draw in [0, 1).
pub const TWO_POW_M53: f64 = 1.110_223_024_625_156_5e-16;

/// The natural logarithm.
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// `e` raised to `x`.
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// The complementary error function, `1 - erf(x)`.
pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}

/// The square root. Correctly rounded on every platform; it is here so one rule
/// covers every function.
pub fn sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

/// `x` raised to `1 / n`: the power each of `n` tests needs for all of them to
/// pass with probability `x`.
pub fn root(x: f64, n: u32) -> f64 {
    if n <= 1 {
        return x;
    }
    exp(ln(x) / f64::from(n))
}

/// `C(n, k)`, or `None` when it does not fit in a `u64`.
pub fn choose(n: u64, k: u64) -> Option<u64> {
    if k > n {
        return Some(0);
    }
    let k = k.min(n - k);
    let mut c: u128 = 1;
    for i in 0..k {
        // C(n, i + 1) = C(n, i) * (n - i) / (i + 1), an integer at every step.
        c = c.checked_mul(u128::from(n - i))? / u128::from(i + 1);
        if c > u128::from(u64::MAX) {
            return None;
        }
    }
    u64::try_from(c).ok()
}

/// `1 / C(n, k)`: the smallest p-value of an exact permutation test that puts
/// `k` of `n` values on one side. Zero when `C(n, k)` does not fit in a `u64`.
pub fn inv_choose(n: u64, k: u64) -> f64 {
    match choose(n, k) {
        Some(0) => 1.0,
        Some(c) => 1.0 / c as f64,
        None => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomials_are_exact() {
        assert_eq!(choose(6, 3), Some(20));
        assert_eq!(choose(8, 4), Some(70));
        assert_eq!(choose(26, 13), Some(10_400_600));
        assert_eq!(choose(3, 5), Some(0));
        assert_eq!(choose(200, 100), None);
        assert_eq!(inv_choose(6, 3), 1.0 / 20.0);
    }

    #[test]
    fn roots_split_a_power() {
        assert_eq!(root(0.8, 1), 0.8);
        let half = root(0.8, 2);
        assert!((half * half - 0.8).abs() < 1e-15);
    }
}
