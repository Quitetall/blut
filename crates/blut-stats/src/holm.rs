// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Holm's step-down adjustment for several targets.
//!
//! Under [`TargetRule::Any`] one winning target is enough, so the targets share
//! the error rate: their p-values are adjusted with Holm's method. Under
//! [`TargetRule::All`] every target must win, an intersection-union test, which
//! needs no adjustment.

use blut_types::experiment::TargetRule;

/// Holm's adjusted p-values, in the order of `p`.
///
/// Sorted ascending (ties keep their order), the `j`-th smallest of `k` becomes
/// `max_{i <= j} min(1, (k - i) * p_(i))`, counting from 0: monotone in the
/// sorted order and never above 1.
pub fn holm(p: &[f64]) -> Vec<f64> {
    let k = p.len();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
    let mut adjusted = vec![0.0; k];
    let mut running: f64 = 0.0;
    for (rank, &index) in order.iter().enumerate() {
        let scaled = ((k - rank) as f64 * p[index]).min(1.0);
        running = running.max(scaled);
        adjusted[index] = running;
    }
    adjusted
}

/// The adjusted p-values under `rule`: Holm's under `Any`, `p` itself under
/// `All` and under any rule this version does not know.
pub fn adjust(p: &[f64], rule: TargetRule) -> Vec<f64> {
    match rule {
        TargetRule::Any => holm(p),
        _ => p.to_vec(),
    }
}

/// The level of the first, strictest step of Holm's method over `k` targets:
/// `alpha / k` under `Any`, `alpha` under `All`.
pub fn first_step_level(alpha: f64, k: usize, rule: TargetRule) -> f64 {
    match rule {
        TargetRule::Any if k > 1 => alpha / k as f64,
        _ => alpha,
    }
}
