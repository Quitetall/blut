// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How many items or seeds would settle a comparison.
//!
//! A verdict passes when every one of its `c` components passes: the targets
//! (one under [`TargetRule::Any`], each under [`TargetRule::All`]) and the
//! guardrails, each once per tested seed under [`Replication::EachSeed`]. So
//! each component gets power `p_c = power^(1/c)`, and is tested at the first,
//! strictest step of Holm's method (`alpha' / k`) for a target and at `gamma'`
//! for a guardrail. The effect is the target's `min_effect` or the guardrail's
//! `margin`; with `K = z_{1-level} + z_{p_c}`:
//!
//! - items, at checkpoint level: `ceil((K * sd_d / effect)^2)` units, at least
//!   the units an exact test needs to reach the level and, when the null is
//!   shifted, [`StatsPolicy::min_units_shifted`];
//! - seeds a side, at config level, with the champion's `m_c` seeds fixed:
//!   `ceil(1 / (D^2/K^2 - 1/m_c)) + ceil(z_{1-level}^2 / 4)` with `D =
//!   effect / sigma_seed`; the second term is Guenther's correction for a t
//!   test sized with z. When `D^2/K^2 <= 1/m_c` no number of arm seeds is
//!   enough: the champion's config needs seeds too, `ceil(2K^2/D^2) +
//!   ceil(z^2/4)` a side. Never fewer than the exact test needs to reach the
//!   level.
//!
//! Under `Any`, the target that needs the fewest is the one to aim at; the
//! largest need over the components is the answer.
//!
//! [`StatsPolicy::min_units_shifted`]: blut_types::experiment::StatsPolicy::min_units_shifted

use blut_types::experiment::{MetricPolicy, MetricRole, MetricSet, Replication, TargetRule};

use crate::holm::first_step_level;
use crate::normal::{ppf, z_upper};
use crate::special::{inv_choose, root};

/// The levels and power each component is planned at.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Levels {
    /// `alpha' = alpha / max_looks / family_size`.
    pub alpha: f64,
    /// `alpha'_c`: a target's level at the first step of Holm's method.
    pub target: f64,
    /// `gamma' = guardrail_alpha / max_looks / family_size`.
    pub guardrail: f64,
    /// The components that must all pass.
    pub components: u32,
    /// `p_c`: the power each needs.
    pub power: f64,
}

impl Levels {
    /// The levels of `set` for an arm in a family of `family_size`, tested on
    /// `tested_seeds` checkpoints (more than one only under
    /// [`Replication::EachSeed`] at checkpoint level).
    pub fn new(set: &MetricSet, family_size: u32, tested_seeds: u32) -> Self {
        let stats = &set.stats;
        let per = f64::from(stats.max_looks.max(1)) * f64::from(family_size.max(1));
        let alpha = stats.alpha / per;
        let guardrail = stats.guardrail_alpha / per;
        let k = count(set, MetricRole::Target);
        let targets = match stats.target_rule {
            TargetRule::Any => k.min(1),
            _ => k,
        };
        let components = (targets + count(set, MetricRole::Guardrail)) * tested_seeds.max(1);
        Self {
            alpha,
            target: first_step_level(alpha, k as usize, stats.target_rule),
            guardrail,
            components: components.max(1),
            power: root(stats.power, components.max(1)),
        }
    }

    /// The number of checkpoints a checkpoint-level verdict of an arm with
    /// `declared_seeds` tests under `replication`.
    pub fn tested_seeds(replication: Replication, declared_seeds: usize) -> u32 {
        match replication {
            Replication::EachSeed => u32::try_from(declared_seeds).unwrap_or(u32::MAX),
            _ => 1,
        }
    }
}

fn count(set: &MetricSet, role: MetricRole) -> u32 {
    set.metrics.iter().filter(|m| m.role == role).count() as u32
}

/// The effect a metric's test is sized for, and the level it is tested at.
/// `None` for a cost or information metric, and for a zero effect, which no
/// sample size can show.
pub fn component(policy: &MetricPolicy, levels: &Levels) -> Option<(f64, f64)> {
    let (effect, level) = match policy.role {
        MetricRole::Target => (policy.min_effect.unwrap_or(0.0), levels.target),
        MetricRole::Guardrail => (policy.margin.unwrap_or(0.0), levels.guardrail),
        _ => return None,
    };
    (effect > 0.0 && effect.is_finite()).then_some((effect, level))
}

/// `ceil(((z_{1-alpha} + z_power) * sd / effect)^2)` units.
pub fn units_for(effect: f64, sd: f64, alpha: f64, power: f64) -> Option<u64> {
    if !(effect > 0.0 && sd.is_finite() && sd >= 0.0) {
        return None;
    }
    let k = z_upper(alpha) + ppf(power);
    let n = (k * sd / effect) * (k * sd / effect);
    n.is_finite().then(|| n.ceil() as u64)
}

/// The fewest units whose exact smallest p-value, `2^-units`, is at most
/// `alpha`.
pub fn exact_floor_units(alpha: f64) -> u64 {
    let mut units = 0u64;
    let mut p = 1.0;
    while p > alpha && units < 64 {
        p /= 2.0;
        units += 1;
    }
    units
}

/// What [`seeds_for`] found.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedSize {
    /// This many arm seeds, with the champion's seeds as they are.
    Arm(u32),
    /// No number of arm seeds is enough: both sides need this many.
    ReplicateChampion(u32),
}

/// The seeds the arm needs against `champion_seeds` seeds of the champion's
/// config, to show `effect` with per-seed standard deviation `sigma` at
/// level `alpha` with power `power`. `None` when it cannot be computed.
pub fn seeds_for(
    effect: f64,
    sigma: f64,
    alpha: f64,
    power: f64,
    champion_seeds: u32,
) -> Option<SeedSize> {
    if !(effect > 0.0 && sigma.is_finite() && sigma >= 0.0) {
        return None;
    }
    let z = z_upper(alpha);
    let k = z + ppf(power);
    let guenther = (z * z / 4.0).ceil() as u32;
    if sigma == 0.0 {
        return Some(SeedSize::Arm(exact_floor_seeds(alpha, champion_seeds)));
    }
    let delta = effect / sigma;
    let room = delta * delta / (k * k) - 1.0 / f64::from(champion_seeds.max(1));
    if champion_seeds == 0 || room <= 0.0 {
        let equal = (2.0 * k * k / (delta * delta)).ceil();
        let equal = to_u32(equal)?.saturating_add(guenther);
        let floor = exact_floor_seeds(alpha, equal);
        return Some(SeedSize::ReplicateChampion(equal.max(floor).max(2)));
    }
    let n = to_u32((1.0 / room).ceil())?.saturating_add(guenther);
    Some(SeedSize::Arm(
        n.max(exact_floor_seeds(alpha, champion_seeds)),
    ))
}

fn to_u32(x: f64) -> Option<u32> {
    (x.is_finite() && x >= 0.0 && x <= f64::from(u32::MAX)).then_some(x as u32)
}

/// The fewest arm seeds, at least 2, whose exact smallest p-value against
/// `champion_seeds` seeds, `1 / C(n + m, n)`, is at most `alpha`.
pub fn exact_floor_seeds(alpha: f64, champion_seeds: u32) -> u32 {
    let m = u64::from(champion_seeds);
    let mut n: u64 = 2;
    while n < 100_000 && inv_choose(n + m, n) > alpha {
        n += 1;
    }
    n as u32
}

/// The test items a checkpoint-level verdict of `set` needs. `scale(policy)`
/// gives a metric's standard deviation per unit and its items per unit; the
/// engine estimates both from the data, a simulation passes the truth.
pub fn checkpoint_items(
    set: &MetricSet,
    levels: &Levels,
    scale: impl Fn(&MetricPolicy) -> Option<(f64, f64)>,
) -> Option<u64> {
    let need = |policy: &MetricPolicy| -> Option<u64> {
        let (effect, level) = component(policy, levels)?;
        let (sd, items_per_unit) = scale(policy)?;
        let units = units_for(effect, sd, level, levels.power)?
            .max(exact_floor_units(level))
            .max(u64::from(set.stats.min_units_shifted));
        let items = (units as f64 * items_per_unit.max(1.0)).ceil();
        (items.is_finite() && items < u64::MAX as f64).then_some(items as u64)
    };
    combine(set, need)
}

/// What a config-level verdict needs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SeedNeeds {
    /// Seeds of the arm.
    pub per_arm: Option<u32>,
    /// Seeds of the champion's config, when the arm alone cannot be enough.
    pub champion: Option<u32>,
}

/// The seeds a config-level verdict of `set` needs, with `champion_seeds`
/// seeds of the champion's config. `sigma(policy)` is a metric's standard
/// deviation over seeds.
pub fn config_seeds(
    set: &MetricSet,
    levels: &Levels,
    champion_seeds: u32,
    sigma: impl Fn(&MetricPolicy) -> Option<f64>,
) -> SeedNeeds {
    let sizes: Vec<(MetricRole, SeedSize)> = set
        .metrics
        .iter()
        .filter_map(|policy| {
            let (effect, level) = component(policy, levels)?;
            let size = seeds_for(effect, sigma(policy)?, level, levels.power, champion_seeds)?;
            Some((policy.role, size))
        })
        .collect();
    let replicate = sizes
        .iter()
        .filter_map(|(_, s)| match s {
            SeedSize::ReplicateChampion(n) => Some(*n),
            _ => None,
        })
        .max();
    let per_arm = {
        let arm = |role: MetricRole| {
            sizes
                .iter()
                .filter(move |(r, _)| *r == role)
                .map(|(_, s)| match s {
                    SeedSize::Arm(n) | SeedSize::ReplicateChampion(n) => *n,
                })
        };
        let targets: Vec<u32> = arm(MetricRole::Target).collect();
        let target = match set.stats.target_rule {
            TargetRule::Any => targets.iter().copied().min(),
            _ => targets.iter().copied().max(),
        };
        target.into_iter().chain(arm(MetricRole::Guardrail)).max()
    };
    SeedNeeds {
        per_arm: per_arm.map(|n| n.max(replicate.unwrap_or(0))),
        champion: replicate,
    }
}

/// The need of the components of `set`: under `Any` the smallest over the
/// targets, under `All` the largest; then the largest with the guardrails.
fn combine(set: &MetricSet, need: impl Fn(&MetricPolicy) -> Option<u64>) -> Option<u64> {
    let of = |role: MetricRole| {
        set.metrics
            .iter()
            .filter(move |m| m.role == role)
            .filter_map(&need)
    };
    let target = match set.stats.target_rule {
        TargetRule::Any => of(MetricRole::Target).min(),
        _ => of(MetricRole::Target).max(),
    };
    target.into_iter().chain(of(MetricRole::Guardrail)).max()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exact_floors_match_the_smallest_p_values() {
        assert_eq!(exact_floor_units(0.05), 5);
        assert_eq!(exact_floor_units(0.025), 6);
        // 1/C(7,3) = 1/35 <= 0.05 < 1/C(6,2) = 1/15.
        assert_eq!(exact_floor_seeds(0.05, 4), 3);
        // 1/C(8,4) = 1/70 <= 0.025 < 1/C(7,3) = 1/35.
        assert_eq!(exact_floor_seeds(0.025, 4), 4);
    }

    #[test]
    fn a_large_effect_needs_few_items_and_a_zero_effect_none() {
        assert_eq!(units_for(1.0, 0.0, 0.05, 0.8), Some(0));
        // (1.6449 + 0.8416)^2 = 6.18.
        assert_eq!(units_for(1.0, 1.0, 0.05, 0.8), Some(7));
        assert_eq!(units_for(0.0, 1.0, 0.05, 0.8), None);
    }

    #[test]
    fn a_noisy_champion_needs_seeds_of_its_own() {
        // D = 2, K = 2.4865: 1/(0.647 - 0.25) = 2.52 -> 3, + 1.
        assert_eq!(seeds_for(1.0, 0.5, 0.05, 0.8, 4), Some(SeedSize::Arm(4)));
        // D = 1: 1/6.18 < 1/4, so both sides need ceil(2 * 6.18) + 1 = 14.
        assert_eq!(
            seeds_for(0.5, 0.5, 0.05, 0.8, 4),
            Some(SeedSize::ReplicateChampion(14))
        );
    }
}
