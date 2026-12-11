// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The comparison engine behind `blut exp` verdicts.
//!
//! It takes the metric policy, the champion's and the challenger's scorecards
//! with their per-item scores, and says whether the challenger is better
//! ([`evaluate`]). It does no I/O and reads no clock and no environment.
//!
//! A recorded verdict names the [`ALGO`] that computed it and can be computed
//! again, so a change to any number this crate returns for the same input
//! changes [`ALGO`]. The same input gives the same bits on every platform:
//! transcendental functions come from `libm` ([`special`]), every sum runs in
//! a fixed order, and the random streams are seeded from the policy
//! ([`rng`]).
//!
//! - [`paired`]: two checkpoints over the same items (checkpoint level);
//! - [`seeds`]: two configs over their seeds (config level);
//! - [`holm`], [`bootstrap`], [`needs`]: adjustment, intervals, sample sizes;
//! - [`decide`]: from the tests to a [`Decision`](blut_types::experiment::Decision).
//!
//! docs/EXPERIMENTS.md §9 (EX-stats) says what each test means and when it
//! applies.

#![forbid(unsafe_code)]

pub mod bootstrap;
pub mod decide;
pub mod evidence;
pub mod holm;
pub mod items;
pub mod needs;
pub mod normal;
pub mod paired;
pub mod rng;
pub mod seeds;
pub mod special;

#[cfg(test)]
mod calibration;

pub use decide::{Evaluation, evaluate};
pub use evidence::{ArmEvidence, ChampionEvidence, SeedEvidence, SeedOutcome};
pub use items::ItemTable;
pub use seeds::seed_permutation;

/// The version of the statistics, recorded in every verdict.
pub const ALGO: &str = "blut.exp.stats/v1";

/// Which way a one-sided test looks.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Alternative {
    /// The statistic is larger than the null says.
    Greater,
    /// It is smaller.
    Less,
}

/// The result of one one-sided permutation test.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PermutationTest {
    /// The p-value. Never 0.
    pub p: f64,
    /// Every assignment was counted; else a Monte Carlo sample.
    pub exact: bool,
    /// The smallest p-value this test can give.
    pub min_p: f64,
    /// The observed statistic.
    pub statistic: f64,
}

impl PermutationTest {
    /// A result with p-value `p`.
    pub fn new(p: f64, exact: bool, min_p: f64, statistic: f64) -> Self {
        Self {
            p,
            exact,
            min_p,
            statistic,
        }
    }
}

/// Both one-sided p-values of one permutation pass.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tails {
    /// For [`Alternative::Greater`].
    pub greater: f64,
    /// For [`Alternative::Less`].
    pub less: f64,
    /// Every assignment was counted.
    pub exact: bool,
    /// The smallest p-value either can be.
    pub min_p: f64,
    /// The observed statistic.
    pub statistic: f64,
}

impl Tails {
    /// Both p-values of one pass.
    pub fn new(greater: f64, less: f64, exact: bool, min_p: f64, statistic: f64) -> Self {
        Self {
            greater,
            less,
            exact,
            min_p,
            statistic,
        }
    }

    /// The test in the direction of `alternative`.
    pub fn one(&self, alternative: Alternative) -> PermutationTest {
        let p = match alternative {
            Alternative::Greater => self.greater,
            Alternative::Less => self.less,
        };
        PermutationTest::new(p, self.exact, self.min_p, self.statistic)
    }
}

/// Why a comparison cannot be computed at all. A comparison that can be
/// computed but says "not comparable" or "cannot tell" is an
/// [`Evaluation`], not an error.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatsError {
    /// An items file is malformed.
    Items {
        /// Its line, from 1.
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// The metric policy cannot be tested.
    Policy(String),
    /// The evidence is inconsistent, such as a seed listed twice.
    Evidence(String),
    /// A test was called with input it cannot use.
    Input(String),
}

impl StatsError {
    pub(crate) fn items(line: usize, reason: impl Into<String>) -> Self {
        Self::Items {
            line,
            reason: reason.into(),
        }
    }

    pub(crate) fn input(reason: impl Into<String>) -> Self {
        Self::Input(reason.into())
    }
}

impl std::fmt::Display for StatsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StatsError::Items { line, reason } => write!(f, "items file, line {line}: {reason}"),
            StatsError::Policy(reason) => write!(f, "metric policy: {reason}"),
            StatsError::Evidence(reason) => write!(f, "evidence: {reason}"),
            StatsError::Input(reason) => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for StatsError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_algorithm_is_named_and_versioned() {
        let (name, version) = ALGO.split_once('/').expect("a name and a version");
        assert_eq!(name, "blut.exp.stats");
        assert!(
            version
                .strip_prefix('v')
                .is_some_and(|n| n.parse::<u32>().is_ok())
        );
    }
}
