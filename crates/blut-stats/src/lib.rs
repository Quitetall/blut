// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The comparison engine behind `blut exp` verdicts.
//!
//! It takes the metric policy, the champion's and the challenger's scorecards
//! with their per-item scores, and says whether the challenger is better. It
//! does no I/O and reads no clock and no environment.
//!
//! A recorded verdict names the [`ALGO`] that computed it and can be computed
//! again, so a change to any number this crate returns for the same input
//! changes [`ALGO`].
//!
//! Owned by package EX-stats (docs/EXPERIMENTS.md §8), which writes the
//! modules; they are empty until then.

#![forbid(unsafe_code)]

pub mod bootstrap;
pub mod decide;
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

/// The version of the statistics, recorded in every verdict.
pub const ALGO: &str = "blut.exp.stats/v1";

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
