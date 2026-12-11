// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Champion vs challenger experiments: the wire types (docs/EXPERIMENTS.md).
//!
//! An experiment trains variants of a current best model (the champion),
//! scores them on one pinned suite and records a verdict. This module holds
//! what those steps exchange and persist, and no behaviour beyond names and
//! defaults:
//!
//! - [`spec`]: what a person declares, `experiment.toml` and the arm files;
//! - [`score`]: scorecards and verdicts;
//! - [`champion`]: the champion and how it changed;
//! - [`trial`]: one arm trained with one seed, and its jobs;
//! - [`preflight`]: the check of an arm before its first trial;
//! - [`record`]: the lines of `exp-ledger.jsonl`;
//! - [`mod@headline`]: the one sentence that states a verdict;
//! - [`view`]: the board and the curves.
//!
//! Conventions: every type is `#[non_exhaustive]` and is built with a
//! constructor and `with_*` methods. An optional or empty field is left out of
//! the JSON and defaults when absent, and a reader ignores fields it does not
//! know, so a later version can add one. An enum variant without data is a
//! plain string. Seeds are `u64` and at most `i64::MAX` ([`is_valid_seed`]).
//!
//! wasm32-safe: no filesystem, clocks or threads.

pub mod champion;
pub mod headline;
pub mod preflight;
pub mod record;
pub mod score;
pub mod spec;
pub mod trial;
pub mod view;

pub use champion::*;
pub use headline::*;
pub use preflight::*;
pub use record::*;
pub use score::*;
pub use spec::*;
pub use trial::*;

/// Schema tag of `experiment.toml`.
pub const EXPERIMENT_SCHEMA: &str = "blut.experiment/v1";
/// Schema tag of an arm file.
pub const ARM_SCHEMA: &str = "blut.arm/v1";
/// Schema tag of every line of `exp-ledger.jsonl`.
pub const EXP_LEDGER_SCHEMA: &str = "blut.exp-ledger/v1";
/// Schema tag of a [`Scorecard`].
pub const SCORECARD_SCHEMA: &str = "blut.scorecard/v2";
/// The key under `EvalReport.metrics` that holds a [`ScorecardBlock`].
pub const SCORECARD_BLOCK_KEY: &str = "blut.scorecard";
/// Schema tag of a [`ScorecardBlock`] (docs/SCORECARD.md).
pub const SCORECARD_BLOCK_SCHEMA: &str = "blut.scorecard-block/v1";
/// Format tag of an items file, one [`ItemLine`] per line.
pub const ITEMS_FORMAT: &str = "blut.items/v1";
/// Schema tag of an [`ExpVerdict`].
pub const VERDICT_SCHEMA: &str = "blut.exp-verdict/v1";
/// Schema tag of a [`TrialMarker`] (`<job>/trial.json`).
pub const TRIAL_MARKER_SCHEMA: &str = "blut.exp.trial/v1";
/// Schema tag of a [`ResolvedArm`].
pub const RESOLVED_ARM_SCHEMA: &str = "blut.arm-resolved/v1";

/// The alias an experiment's current best model has.
pub const CHAMPION_ALIAS: &str = "champion";
/// What every arm alias starts with: `arm.<arm>` and `arm.<arm>.s<seed>`.
pub const ARM_ALIAS_PREFIX: &str = "arm.";
/// Arm names that are this, or start with this and a `-`, belong to the
/// engine ([`is_valid_arm_name`]).
pub const RESERVED_ARM_PREFIX: &str = "champion";
/// The engine's arm that `exp champion set --train` trains.
pub const BOOTSTRAP_ARM: &str = "champion-0";
/// The comparability key that holds the code identity of the eval job.
pub const EVAL_CODE_KEY: &str = "blut.eval_code";

/// The lowest trial priority.
pub const PRIORITY_MIN: i8 = -8;
/// The highest trial priority.
pub const PRIORITY_MAX: i8 = 8;

/// The hex digits of a config fingerprint that name its replicate arm.
const REPLICATE_FP_DIGITS: usize = 12;

/// Whether `name` can name an experiment: 1 to 64 of `A-Z a-z 0-9 _ -`.
///
/// There is no `.`, so `<exp>.<arm>.s<seed>` splits in one way.
pub fn is_valid_exp_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Whether a person can name an arm `name`: a lower-case letter or digit, then
/// up to 62 of `a-z 0-9 -`. `champion` and every name that starts with
/// `champion-` are refused: only the engine creates those.
pub fn is_valid_arm_name(name: &str) -> bool {
    is_arm_name(name) && !is_reserved_arm_name(name)
}

/// The arm name grammar, the engine's own names included.
fn is_arm_name(name: &str) -> bool {
    (1..=63).contains(&name.len())
        && !name.starts_with('-')
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Whether `name` belongs to the engine ([`BOOTSTRAP_ARM`],
/// [`replicate_arm_name`] and whatever comes later under that prefix).
pub fn is_reserved_arm_name(name: &str) -> bool {
    name.strip_prefix(RESERVED_ARM_PREFIX)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('-'))
}

/// Whether `seed` can be recorded: the run ledger stores seeds as `i64`.
pub fn is_valid_seed(seed: u64) -> bool {
    i64::try_from(seed).is_ok()
}

/// `arm.<arm>`: the alias of the arm's first declared seed.
pub fn arm_alias(arm: &str) -> String {
    format!("{ARM_ALIAS_PREFIX}{arm}")
}

/// `arm.<arm>.s<seed>`: the alias of one seed of the arm.
pub fn arm_seed_alias(arm: &str, seed: u64) -> String {
    format!("{ARM_ALIAS_PREFIX}{arm}.s{seed}")
}

/// `<exp>.<arm>.s<seed>`: the id of one trial.
pub fn trial_id(exp: &str, arm: &str, seed: u64) -> String {
    format!("{exp}.{arm}.s{seed}")
}

/// The experiment, arm and seed of a [`trial_id`]. `None` for anything that
/// function could not have made from valid names and a valid seed.
pub fn parse_trial_id(id: &str) -> Option<(&str, &str, u64)> {
    let mut parts = id.split('.');
    let (exp, arm, seed) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || !is_valid_exp_name(exp) || !is_arm_name(arm) {
        return None;
    }
    let digits = seed.strip_prefix('s')?;
    let seed: u64 = digits.parse().ok()?;
    // `u64::from_str` also takes `+7` and `007`, which are other spellings.
    (seed.to_string() == digits && is_valid_seed(seed)).then_some((exp, arm, seed))
}

/// `champion-r-<first 12 hex digits>`: the arm that replicates the champion
/// config `config_fingerprint`.
///
/// Each champion config has its own, so once the champion has moved to a new
/// config, replication never trains the old one.
pub fn replicate_arm_name(config_fingerprint: &str) -> String {
    let hex = config_fingerprint
        .strip_prefix("sha256:")
        .unwrap_or(config_fingerprint);
    let digits: String = hex
        .chars()
        .filter(char::is_ascii_hexdigit)
        .take(REPLICATE_FP_DIGITS)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    format!("{RESERVED_ARM_PREFIX}-r-{digits}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experiment_names() {
        let longest = "x".repeat(64);
        for ok in ["digits", "Codec_E1", "a-b", "7", longest.as_str()] {
            assert!(is_valid_exp_name(ok), "{ok}");
        }
        let too_long = "x".repeat(65);
        for bad in ["", "a.b", "a b", "a/b", "é", too_long.as_str()] {
            assert!(!is_valid_exp_name(bad), "{bad}");
        }
    }

    #[test]
    fn arm_names_refuse_the_engines_own() {
        let longest = "x".repeat(63);
        for ok in ["conv", "lr-3e-4", "0", "championship", longest.as_str()] {
            assert!(is_valid_arm_name(ok), "{ok}");
        }
        let too_long = "x".repeat(64);
        for bad in [
            "",
            "-a",
            "Conv",
            "a_b",
            "a.b",
            "champion",
            "champion-",
            "champion-0",
            "champion-r-0a1b",
            too_long.as_str(),
        ] {
            assert!(!is_valid_arm_name(bad), "{bad}");
        }
        assert!(is_reserved_arm_name(BOOTSTRAP_ARM));
        assert!(is_reserved_arm_name(&replicate_arm_name(&"ab".repeat(32))));
        assert!(!is_reserved_arm_name("championship"));
    }

    #[test]
    fn seeds_fit_the_run_ledger() {
        assert!(is_valid_seed(0));
        assert!(is_valid_seed(i64::MAX as u64));
        assert!(!is_valid_seed(i64::MAX as u64 + 1));
    }

    #[test]
    fn aliases_and_trial_ids() {
        assert_eq!(arm_alias("conv"), "arm.conv");
        assert_eq!(arm_seed_alias("conv", 3), "arm.conv.s3");
        assert_eq!(trial_id("digits", "conv", 3), "digits.conv.s3");
    }

    #[test]
    fn trial_ids_parse_back_and_nothing_else_does() {
        for (exp, arm, seed) in [
            ("digits", "conv", 0),
            ("Codec_E1", "champion-0", 7),
            ("a-b", "champion-r-0a1b2c3d4e5f", i64::MAX as u64),
        ] {
            let id = trial_id(exp, arm, seed);
            assert_eq!(parse_trial_id(&id), Some((exp, arm, seed)), "{id}");
        }
        for bad in [
            "",
            "digits",
            "digits.conv",
            "digits.conv.3",
            "digits.conv.s",
            "digits.conv.s03",
            "digits.conv.s+3",
            "digits.conv.s-3",
            "digits.conv.s3.x",
            "digits.Conv.s3",
            ".conv.s3",
            "digits.conv.s9223372036854775808",
            "digits.conv.s99999999999999999999",
        ] {
            assert_eq!(parse_trial_id(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_replicate_arm_follows_the_config() {
        let a = "0A1b2c3d4e5f".to_string() + &"0".repeat(52);
        assert_eq!(replicate_arm_name(&a), "champion-r-0a1b2c3d4e5f");
        assert_eq!(
            replicate_arm_name(&format!("sha256:{a}")),
            replicate_arm_name(&a)
        );
        assert_ne!(replicate_arm_name(&a), replicate_arm_name(&"f".repeat(64)));
    }
}
