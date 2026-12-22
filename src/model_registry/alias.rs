// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What an alias is, and so who may move it.

use super::*;

// ── experiments: reserved aliases (0.4, D2 and D3) ───────────────────────────

/// What an alias is, and so who may move it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasClass {
    /// `blut model promote` and `rollback` move it, such as `candidate`.
    Open,
    /// Open, but a promotion needs a passing gate, such as `prod`.
    Governed,
    /// `champion`. Only `blut exp` moves it ([`promote_champion`],
    /// [`rollback_champion`]).
    Champion,
    /// `arm.<arm>` (`seed` is `None`) or `arm.<arm>.s<seed>`. Only `blut exp`
    /// moves it ([`register_arm_model`]).
    Arm {
        /// The arm.
        arm: String,
        /// The seed, for `arm.<arm>.s<seed>`.
        seed: Option<u64>,
    },
}

impl AliasClass {
    /// Whether only `blut exp` may move it.
    pub fn is_reserved(&self) -> bool {
        matches!(self, AliasClass::Champion | AliasClass::Arm { .. })
    }
}

/// The class of `alias`, given the `governed` set. `champion` and the
/// `arm.` prefix are reserved whatever `governed` says; an alias under that
/// prefix that is not `arm.<arm>` or `arm.<arm>.s<seed>` (a valid arm name, a
/// seed of at most `i64::MAX` in its plain spelling) is an error.
pub fn classify_alias(alias: &str, governed: &[&str]) -> Result<AliasClass> {
    if alias == CHAMPION_ALIAS {
        return Ok(AliasClass::Champion);
    }
    if let Some(rest) = alias.strip_prefix(ARM_ALIAS_PREFIX) {
        return parse_arm_alias(rest).ok_or_else(|| {
            TrainError::other(format!(
                "'{alias}' is not an arm alias: `{ARM_ALIAS_PREFIX}` is reserved for \
                 `{ARM_ALIAS_PREFIX}<arm>` and `{ARM_ALIAS_PREFIX}<arm>.s<seed>`"
            ))
        });
    }
    Ok(if is_governed(alias, governed) {
        AliasClass::Governed
    } else {
        AliasClass::Open
    })
}

/// `<arm>` or `<arm>.s<seed>` after the `arm.` prefix.
fn parse_arm_alias(rest: &str) -> Option<AliasClass> {
    let (arm, seed) = match rest.split_once('.') {
        None => (rest, None),
        Some((arm, tail)) => {
            let digits = tail.strip_prefix('s')?;
            let seed: u64 = digits.parse().ok()?;
            // `u64::from_str` also takes `+7` and `007`, other spellings.
            if seed.to_string() != digits || !is_valid_seed(seed) {
                return None;
            }
            (arm, Some(seed))
        }
    };
    is_arm_name(arm).then(|| AliasClass::Arm {
        arm: arm.to_string(),
        seed,
    })
}

/// The arm-name grammar, the engine's own `champion-…` arms included.
/// blut-types keeps it private; [`parse_trial_id`] applies it.
pub(super) fn is_arm_name(arm: &str) -> bool {
    parse_trial_id(&trial_id("x", arm, 0)).is_some()
}

/// Refuse a reserved alias in a verb of `blut model`.
pub(super) fn refuse_reserved(verb: &str, alias: &str, governed: &[&str]) -> Result<()> {
    let refusal = |why: String| {
        TrainError::other(format!(
            "{verb} refused — {why}; only `blut exp promote|rollback` moves it"
        ))
    };
    match classify_alias(alias, governed) {
        Ok(class) if class.is_reserved() => Err(refusal(format!(
            "alias '{alias}' is reserved for experiments"
        ))),
        Ok(_) => Ok(()),
        Err(e) => Err(refusal(e.to_string())),
    }
}
