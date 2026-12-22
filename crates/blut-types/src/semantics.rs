// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stage semantics for the general runner (#137, docs/GENERAL_RUNNER.md).
//!
//! A stage declares whether its output is a function of its inputs
//! ([`Determinism`]), what running it does to the world ([`Effect`]) and
//! whether a failed run can leave partial results behind ([`Partiality`]).
//!
//! Who reads what:
//! - the plan optimizer (dag_opt) reads [`StageSemantics::is_pure`]: only pure
//!   stages are pruned, fused, speculated or pipelined;
//! - durable resume after a reboot (P142-durable) reads
//!   [`StageSemantics::may_rerun`];
//! - `determinism` must agree with the engine's `Stage::DETERMINISTIC`,
//!   because the downstream cache identity (`compute_logical_output_hash` in
//!   the executor) keys on `DETERMINISTIC`: a deterministic stage passes on
//!   its output content hash, a nondeterministic one a fingerprint that folds
//!   its canonical args (and so its cache extras). A stage that sets
//!   `SEMANTICS` sets `DETERMINISTIC` to
//!   [`Determinism::is_reproducible`];
//! - the executor reads [`Determinism::Seeded`]: it hands a seeded stage the
//!   seed its plan was bound to (`CompiledPlan::with_seed`) and folds that
//!   seed into the stage's cache key, so two seeds are two cache entries.

use serde::{Deserialize, Serialize};

/// Whether a stage's output is a function of its inputs.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Determinism {
    /// Same inputs, same output bytes.
    Deterministic,
    /// Same inputs and the same seed, same output bytes. The executor gives
    /// the stage its seed and keys the stage's cache entry on it; a run with
    /// no seed bound keys the stage as [`Deterministic`](Self::Deterministic),
    /// and the stage then uses a fixed seed of its own.
    Seeded,
    /// The output may differ between runs.
    Nondeterministic,
}

impl Determinism {
    /// Whether the output bytes are a function of the stage's cache key:
    /// true for [`Deterministic`](Self::Deterministic) and
    /// [`Seeded`](Self::Seeded), whose seed is part of that key. A stage's
    /// `Stage::DETERMINISTIC` equals this.
    pub const fn is_reproducible(self) -> bool {
        match self {
            Self::Deterministic | Self::Seeded => true,
            Self::Nondeterministic => false,
        }
    }

    /// Whether the executor binds a seed to the stage and keys on it.
    pub const fn is_seeded(self) -> bool {
        matches!(self, Self::Seeded)
    }
}

/// What running a stage does outside its own output.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// No effect outside the output; may be pruned, fused or run speculatively.
    Pure,
    /// Has effects, but running it twice is the same as once.
    Idempotent,
    /// Has effects and may run more than once (for example after a crash).
    AtLeastOnce,
    /// Must never run twice.
    AtMostOnce,
}

/// Whether a failed run can leave partial results behind.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Partiality {
    /// All or nothing.
    Atomic,
    /// A failed run may leave partial results.
    Partial,
}

/// A stage's declared semantics.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StageSemantics {
    /// Output determinism.
    pub determinism: Determinism,
    /// Effects of running the stage.
    pub effect: Effect,
    /// Failure partiality.
    pub partiality: Partiality,
}

impl StageSemantics {
    /// Semantics from their three parts.
    pub const fn new(determinism: Determinism, effect: Effect, partiality: Partiality) -> Self {
        Self {
            determinism,
            effect,
            partiality,
        }
    }

    /// The default for a host command: nondeterministic, at-least-once, atomic.
    pub const COMMAND_DEFAULT: Self = Self::new(
        Determinism::Nondeterministic,
        Effect::AtLeastOnce,
        Partiality::Atomic,
    );

    /// Today's meaning of `Stage::DETERMINISTIC` for a stage that declares no
    /// semantics: pure and atomic, deterministic or not as the flag says.
    pub const fn legacy(deterministic: bool) -> Self {
        let determinism = if deterministic {
            Determinism::Deterministic
        } else {
            Determinism::Nondeterministic
        };
        Self::new(determinism, Effect::Pure, Partiality::Atomic)
    }

    /// The stage has no effects outside its output.
    pub const fn is_pure(&self) -> bool {
        matches!(self.effect, Effect::Pure)
    }

    /// The stage may be run again (after a crash or a reboot).
    pub const fn may_rerun(&self) -> bool {
        !matches!(self.effect, Effect::AtMostOnce)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truth_table() {
        let rows = [
            (Effect::Pure, true, true),
            (Effect::Idempotent, false, true),
            (Effect::AtLeastOnce, false, true),
            (Effect::AtMostOnce, false, false),
        ];
        for (effect, pure, rerun) in rows {
            for det in [
                Determinism::Deterministic,
                Determinism::Seeded,
                Determinism::Nondeterministic,
            ] {
                for part in [Partiality::Atomic, Partiality::Partial] {
                    let s = StageSemantics::new(det, effect, part);
                    assert_eq!(s.is_pure(), pure, "{s:?}");
                    assert_eq!(s.may_rerun(), rerun, "{s:?}");
                }
            }
        }
    }

    #[test]
    fn constants() {
        let c = StageSemantics::COMMAND_DEFAULT;
        assert_eq!(c.determinism, Determinism::Nondeterministic);
        assert_eq!(c.effect, Effect::AtLeastOnce);
        assert_eq!(c.partiality, Partiality::Atomic);
        assert!(!c.is_pure());
        let l = StageSemantics::legacy(true);
        assert_eq!(l.determinism, Determinism::Deterministic);
        assert!(l.is_pure());
        assert_eq!(
            StageSemantics::legacy(false).determinism,
            Determinism::Nondeterministic
        );
        assert_eq!(
            serde_json::to_string(&Effect::AtLeastOnce).unwrap(),
            "\"at_least_once\""
        );
    }

    #[test]
    fn seeded_is_reproducible_and_the_only_seeded_determinism() {
        let rows = [
            (Determinism::Deterministic, true, false, "\"deterministic\""),
            (Determinism::Seeded, true, true, "\"seeded\""),
            (
                Determinism::Nondeterministic,
                false,
                false,
                "\"nondeterministic\"",
            ),
        ];
        for (det, reproducible, seeded, wire) in rows {
            assert_eq!(det.is_reproducible(), reproducible, "{det:?}");
            assert_eq!(det.is_seeded(), seeded, "{det:?}");
            assert_eq!(serde_json::to_string(&det).unwrap(), wire);
            assert_eq!(serde_json::from_str::<Determinism>(wire).unwrap(), det);
        }
    }
}
