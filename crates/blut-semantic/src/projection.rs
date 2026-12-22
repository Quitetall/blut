// SPDX-License-Identifier: AGPL-3.0-or-later
//! The one total mapping from `blut-graph-core`'s semantic contracts onto the
//! engine's own [`blut_types::semantics`].
//!
//! graph-core describes a step with three contracts: [`gc::Determinism`],
//! [`gc::Effect`] and [`gc::Partiality`]. The engine reads its own, coarser
//! [`StageSemantics`]: the optimizer, durable resume and the cache act on it.
//! This module is the only place one becomes the other. Every `match` below
//! names every graph-core variant and has no wildcard arm, so a variant added
//! to graph-core fails to compile here until someone decides what the engine
//! makes of it.
//!
//! | graph-core | engine |
//! |---|---|
//! | `BitExact`, `NumericallyEquivalent` | `Deterministic` |
//! | `Seeded` | `Seeded` (the executor keys the step on its bound seed) |
//! | `Nondeterministic` | `Nondeterministic` |
//! | `Pure`, `Idempotent`, `AtLeastOnce`, `AtMostOnce` | the same effect |
//! | `Transactional` | refused: the engine has no transaction to join |
//! | `Atomic` | `Atomic` |
//! | `ExplicitGaps` | `Partial` |
//!
//! `NumericallyEquivalent` becomes `Deterministic` because the engine has no
//! weaker reproducible class: downstream stages are keyed on the step's output
//! content, exactly as for a bit-exact step. `ExplicitGaps` becomes `Partial`
//! because it is the engine's only non-atomic partiality; the gaps themselves
//! travel inside the output artifact.

use blut_graph_core as gc;
use blut_types::semantics::{self as bt, StageSemantics};

/// The engine determinism a graph-core determinism projects to. Total.
pub const fn project_determinism(determinism: gc::Determinism) -> bt::Determinism {
    match determinism {
        gc::Determinism::BitExact | gc::Determinism::NumericallyEquivalent => {
            bt::Determinism::Deterministic
        }
        gc::Determinism::Seeded => bt::Determinism::Seeded,
        gc::Determinism::Nondeterministic => bt::Determinism::Nondeterministic,
    }
}

/// The engine effect a graph-core effect projects to, or `None` for
/// [`gc::Effect::Transactional`], which the engine cannot honour.
pub const fn project_effect(effect: gc::Effect) -> Option<bt::Effect> {
    match effect {
        gc::Effect::Pure => Some(bt::Effect::Pure),
        gc::Effect::Idempotent => Some(bt::Effect::Idempotent),
        gc::Effect::AtLeastOnce => Some(bt::Effect::AtLeastOnce),
        gc::Effect::AtMostOnce => Some(bt::Effect::AtMostOnce),
        gc::Effect::Transactional => None,
    }
}

/// The engine partiality a graph-core partiality projects to. Total.
pub const fn project_partiality(partiality: gc::Partiality) -> bt::Partiality {
    match partiality {
        gc::Partiality::Atomic => bt::Partiality::Atomic,
        gc::Partiality::ExplicitGaps => bt::Partiality::Partial,
    }
}

/// The engine semantics of a compiled step, or the effect it cannot honour.
pub const fn project(
    determinism: gc::Determinism,
    effect: gc::Effect,
    partiality: gc::Partiality,
) -> Result<StageSemantics, gc::Effect> {
    match project_effect(effect) {
        Some(projected) => Ok(StageSemantics::new(
            project_determinism(determinism),
            projected,
            project_partiality(partiality),
        )),
        None => Err(effect),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_determinism_projects() {
        let rows = [
            (gc::Determinism::BitExact, bt::Determinism::Deterministic),
            (
                gc::Determinism::NumericallyEquivalent,
                bt::Determinism::Deterministic,
            ),
            (gc::Determinism::Seeded, bt::Determinism::Seeded),
            (
                gc::Determinism::Nondeterministic,
                bt::Determinism::Nondeterministic,
            ),
        ];
        for (from, to) in rows {
            assert_eq!(project_determinism(from), to, "{from:?}");
        }
        // Only the seeded class asks the executor for a seed, and every class
        // but nondeterministic is reproducible from its cache key.
        assert!(project_determinism(gc::Determinism::Seeded).is_seeded());
        assert!(project_determinism(gc::Determinism::NumericallyEquivalent).is_reproducible());
        assert!(!project_determinism(gc::Determinism::Nondeterministic).is_reproducible());
    }

    #[test]
    fn every_effect_projects_or_is_refused() {
        let rows = [
            (gc::Effect::Pure, Some(bt::Effect::Pure)),
            (gc::Effect::Idempotent, Some(bt::Effect::Idempotent)),
            (gc::Effect::AtLeastOnce, Some(bt::Effect::AtLeastOnce)),
            (gc::Effect::AtMostOnce, Some(bt::Effect::AtMostOnce)),
            (gc::Effect::Transactional, None),
        ];
        for (from, to) in rows {
            assert_eq!(project_effect(from), to, "{from:?}");
        }
    }

    #[test]
    fn every_partiality_projects() {
        assert_eq!(
            project_partiality(gc::Partiality::Atomic),
            bt::Partiality::Atomic
        );
        assert_eq!(
            project_partiality(gc::Partiality::ExplicitGaps),
            bt::Partiality::Partial
        );
    }

    #[test]
    fn a_step_projects_as_a_whole_and_transactional_is_refused() {
        assert_eq!(
            project(
                gc::Determinism::Seeded,
                gc::Effect::AtMostOnce,
                gc::Partiality::ExplicitGaps,
            ),
            Ok(StageSemantics::new(
                bt::Determinism::Seeded,
                bt::Effect::AtMostOnce,
                bt::Partiality::Partial,
            ))
        );
        assert_eq!(
            project(
                gc::Determinism::BitExact,
                gc::Effect::Transactional,
                gc::Partiality::Atomic,
            ),
            Err(gc::Effect::Transactional)
        );
    }
}
