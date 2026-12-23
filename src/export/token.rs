// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Admitted ids (docs/EXPORT_BOUNDARY.md §7.1): `Open<K>` is an id of kind
//! `K` the boundary allowed, and [`Admitted`] a row it let through.
//!
//! Only this module mints either, for the boundary's `admit_*` methods
//! (`export::admit`); the source guard holds construction to this file. A
//! surface that emits an id takes an `Open<K>`, so an id the boundary did
//! not judge cannot reach an export, and a `Measure`, `Agg` or `Digest`
//! draws only on admitted rows.
//!
//! In tests and debug builds every minted id is also recorded in the
//! approval log ([`approved`]), so a property test can check that every id
//! an answer carries was admitted.

use std::marker::PhantomData;

use serde::{Serialize, Serializer};

pub use blut_types::cloud::Admitted;
use blut_types::cloud::{ClassTag, Classified, serialize_class};

mod sealed {
    pub trait Sealed {}
}

/// What an admitted id names. Sealed: the kinds below only.
pub trait Kind: sealed::Sealed {}

macro_rules! kinds {
    ($($(#[$doc:meta])* $kind:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Debug)]
        pub enum $kind {}
        impl sealed::Sealed for $kind {}
        impl Kind for $kind {}
    )*};
}

kinds! {
    /// A job id.
    Job,
    /// A content id, a model hash or a file SHA-256.
    Hash,
    /// A dataset registry record's id.
    Record,
    /// A registered model's hash.
    Model,
    /// A tenant label.
    Tenant,
    /// An experiment's name.
    Experiment,
    /// A path whose every record the boundary allows.
    Path,
}

/// An id of kind `K` the boundary admitted. It has no public constructor:
///
/// ```compile_fail,E0624
/// use blut::export::token::{Job, Open};
/// let forged: Open<Job> = Open::mint("20270101-000000-000000001".to_string());
/// ```
///
/// ```compile_fail,E0451
/// use blut::export::token::{Job, Open};
/// let forged = Open::<Job> { id: String::new(), kind: std::marker::PhantomData };
/// ```
pub struct Open<K: Kind> {
    id: String,
    kind: PhantomData<fn() -> K>,
}

impl<K: Kind> Open<K> {
    /// Mint an admitted id: for `export::admit` only.
    pub(super) fn mint(id: String) -> Self {
        #[cfg(any(test, debug_assertions))]
        approval_log::record(&id);
        Self {
            id,
            kind: PhantomData,
        }
    }

    /// The id.
    pub fn as_str(&self) -> &str {
        &self.id
    }
}

impl<K: Kind> Clone for Open<K> {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            kind: PhantomData,
        }
    }
}

impl<K: Kind> std::fmt::Debug for Open<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Open").field(&self.id).finish()
    }
}

impl<K: Kind> PartialEq for Open<K> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<K: Kind> Eq for Open<K> {}

impl<K: Kind> PartialOrd for Open<K> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Kind> Ord for Open<K> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.id.cmp(&other.id)
    }
}

impl<K: Kind> std::hash::Hash for Open<K> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl<K: Kind> Serialize for Open<K> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_class(ClassTag::Open, self.id.as_str(), serializer)
    }
}

impl<K: Kind> Classified for Open<K> {}

/// Admit `row`: for `export::admit` only, after the boundary allowed it.
pub(super) fn admit<R>(row: R) -> Admitted<R> {
    Admitted::admitted_by_the_boundary(row)
}

/// Whether the boundary minted `id` in this process (tests and debug
/// builds only): the property tests' approval log.
#[cfg(any(test, debug_assertions))]
#[doc(hidden)]
pub fn approved(id: &str) -> bool {
    approval_log::contains(id)
}

#[cfg(any(test, debug_assertions))]
mod approval_log {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    static LOG: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

    pub(super) fn record(id: &str) {
        let mut log = LOG
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        log.insert(id.to_string());
    }

    pub(super) fn contains(id: &str) -> bool {
        LOG.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_admitted_id_is_a_class_and_is_logged() {
        let id = Open::<Job>::mint("20270101-000000-000000777".into());
        assert!(approved("20270101-000000-000000777"));
        assert!(!approved("20270101-000000-000000778"));
        blut_types::cloud::gatekeeper::check(&id).unwrap();
        assert_eq!(
            serde_json::to_string(&id).unwrap(),
            r#""20270101-000000-000000777""#
        );
        let row = admit((1u64, id.clone()));
        assert_eq!(row.row().1, id);
    }
}
