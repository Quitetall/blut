// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The stores' answers to the launch judge (docs/EXPORT_BOUNDARY.md §3.4,
//! §6): the [`Authorities`] the judge asks.
//!
//! PLACEHOLDER. The predicate package replaces this file. Until it lands,
//! every question is a store error, which makes a launch Restricted
//! (`store`).

use crate::custody::{Answer, Authorities, HandleMatch, JobScope, NameMatch};
use crate::error::{Result, TrainError};
use crate::tenant::Tenant;

/// The [`Authorities`] over this host's stores, read-only.
#[derive(Debug)]
pub struct StoreAuthorities;

impl StoreAuthorities {
    /// Open the stores `stores` names.
    pub fn open(_stores: &super::Stores) -> Result<Self> {
        Ok(Self)
    }
}

fn unanswered<T>() -> Result<T> {
    Err(TrainError::other("the store authorities are not built yet"))
}

impl Authorities for StoreAuthorities {
    fn path(&self, _: &std::path::Path, _: &JobScope) -> Result<Answer> {
        unanswered()
    }
    fn write_target(&self, _: &std::path::Path, _: &str, _: &JobScope) -> Result<Answer> {
        unanswered()
    }
    fn job(&self, _: &str, _: &JobScope) -> Result<Answer> {
        unanswered()
    }
    fn hash(&self, _: &str) -> Result<Answer> {
        unanswered()
    }
    fn record(&self, _: &str) -> Result<Answer> {
        unanswered()
    }
    fn model(&self, _: &Tenant, _: &str) -> Result<Answer> {
        unanswered()
    }
    fn url(&self, _: &str) -> Result<Answer> {
        unanswered()
    }
    fn handle(&self, _: &str, _: &str, _: &Tenant) -> Result<Option<HandleMatch>> {
        unanswered()
    }
    fn hashes_known_with_prefix(&self, _: &str) -> Result<Vec<String>> {
        unanswered()
    }
    fn names_in(&self, _: &str) -> Result<Vec<NameMatch>> {
        unanswered()
    }
}
