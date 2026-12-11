// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Fair share between projects (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md, `[queue.fair_share]`). Written by package
//! S3-fair; in this build usage is empty, every rank is 0, nothing is capped
//! and releases are not recorded.
//!
//! The contract: [`usage`] and [`on_release`] accrue under (the lease's or
//! the release's class, `meta.project`); [`cap_holds`] compares only the
//! tickets and leases of the ticket's own class.

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::admission::{HoldReason, QueueClass};

use super::ledger::LeaseRelease;
use super::queue_policy::{LeaseView, OrderCtx, Policy, Waiting};
use crate::config::broker::policy::FairShareConfig;

/// Whether this build implements fair share.
#[allow(dead_code)] // read by S3-fair
pub(crate) const IMPLEMENTED: bool = false;

/// Recent use per class and project, and the per-project weights of
/// `[queue.fair_share]` (which travel here, never in the `Copy` policy).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FairUsage {
    /// Decayed use per class, per project.
    pub(crate) per_class: BTreeMap<QueueClass, BTreeMap<String, u64>>,
    /// `[queue.fair_share].weights`.
    pub(crate) weights: BTreeMap<String, u32>,
    /// `[queue.fair_share].default_weight`.
    pub(crate) default_weight: u32,
}

/// The usage recorded under `dir` plus the live `leases`, at `now_ms`.
/// Empty in this build.
pub(crate) fn usage(
    _dir: &Path,
    _cfg: &FairShareConfig,
    _leases: &[LeaseView],
    _now_ms: u64,
) -> FairUsage {
    FairUsage::default()
}

/// The fair-share rank of a ticket of `class` in `project`: smaller runs
/// first. 0 in this build.
pub(crate) fn rank(
    _class: QueueClass,
    _project: Option<&str>,
    _usage: &FairUsage,
    _policy: &Policy,
) -> u128 {
    0
}

/// The holds of a ticket whose project is over its cap in its class. Empty
/// in this build.
pub(crate) fn cap_holds(_t: &Waiting, _ctx: &OrderCtx<'_>, _policy: &Policy) -> Vec<HoldReason> {
    Vec::new()
}

/// Record a released lease's use (the caller holds `ledger.lock`). A no-op
/// in this build.
pub(crate) fn on_release(_dir: &Path, _rel: &LeaseRelease) {}
