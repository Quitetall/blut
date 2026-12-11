// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `wspt` objective: weighted shortest processing time, priority per
//! estimated duration (the estimate from `broker::sched`, else `[queue]
//! unknown_estimate`). Written by package S3-wspt-cp; until then `policy =
//! "wspt"` is refused at config load and the key is neutral.

use super::ObjectiveKey;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = false;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-wspt-cp";

/// The key of `t`.
pub(super) fn key(_policy: &Policy, _t: &Waiting, _ctx: &OrderCtx<'_>) -> ObjectiveKey {
    ObjectiveKey::NEUTRAL
}
