// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `hybrid` objective: a weighted sum of the time, dependency, pack, age
//! and fair-share terms (`[queue.hybrid]`). Written by package S3-hybrid;
//! until then `policy = "hybrid"` is refused at config load and the key is
//! neutral.

use super::ObjectiveKey;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = false;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-hybrid";

/// The key of `t`.
pub(super) fn key(_policy: &Policy, _t: &Waiting, _ctx: &OrderCtx<'_>) -> ObjectiveKey {
    ObjectiveKey::NEUTRAL
}
