// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The `pack` objective: the best fit of the capacity the live leases leave
//! free. Written by package S3-pack; until then `policy = "pack"` is refused
//! at config load and the key is neutral.

use super::ObjectiveKey;
use crate::broker::queue_policy::{OrderCtx, Policy, Waiting};

/// Whether this build implements the objective.
pub(super) const IMPLEMENTED: bool = false;

/// The package that implements it.
pub(super) const PACKAGE: &str = "S3-pack";

/// The key of `t`.
pub(super) fn key(_policy: &Policy, _t: &Waiting, _ctx: &OrderCtx<'_>) -> ObjectiveKey {
    ObjectiveKey::NEUTRAL
}
