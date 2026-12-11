// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! EASY backfill (0.4 scheduling track, docs/HOST_SCHEDULING.md, `[queue]
//! backfill = "easy"`): a ticket may start ahead of unheld ones when it ends,
//! by its estimate or its declared hard timeout, before the head's
//! reservation. Written by package S3-easy; until then `backfill = "easy"`
//! is refused at config load and [`check`] holds.

use std::path::Path;

use blut_types::admission::HoldReason;

use super::ledger::LeaseRelease;
use super::queue_policy::{OrderCtx, Policy, Waiting, queue_hold};

/// Whether this build implements EASY backfill.
pub(crate) const IMPLEMENTED: bool = false;

/// The package that implements it.
pub(crate) const PACKAGE: &str = "S3-easy";

/// Whether `me` may start now ahead of `ahead`, the unheld tickets before it
/// in queue order. `Ok` admits it as backfilled. This build always holds it
/// behind them.
pub(crate) fn check(
    _me: &Waiting,
    _ctx: &OrderCtx<'_>,
    _policy: &Policy,
    ahead: &[&Waiting],
) -> Result<(), Vec<HoldReason>> {
    Err(vec![queue_hold(ahead.len())])
}

/// Note a released lease (a backfilled one that overran, for one). A no-op
/// in this build.
pub(crate) fn on_release(_dir: &Path, _rel: &LeaseRelease) {}
