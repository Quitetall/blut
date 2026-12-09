// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resuming a job that has no recipe marker but recorded its PlanSpec
//! (`planspec.json`) and launch options (`launch.json`): a `plan run` or
//! `blut run` job. P142-durable implements it; until then the marker error is
//! returned unchanged.

use std::path::Path;

/// Resume `job_id` from its recorded PlanSpec. Not implemented yet: returns
/// `marker_err`, the error reading the recipe marker gave.
pub(super) async fn resume(
    _reg: &crate::framework::Registry,
    _job_id: &str,
    _job_dir: &Path,
    marker_err: anyhow::Error,
) -> anyhow::Result<()> {
    Err(marker_err)
}
