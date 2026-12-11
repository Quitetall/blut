// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Explains a run from the files its job already has: progress, what it used,
//! what went wrong. Written by package SA-diagnose.

use std::path::Path;

use blut_types::experiment::{Finding, Measured};

/// How far a run is.
#[allow(dead_code)] // read by EX-view
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Progress {
    /// The last step it reported.
    pub(crate) step: i64,
    /// The steps it will take.
    pub(crate) total: Option<i64>,
    /// The count starts again every epoch, so it gives no time left.
    pub(crate) epoch_bar: bool,
    /// Median time per step.
    pub(crate) step_ms_p50: Option<f64>,
    /// Time from the start to the first step.
    pub(crate) first_step_ms: Option<u64>,
    /// Time left.
    pub(crate) eta_ms: Option<u64>,
}

/// How far node `node_idx` of the job at `job_dir` is.
#[allow(dead_code)] // read by EX-view
pub(crate) fn progress(_job_dir: &Path, _node_idx: u32) -> Option<Progress> {
    None
}

/// What that node used and how fast it went.
#[allow(dead_code)] // read by EX-driver, SA-preflight
pub(crate) fn measured(_job_dir: &Path, _node_idx: u32) -> Option<Measured> {
    None
}

/// What went wrong in the job, or is worth knowing.
#[allow(dead_code)] // read by EX-driver, SA-preflight
pub(crate) fn findings(_job_dir: &Path) -> Vec<Finding> {
    Vec::new()
}
