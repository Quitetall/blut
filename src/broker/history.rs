// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Duration history for queue estimates (#141, P141-history): one sample per
//! finished node, keyed by repository and workload.

use blut_types::history::DEFAULT_MIN_SAMPLES;
use blut_types::queue::Estimate;

/// What a duration estimate is keyed on.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EstimateKey {
    /// The repository the work came from, when known.
    pub repo: Option<String>,
    /// The workload identity (stage and args digest, or command node id).
    pub workload: String,
}

impl EstimateKey {
    /// A key for `workload` in `repo`.
    pub fn new(repo: Option<String>, workload: impl Into<String>) -> Self {
        Self {
            repo,
            workload: workload.into(),
        }
    }
}

/// The duration estimate for one node. No history yet.
pub fn estimate_node(_: &EstimateKey) -> Estimate {
    Estimate::no_history(0, DEFAULT_MIN_SAMPLES)
}
