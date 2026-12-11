// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-node scheduling facts of a plan (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): each node's duration estimate and remaining
//! critical path, computed once per plan by the executor and carried on its
//! host-admission queries. Written by package S3-sched; this build returns
//! nothing known for every node.

use blut_types::queue::Estimate;

use super::estimate::HistorySource;
use crate::config::broker::BrokerConfig;
use crate::framework::plan::CompiledPlan;

/// For each node of `plan`, by node index: its estimate and its remaining
/// critical path (ms). Every entry is `(None, None)` in this build.
pub(crate) fn plan_facts(
    plan: &CompiledPlan,
    _history: &dyn HistorySource,
    _cfg: &BrokerConfig,
) -> Vec<(Option<Estimate>, Option<u64>)> {
    vec![(None, None); plan.n_nodes()]
}
