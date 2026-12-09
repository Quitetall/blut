// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host admission ledger (#138, P138-ledger): leases and tickets as files
//! plus flock under `paths::admission_state_dir()`, polled by each waiting
//! blut process. No daemon. Inert until P138-ledger fills it in.

use std::sync::Arc;

use blut_types::queue::{PoolUsage, QueueEntry};

use crate::config::broker::BrokerConfig;
use crate::error::Result;

use super::host_admission::HostAdmission;

/// The ledger layer for this host, when `broker.toml` enables it.
pub fn admission(_: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    None
}

/// Every entry in the host ledger.
pub fn queue_entries() -> Result<Vec<QueueEntry>> {
    Ok(vec![])
}

/// Use of every configured pool.
pub fn pool_usage() -> Result<Vec<PoolUsage>> {
    Ok(vec![])
}
