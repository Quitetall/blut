// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Ambient admission rules from `[[rules]]` in broker.toml (#139,
//! P139-rules): host readings (load, free RAM, a busy GPU) that hold work
//! back. Inert until P139-rules fills it in.

use std::sync::Arc;

use crate::config::broker::BrokerConfig;

use super::host_admission::HostAdmission;

/// The rules layer for this host, when `broker.toml` declares rules.
pub fn admission(_: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    None
}
