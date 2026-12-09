// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[pools.<name>]` and `[queue]` of `broker.toml` (#138). Placeholders that
//! accept any table until the ledger package (P138-ledger) types them.

use std::collections::BTreeMap;

use serde::Deserialize;

use blut_types::admission::QueueClass;

use super::BrokerConfig;

/// `[pools.<name>]`: named slot pools, one table per pool.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct PoolsConfig(#[allow(dead_code)] pub(crate) BTreeMap<String, toml::Value>); // read by P138-ledger

/// `[queue]`: queue settings, with `[queue.slices]` and `[queue.capacity]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct QueueConfig(#[allow(dead_code)] pub(crate) toml::Table); // read by P138-ledger

/// The systemd slice the nodes of `class` must run in, when the config maps
/// one. Always `None` until slice support (P138-slices) lands.
pub fn slice_for(_cfg: &BrokerConfig, _class: QueueClass) -> Option<String> {
    None
}
