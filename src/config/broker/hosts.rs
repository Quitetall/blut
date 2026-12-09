// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[hosts.<name>]` of `broker.toml` (#144): remote hosts for node placement.
//! A placeholder that accepts any table until P144-route types it.

use std::collections::BTreeMap;

use serde::Deserialize;

/// `[hosts.<name>]`: one table per host.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct HostsConfig(#[allow(dead_code)] pub(crate) BTreeMap<String, toml::Value>); // read by P144-route
