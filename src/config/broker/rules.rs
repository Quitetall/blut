// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[[rules]]` of `broker.toml` (#139): ambient admission rules. A placeholder
//! that accepts any list of tables until P139-rules types it.

use serde::Deserialize;

/// `[[rules]]`: one table per rule.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(transparent)]
pub struct RulesConfig(#[allow(dead_code)] pub(crate) Vec<toml::Value>); // read by P139-rules
