// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[protect]` of `broker.toml`: the units and slices the host setup
//! protects (0.4 scheduling track, docs/HOST_SCHEDULING.md). Package S1c
//! types it; until then this is a placeholder. Absent (or empty) means
//! disabled, and a table with any key is refused, so no file can ask for
//! what this build does not do.

use serde::{Deserialize, Deserializer};

/// `[protect]`, untyped until package S1c lands.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProtectConfig(pub(crate) toml::Table);

/// The refusal of a non-empty `[protect]`.
pub(crate) const NOT_IMPLEMENTED: &str = "[protect] is not implemented in this build (S1c)";

impl ProtectConfig {
    /// Whether the table asks for anything. Always `false` in this build.
    pub fn is_enabled(&self) -> bool {
        !self.0.is_empty()
    }
}

impl<'de> Deserialize<'de> for ProtectConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let table = toml::Table::deserialize(d)?;
        if !table.is_empty() {
            return Err(serde::de::Error::custom(NOT_IMPLEMENTED));
        }
        Ok(Self(table))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct Doc {
        #[serde(default)]
        protect: ProtectConfig,
    }

    #[test]
    fn absent_or_empty_is_disabled_and_anything_else_is_refused() {
        let absent: Doc = toml::from_str("").unwrap();
        assert!(!absent.protect.is_enabled());
        let empty: Doc = toml::from_str("[protect]\n").unwrap();
        assert!(!empty.protect.is_enabled());
        let err = toml::from_str::<Doc>("[protect]\nenabled = true\n").unwrap_err();
        assert!(err.to_string().contains(NOT_IMPLEMENTED), "{err}");
    }
}
