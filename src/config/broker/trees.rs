// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[trees]` of `broker.toml` (#144): how long a host keeps the checkouts
//! nodes sent it (`sync = "git"`, `node-exec --receive-tree`), set on the
//! host that receives them. See docs/GENERAL_RUNNER.md, "Placement".
//!
//! ```toml
//! [trees]
//! max_bytes = "4G"   # all received trees together; the least recently used go first
//! max_age = "7d"     # a tree unused this long goes
//! ```
//!
//! Each receive prunes: a tree is never removed while a node uses it (or
//! has just been sent it), and the tree being received is kept even when it
//! alone is larger than `max_bytes`.

use serde::{Deserialize, Serialize};

use super::policy::{ConfigDuration, size_bytes};

/// `[trees] max_bytes` by default.
pub const DEFAULT_MAX_BYTES: u64 = 4 << 30;

/// `[trees] max_age` by default: seven days.
pub const DEFAULT_MAX_AGE_SECS: u64 = 7 * 86_400;

/// `[trees]`: what a host keeps of the trees it received.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TreesConfig {
    /// The most bytes all received trees may hold together. Default
    /// [`DEFAULT_MAX_BYTES`]; `0` keeps only the tree just received.
    #[serde(with = "size_bytes")]
    pub max_bytes: u64,
    /// A tree no node used for this long is removed. Default seven days.
    pub max_age: ConfigDuration,
}

impl Default for TreesConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_BYTES,
            max_age: ConfigDuration::from_secs(DEFAULT_MAX_AGE_SECS),
        }
    }
}

impl TreesConfig {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the total size cap (bytes).
    pub fn with_max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = bytes;
        self
    }

    /// Set the longest a tree stays unused.
    pub fn with_max_age(mut self, age: std::time::Duration) -> Self {
        self.max_age = ConfigDuration(age);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::broker::BrokerConfig;

    #[test]
    fn trees_parse_with_defaults_and_refuse_unknown_keys() {
        let cfg: BrokerConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.trees, TreesConfig::default());
        assert_eq!(cfg.trees.max_bytes, 4 << 30);
        assert_eq!(cfg.trees.max_age.get().as_secs(), 7 * 86_400);
        let cfg: BrokerConfig =
            toml::from_str("[trees]\nmax_bytes = \"1G\"\nmax_age = \"36h\"\n").unwrap();
        assert_eq!(cfg.trees.max_bytes, 1 << 30);
        assert_eq!(cfg.trees.max_age.get().as_secs(), 36 * 3600);
        let err = toml::from_str::<BrokerConfig>("[trees]\nkeep = 3\n").unwrap_err();
        assert!(err.to_string().contains("unknown field"), "{err}");
    }
}
