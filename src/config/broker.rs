// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host broker config, `broker.toml` (general runner, #138, #139, #144;
//! docs/GENERAL_RUNNER.md).
//!
//! Where it lives: [`crate::paths::broker_config_path`]. With no file, host
//! admission is off and every launch behaves as before. The top-level keys
//! are fixed: `[pools.<name>]`, `[queue]` (with `[queue.slices]` and
//! `[queue.capacity]`), `[[rules]]` and `[hosts.<name>]`; an unknown key is
//! an error that names the file.
//!
//! [`load`] reads the file on every call (no process-wide cache), so tests
//! can point `$BLUT_BROKER_CONFIG` elsewhere between calls.

use std::path::PathBuf;

use serde::Deserialize;

use crate::error::{Result, TrainError};

pub mod hosts;
pub mod pools;
pub mod rules;

/// The parsed `broker.toml`.
#[non_exhaustive]
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BrokerConfig {
    /// `[pools.<name>]`: named slot pools.
    pub pools: pools::PoolsConfig,
    /// `[queue]`: queue classes, slices and capacity.
    pub queue: pools::QueueConfig,
    /// `[[rules]]`: ambient admission rules.
    pub rules: rules::RulesConfig,
    /// `[hosts.<name>]`: remote hosts for placement.
    pub hosts: hosts::HostsConfig,
    /// The file this was read from; `None` when there is no file.
    #[serde(skip)]
    pub source: Option<PathBuf>,
}

/// Read the broker config from [`crate::paths::broker_config_path`]. A
/// missing file gives the default (empty) config with `source` `None`; a file
/// that does not parse is an error naming the path.
pub fn load() -> Result<BrokerConfig> {
    let Some(path) = crate::paths::broker_config_path() else {
        return Ok(BrokerConfig::default());
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(BrokerConfig::default());
        }
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let mut config: BrokerConfig = toml::from_str(&text)
        .map_err(|e| TrainError::other(format!("broker config {}: {e}", path.display())))?;
    config.source = Some(path);
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_with(path: &std::path::Path) -> Result<BrokerConfig> {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var_os("BLUT_BROKER_CONFIG");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored below.
        unsafe { std::env::set_var("BLUT_BROKER_CONFIG", path) };
        let got = load();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("BLUT_BROKER_CONFIG", v),
                None => std::env::remove_var("BLUT_BROKER_CONFIG"),
            }
        }
        got
    }

    #[test]
    fn missing_file_is_the_default() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = load_with(&dir.path().join("absent-broker.toml")).unwrap();
        assert!(cfg.source.is_none());
    }

    #[test]
    fn fixed_sections_parse_and_unknown_keys_fail() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broker.toml");
        std::fs::write(
            &path,
            r#"
[pools.disk]
slots = 2

[queue.slices]
batch = "batch.slice"

[queue.capacity]
cpu = 8

[[rules]]
name = "load"
metric = "load1"
cmp = "<="
limit = 4

[hosts.peer]
address = "peer.example"
"#,
        )
        .unwrap();
        let cfg = load_with(&path).unwrap();
        assert_eq!(cfg.source.as_deref(), Some(path.as_path()));

        std::fs::write(&path, "[nonsense]\nx = 1\n").unwrap();
        let err = load_with(&path).expect_err("unknown top-level key");
        assert!(err.to_string().contains("broker.toml"), "{err}");
    }
}
