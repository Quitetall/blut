// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Config-file indirection (docs/EXPORT_BOUNDARY.md §3.3 item 7): an
//! existing read that is a regular file of at most [`MAX_CONFIG_BYTES`]
//! named `.json`, `.yaml`, `.yml` or `.toml` is parsed, and its leaves are
//! judged as origin `Config{path}` with its folder added as a base, to
//! [`MAX_CONFIG_DEPTH`] levels. A config that does not parse is
//! unjudgeable.

use std::path::Path;

/// The largest config file parsed.
pub(super) const MAX_CONFIG_BYTES: u64 = 1024 * 1024;

/// How many levels of configs are parsed: a config an argument names is
/// level 1, a config that one names is level 2. A config named at a deeper
/// level is past the judge's bound.
pub(super) const MAX_CONFIG_DEPTH: u32 = 2;

/// What reading a path as a config found.
#[derive(Debug, PartialEq)]
pub(super) enum Config {
    /// Not a config: not a regular file, larger than the bound, or not
    /// named as one.
    Other,
    /// Its parsed leaves.
    Parsed(serde_json::Value),
    /// Named as a config but unreadable or not parseable.
    Unparseable,
}

/// The format a file name says a config is in.
#[derive(Clone, Copy)]
enum Format {
    Json,
    Yaml,
    Toml,
}

fn format_of(path: &Path) -> Option<Format> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match extension.as_str() {
        "json" => Some(Format::Json),
        "yaml" | "yml" => Some(Format::Yaml),
        "toml" => Some(Format::Toml),
        _ => None,
    }
}

/// Whether `path` is named as a config.
pub(super) fn named_as_config(path: &Path) -> bool {
    format_of(path).is_some()
}

/// Read `path` (canonical, existing) as a config.
pub(super) fn read(path: &Path) -> Config {
    let Some(format) = format_of(path) else {
        return Config::Other;
    };
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_file() && meta.len() <= MAX_CONFIG_BYTES => {}
        Ok(_) => return Config::Other,
        Err(_) => return Config::Unparseable,
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return Config::Unparseable;
    };
    let parsed = match format {
        Format::Json => serde_json::from_str(&text).ok(),
        Format::Yaml => serde_yaml::from_str::<serde_yaml::Value>(&text)
            .ok()
            .and_then(|value| serde_json::to_value(value).ok()),
        Format::Toml => toml::from_str::<toml::Value>(&text)
            .ok()
            .and_then(|value| serde_json::to_value(value).ok()),
    };
    match parsed {
        Some(value) => Config::Parsed(value),
        None => Config::Unparseable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn configs_parse_by_name_and_size() {
        let tmp = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| {
            let path = tmp.path().join(name);
            std::fs::write(&path, text).unwrap();
            path
        };
        assert_eq!(
            read(&write("a.json", r#"{"data":"/srv/x"}"#)),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        assert_eq!(
            read(&write("b.YAML", "data: /srv/x\nn: 1\n")),
            Config::Parsed(json!({"data": "/srv/x", "n": 1}))
        );
        assert_eq!(
            read(&write("c.toml", "data = \"/srv/x\"\n")),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        assert_eq!(read(&write("d.json", "{")), Config::Unparseable);
        assert_eq!(read(&write("e.txt", "{}")), Config::Other);
        assert_eq!(read(tmp.path()), Config::Other);
        let big = "x".repeat(MAX_CONFIG_BYTES as usize + 1);
        assert_eq!(read(&write("f.json", &big)), Config::Other);
    }
}
