// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Config-file indirection (docs/EXPORT_BOUNDARY.md §3.3 item 7): an
//! existing read named `.json`, `.yaml`, `.yml` or `.toml`, by the name the
//! leaf spells it with or by its target's, is parsed in that format, and its
//! leaves are judged as origin `Config{path}` with its folder added as a
//! base, to [`MAX_CONFIG_DEPTH`] levels.
//!
//! A config larger than [`MAX_CONFIG_BYTES`] is past the judge's bound; one
//! that is not a regular file (a FIFO, a socket, a device), cannot be read
//! or does not parse is unjudgeable. A directory so named is read as a
//! directory.

use std::io::Read as _;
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
    /// A directory: judged as a directory read, not as a config.
    Directory,
    /// Its parsed leaves.
    Parsed(serde_json::Value),
    /// Larger than [`MAX_CONFIG_BYTES`].
    TooLarge,
    /// Not a regular file, unreadable, or not parseable.
    Unjudgeable,
}

/// The format a file name says a config is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Format {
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

/// The format a read is a config in: the one the name the leaf spells it
/// with (`spelled`, which may be a symlink) says, else the one its target's
/// name (`canonical`) says; `None` when neither names a config.
pub(super) fn config_format(spelled: &str, canonical: &Path) -> Option<Format> {
    format_of(Path::new(spelled)).or_else(|| format_of(canonical))
}

/// Read `path` (canonical, existing) as a config in `format`.
pub(super) fn read(path: &Path, format: Format) -> Config {
    match std::fs::metadata(path) {
        Ok(meta) if meta.is_dir() => return Config::Directory,
        Ok(meta) if !meta.is_file() => return Config::Unjudgeable,
        Ok(meta) if meta.len() > MAX_CONFIG_BYTES => return Config::TooLarge,
        Ok(_) => {}
        Err(_) => return Config::Unjudgeable,
    }
    // Opened without blocking, in case a FIFO took the file's place, and
    // read to one byte past the bound, in case it grew.
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(nix::fcntl::OFlag::O_NONBLOCK.bits());
    }
    let Ok(file) = options.open(path) else {
        return Config::Unjudgeable;
    };
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return Config::Unjudgeable;
    }
    let mut bytes = Vec::new();
    if file
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
    {
        return Config::Unjudgeable;
    }
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Config::TooLarge;
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return Config::Unjudgeable;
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
        None => Config::Unjudgeable,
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
        let named = |path: &Path| config_format(&path.display().to_string(), path).unwrap();
        let a = write("a.json", r#"{"data":"/srv/x"}"#);
        assert_eq!(
            read(&a, named(&a)),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        let b = write("b.YAML", "data: /srv/x\nn: 1\n");
        assert_eq!(
            read(&b, named(&b)),
            Config::Parsed(json!({"data": "/srv/x", "n": 1}))
        );
        let c = write("c.toml", "data = \"/srv/x\"\n");
        assert_eq!(
            read(&c, named(&c)),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        assert_eq!(
            read(&write("d.json", "{"), Format::Json),
            Config::Unjudgeable
        );
        let e = write("e.txt", "{}");
        assert_eq!(config_format("e.txt", &e), None);
        // The leaf's spelling names the format when its target does not.
        assert_eq!(config_format("cfg/link.json", &e), Some(Format::Json));
        assert_eq!(read(tmp.path(), Format::Json), Config::Directory);
        let big = "x".repeat(MAX_CONFIG_BYTES as usize + 1);
        assert_eq!(read(&write("f.json", &big), Format::Json), Config::TooLarge);
        #[cfg(unix)]
        {
            let fifo = tmp.path().join("g.json");
            nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).unwrap();
            assert_eq!(read(&fifo, Format::Json), Config::Unjudgeable);
        }
    }
}
