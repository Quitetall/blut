// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Config-file indirection (docs/EXPORT_BOUNDARY.md §3.3 item 7): an
//! existing read named `.json`, `.yaml`, `.yml` or `.toml`, by the name the
//! leaf spells it with or by its target's, is parsed in that format, and its
//! leaves are judged as origin `Config{path}` with its folder added as a
//! base, to [`MAX_CONFIG_DEPTH`] levels.
//!
//! A `.toml` config that is a BLUT DAG file (`blut run FILE.toml`,
//! `commands::dag_file`: it lowers to a plan) is judged with the DAG schema
//! ([`dag_view`]): each node's `sh` is a shell script and its `run` an argv,
//! read with the node's command environment (`[defaults]` and the node's own
//! `env` and `env_pass`), as the plan it lowers to runs them.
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

/// Whether the leaf text `spelled` names a config by its own name
/// (`x.json`), not by a guess the judge made at what it reads (a token
/// that reads `x.json` by its prefix).
pub(super) fn names_a_config(spelled: &str) -> bool {
    format_of(Path::new(spelled)).is_some()
}

/// The format a read is a config in: the one the name the leaf spells it
/// with (`spelled`, which may be a symlink) says, else the one its target's
/// name (`canonical`) says; `None` when neither names a config.
pub(super) fn config_format(spelled: &str, canonical: &Path) -> Option<Format> {
    format_of(Path::new(spelled)).or_else(|| format_of(canonical))
}

/// Read `path` (canonical, existing) as a config in `format`.
///
/// A `.toml` that is a BLUT DAG file is read with the DAG schema
/// ([`dag_view`]), its engine-owned fields dropped only when
/// `engine_reads` (it is the launch's own DAG file, which the engine reads).
pub(super) fn read(path: &Path, format: Format, engine_reads: bool) -> Config {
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
            .and_then(|value| serde_json::to_value(value).ok())
            .map(|value| match path.parent() {
                Some(folder) if is_dag_file(&text, folder) => dag_view(value, engine_reads),
                _ => value,
            }),
    };
    match parsed {
        Some(value) => Config::Parsed(value),
        None => Config::Unjudgeable,
    }
}

/// Whether `text`, a `.toml` file in `folder`, is a BLUT DAG file: it
/// lowers to a plan as `blut run` lowers it.
fn is_dag_file(text: &str, folder: &Path) -> bool {
    crate::commands::dag_file::lower_toml(text, folder).is_ok()
}

/// A DAG file's leaves (`value`, parsed) as the judge reads a plan's
/// command nodes: in each `[[node]]`, `sh` becomes `shell` and `run`
/// becomes `argv`, and its `env` and `env_pass` are `[defaults]`'s with its
/// own added (its `env` wins), as `commands::dag_file` lowers them. When
/// the engine is its reader (`engine_reads`: the launch's own DAG file,
/// the one its PlanSpec's name reads back), its engine-owned members (`super::engine_fields`:
/// a node's `id`, its `after` edges, its scheduling keys, and
/// `[defaults]`' scheduling keys) are dropped: `blut run` reads them and
/// hands none to a command. A DAG file any other program reads keeps them,
/// as leaves like any other. Every other leaf of the file is kept,
/// `[defaults]` included, so what a stage that reads the raw file sees is
/// judged too.
pub(super) fn dag_view(mut value: serde_json::Value, engine_reads: bool) -> serde_json::Value {
    use serde_json::Value;
    if engine_reads {
        if let Some(Value::Object(defaults)) = value.get_mut("defaults") {
            for key in super::engine_fields::DAG_DEFAULTS {
                defaults.remove(key);
            }
        }
        if let Some(Value::Array(nodes)) = value.get_mut("node") {
            for node in nodes.iter_mut().filter_map(Value::as_object_mut) {
                for key in super::engine_fields::DAG_NODE {
                    node.remove(key);
                }
            }
        }
    }
    let defaults = value.get("defaults");
    let env = defaults
        .and_then(|defaults| defaults.get("env"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let passed = defaults
        .and_then(|defaults| defaults.get("env_pass"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(Value::Array(nodes)) = value.get_mut("node") {
        for node in nodes {
            let Value::Object(node) = node else {
                continue;
            };
            if let Some(script) = node.remove("sh") {
                node.insert("shell".into(), script);
            }
            if let Some(argv) = node.remove("run") {
                node.insert("argv".into(), argv);
            }
            let mut merged = env.clone();
            if let Some(Value::Object(own)) = node.get("env") {
                merged.extend(own.clone());
            }
            if !merged.is_empty() {
                node.insert("env".into(), Value::Object(merged));
            }
            let mut names = passed.clone();
            if let Some(Value::Array(own)) = node.get("env_pass") {
                for name in own {
                    if !names.contains(name) {
                        names.push(name.clone());
                    }
                }
            }
            if !names.is_empty() {
                node.insert("env_pass".into(), Value::Array(names));
            }
        }
    }
    value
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
            read(&a, named(&a), false),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        let b = write("b.YAML", "data: /srv/x\nn: 1\n");
        assert_eq!(
            read(&b, named(&b), false),
            Config::Parsed(json!({"data": "/srv/x", "n": 1}))
        );
        let c = write("c.toml", "data = \"/srv/x\"\n");
        assert_eq!(
            read(&c, named(&c), false),
            Config::Parsed(json!({"data": "/srv/x"}))
        );
        assert_eq!(
            read(&write("d.json", "{"), Format::Json, false),
            Config::Unjudgeable
        );
        let e = write("e.txt", "{}");
        assert_eq!(config_format("e.txt", &e), None);
        // The leaf's spelling names the format when its target does not.
        assert_eq!(config_format("cfg/link.json", &e), Some(Format::Json));
        assert_eq!(read(tmp.path(), Format::Json, false), Config::Directory);
        // A DAG file is read with the DAG schema, without the members only
        // the engine reads (ids, `after` edges, scheduling keys); a TOML
        // that is not one (no version, an unknown key) is read as it is.
        let dag = write(
            "dag.toml",
            "version = 1\n[defaults]\nenv = { A = \"1\" }\nenv_pass = [\"P\"]\ntimeout = \"5m\"\n\
             [[node]]\nid = \"a\"\nsh = \"x > y\"\nenv = { B = \"2\" }\nlaunch = \"local\"\n\
             [[node]]\nid = \"b\"\nrun = [\"sh\", \"-c\", \"x\"]\nenv_pass = [\"Q\", \"P\"]\n\
             after = [\"a\"]\nlabel = \"B\"\n",
        );
        assert_eq!(
            read(&dag, named(&dag), true),
            Config::Parsed(json!({
                "version": 1,
                "defaults": {"env": {"A": "1"}, "env_pass": ["P"]},
                "node": [
                    {"shell": "x > y", "env": {"A": "1", "B": "2"}, "env_pass": ["P"]},
                    {"argv": ["sh", "-c", "x"], "env": {"A": "1"}, "env_pass": ["P", "Q"], "label": "B"},
                ],
            }))
        );
        // Read by any other program, its engine-owned members are leaves.
        assert_eq!(
            read(&dag, named(&dag), false),
            Config::Parsed(json!({
                "version": 1,
                "defaults": {"env": {"A": "1"}, "env_pass": ["P"], "timeout": "5m"},
                "node": [
                    {"id": "a", "shell": "x > y", "env": {"A": "1", "B": "2"}, "env_pass": ["P"],
                     "launch": "local"},
                    {"id": "b", "argv": ["sh", "-c", "x"], "env": {"A": "1"}, "env_pass": ["P", "Q"],
                     "after": ["a"], "label": "B"},
                ],
            }))
        );
        let not_dag = write("n.toml", "[[node]]\nid = \"a\"\nsh = \"x > y\"\n");
        assert_eq!(
            read(&not_dag, named(&not_dag), false),
            Config::Parsed(json!({"node": [{"id": "a", "sh": "x > y"}]}))
        );
        let big = "x".repeat(MAX_CONFIG_BYTES as usize + 1);
        assert_eq!(
            read(&write("f.json", &big), Format::Json, false),
            Config::TooLarge
        );
        #[cfg(unix)]
        {
            let fifo = tmp.path().join("g.json");
            nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).unwrap();
            assert_eq!(read(&fifo, Format::Json, false), Config::Unjudgeable);
        }
    }
}
