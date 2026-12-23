// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Open roots (docs/EXPORT_BOUNDARY.md §3.4, §5.5): the paths and URL
//! prefixes the owner declares open, in the dataset registry's `open_roots`
//! table, and the built-in roots every host has. A read inside one is open
//! by an open-root grant, provided nothing withheld lies at, inside or
//! around it. `blut export open-root add|rm|list` manages them; each write
//! bumps the registry's restriction epoch (its triggers), and the sweep
//! revokes the Open jobs that read through a root that is removed.

use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use rusqlite::{Connection, params};

use crate::error::{Result, TrainError};

/// The built-in open roots: the system's own software, and the folder the
/// running binary is installed in. Each also as it resolves.
const BUILTIN: [&str; 6] = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/nix/store"];

/// [`BUILTIN`] and the running binary's folder, each as written and
/// canonical.
pub(crate) fn builtin_roots() -> &'static [PathBuf] {
    static ROOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();
    ROOTS.get_or_init(|| {
        let mut roots: Vec<PathBuf> = BUILTIN.iter().map(PathBuf::from).collect();
        if let Some(dir) = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
        {
            roots.push(dir);
        }
        let resolved: Vec<PathBuf> = roots
            .iter()
            .filter_map(|root| std::fs::canonicalize(root).ok())
            .collect();
        roots.extend(resolved);
        roots.sort();
        roots.dedup();
        roots
    })
}

/// What an open root is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RootKind {
    /// A folder: every path inside it.
    Path,
    /// A URL prefix.
    Url,
}

impl RootKind {
    fn word(self) -> &'static str {
        match self {
            Self::Path => "path",
            Self::Url => "url",
        }
    }
}

/// One declared open root.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OpenRoot {
    pub kind: RootKind,
    pub value: String,
    pub note: Option<String>,
    pub added_at: i64,
    /// Built in: not in the table, and not removable.
    pub builtin: bool,
}

/// Whether `url` lies under the declared prefix `prefix`: it is the prefix,
/// or continues it at a boundary (`/`, `?`, `#`, or the prefix ends in
/// `/`). Scheme and host compare without case.
pub(crate) fn url_under(url: &str, prefix: &str) -> bool {
    let fold = |text: &str| -> String {
        match text.split_once("://") {
            Some((scheme, rest)) => {
                let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
                format!(
                    "{}://{}{path}",
                    scheme.to_ascii_lowercase(),
                    host.to_ascii_lowercase()
                )
            }
            None => text.to_string(),
        }
    };
    let (url, prefix) = (fold(url), fold(prefix));
    if url == prefix {
        return true;
    }
    url.strip_prefix(&prefix)
        .is_some_and(|rest| prefix.ends_with('/') || rest.starts_with(['/', '?', '#']))
}

/// `value` as an open root of `kind`, or why it cannot be one: a path must
/// be absolute, name no `.` or `..`, not be `/`, and not hold the job
/// directories or the data directory (`protected`); it is stored canonical
/// when it exists. A URL needs a scheme and a host.
pub(crate) fn normalize(kind: RootKind, value: &str, protected: &[PathBuf]) -> Result<String> {
    match kind {
        RootKind::Path => {
            let path = Path::new(value);
            if !path.is_absolute()
                || path
                    .components()
                    .any(|c| matches!(c, Component::CurDir | Component::ParentDir))
            {
                return Err(TrainError::other(format!(
                    "open root {value}: give an absolute path without `.` or `..`"
                )));
            }
            let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if path.parent().is_none() {
                return Err(TrainError::other("open root /: the whole filesystem"));
            }
            for held in protected {
                let held = std::fs::canonicalize(held).unwrap_or_else(|_| held.clone());
                if held.starts_with(&path) {
                    return Err(TrainError::other(format!(
                        "open root {}: it holds {}, whose records are judged one by one",
                        path.display(),
                        held.display()
                    )));
                }
            }
            path.to_str()
                .map(str::to_string)
                .ok_or_else(|| TrainError::other("open root: the path is not UTF-8"))
        }
        RootKind::Url => {
            let ok = value.split_once("://").is_some_and(|(scheme, rest)| {
                !scheme.is_empty()
                    && scheme
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
                    && !rest.is_empty()
                    && !rest.starts_with('/')
            }) && !value.chars().any(char::is_control);
            if !ok {
                return Err(TrainError::other(format!(
                    "open root {value}: give a URL with a scheme and a host"
                )));
            }
            Ok(value.to_string())
        }
    }
}

/// Declare `value` an open root of `kind` (already normalized: an absolute
/// folder that holds no store, canonical when it exists, or a URL with a
/// scheme and a host), with a note. Declaring one again updates its note.
pub fn add(conn: &Connection, kind: RootKind, value: &str, note: Option<&str>) -> Result<()> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    conn.execute(
        "INSERT INTO open_roots (kind, value, note, added_at) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(kind, value) DO UPDATE SET note = excluded.note",
        params![kind.word(), value, note, now],
    )
    .map(|_| ())
    .map_err(|e| TrainError::other(format!("add open root: {e}")))
}

/// Remove the open root `value` of `kind`: whether there was one.
pub fn remove(conn: &Connection, kind: RootKind, value: &str) -> Result<bool> {
    conn.execute(
        "DELETE FROM open_roots WHERE kind = ?1 AND value = ?2",
        params![kind.word(), value],
    )
    .map(|n| n > 0)
    .map_err(|e| TrainError::other(format!("remove open root: {e}")))
}

/// Every open root: the built-in ones, then the declared ones.
pub fn list(conn: Option<&Connection>) -> Result<Vec<OpenRoot>> {
    let mut out: Vec<OpenRoot> = builtin_roots()
        .iter()
        .map(|root| OpenRoot {
            kind: RootKind::Path,
            value: root.display().to_string(),
            note: None,
            added_at: 0,
            builtin: true,
        })
        .collect();
    let Some(conn) = conn else {
        return Ok(out);
    };
    let present: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'open_roots')",
            [],
            |r| r.get(0),
        )
        .map_err(|e| TrainError::other(format!("list open roots: {e}")))?;
    if !present {
        return Ok(out);
    }
    let mut stmt = conn
        .prepare("SELECT kind, value, note, added_at FROM open_roots ORDER BY kind, value")
        .map_err(|e| TrainError::other(format!("list open roots: {e}")))?;
    let rows = stmt
        .query_map([], |r| {
            Ok(OpenRoot {
                kind: if r.get::<_, String>(0)? == "url" {
                    RootKind::Url
                } else {
                    RootKind::Path
                },
                value: r.get(1)?,
                note: r.get(2)?,
                added_at: r.get(3)?,
                builtin: false,
            })
        })
        .map_err(|e| TrainError::other(format!("list open roots: {e}")))?;
    for row in rows {
        out.push(row.map_err(|e| TrainError::other(format!("list open roots: {e}")))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_url_lies_under_its_prefix_at_a_boundary() {
        assert!(url_under(
            "https://Data.Example.org/open/x",
            "https://data.example.org/open"
        ));
        assert!(url_under(
            "https://data.example.org/open",
            "https://data.example.org/open"
        ));
        assert!(url_under(
            "https://data.example.org/open?x=1",
            "https://data.example.org/open"
        ));
        assert!(!url_under(
            "https://data.example.org/opened",
            "https://data.example.org/open"
        ));
        assert!(!url_under(
            "https://data.example.org.evil/x",
            "https://data.example.org"
        ));
        assert!(url_under("https://h/a/b", "https://h/a/"));
    }

    #[test]
    fn a_root_must_be_absolute_and_not_hold_the_stores() {
        let td = tempfile::tempdir().unwrap();
        let jobs = td.path().join("data").join("train-jobs");
        std::fs::create_dir_all(&jobs).unwrap();
        let protected = [jobs.clone()];
        assert!(normalize(RootKind::Path, "relative/x", &protected).is_err());
        assert!(normalize(RootKind::Path, "/srv/../etc", &protected).is_err());
        assert!(normalize(RootKind::Path, "/", &protected).is_err());
        let data = td.path().join("data");
        assert!(normalize(RootKind::Path, data.to_str().unwrap(), &protected).is_err());
        let open = td.path().join("open");
        std::fs::create_dir_all(&open).unwrap();
        let normal = normalize(RootKind::Path, open.to_str().unwrap(), &protected).unwrap();
        assert_eq!(Path::new(&normal), std::fs::canonicalize(&open).unwrap());
        assert!(normalize(RootKind::Url, "https://host/x", &protected).is_ok());
        assert!(normalize(RootKind::Url, "host/x", &protected).is_err());
        assert!(normalize(RootKind::Url, "https:///x", &protected).is_err());
    }
}
