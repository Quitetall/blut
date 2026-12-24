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

/// The built-in open roots: the system's own software. The folder a blut
/// binary runs from is not one: it differs between the CLI and blut-web,
/// and may be a download folder or `/tmp` holding anything. The owner
/// declares blut's install prefix with `blut export open-root add`.
const BUILTIN: [&str; 6] = ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/nix/store"];

/// [`BUILTIN`], each as written and canonical: the same in every process.
pub(crate) fn builtin_roots() -> &'static [PathBuf] {
    static ROOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();
    ROOTS.get_or_init(|| {
        let mut roots: Vec<PathBuf> = BUILTIN.iter().map(PathBuf::from).collect();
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

/// A URL taken apart for a prefix match: its scheme and authority,
/// lowercase, and its path's segments, each percent-decoded. `None` when it
/// cannot be compared safely: no `scheme://authority`, a user part (`@`),
/// a backslash, a control character or a space anywhere, a `.` or `..`
/// segment (raw or percent-encoded), an encoded `/` or `\` in a segment,
/// an empty segment, or a bad percent escape.
struct UrlParts {
    origin: String,
    segments: Vec<String>,
}

fn url_parts(text: &str) -> Option<UrlParts> {
    if text
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return None;
    }
    let (scheme, rest) = text.split_once("://")?;
    if scheme.is_empty()
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
    {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, rest) = rest.split_at(end);
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let path = &rest[..rest.find(['?', '#']).unwrap_or(rest.len())];
    let mut segments = Vec::new();
    let body = path.strip_prefix('/').unwrap_or(path);
    for raw in body.split('/') {
        let segment = percent_decode(raw)?;
        if segment == "." || segment == ".." || segment.contains(['/', '\\']) {
            return None;
        }
        segments.push(segment);
    }
    // A path that ends in `/` (or is empty) ends in an empty segment.
    if body.is_empty() || body.ends_with('/') {
        segments.pop();
    }
    if segments.iter().any(String::is_empty) {
        return None;
    }
    Some(UrlParts {
        origin: format!(
            "{}://{}",
            scheme.to_ascii_lowercase(),
            authority.to_ascii_lowercase()
        ),
        segments,
    })
}

/// `text` with each `%XX` decoded; `None` for a bad escape or bytes that
/// are not UTF-8.
pub(crate) fn percent_decode(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = text.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Whether `url` lies under the declared prefix `prefix`: same scheme and
/// authority (without case), and the prefix's path segments begin the
/// URL's, compared decoded. A URL that cannot be compared safely
/// ([`UrlParts`]: `..` or `%2e%2e` segments, a user part, a backslash) lies
/// under no prefix. The query and fragment are not compared.
pub(crate) fn url_under(url: &str, prefix: &str) -> bool {
    let (Some(url), Some(prefix)) = (url_parts(url), url_parts(prefix)) else {
        return false;
    };
    url.origin == prefix.origin
        && url.segments.len() >= prefix.segments.len()
        && url.segments[..prefix.segments.len()] == prefix.segments[..]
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
            let plain = value.find(['?', '#']).is_none();
            if !plain || url_parts(value).is_none() {
                return Err(TrainError::other(format!(
                    "open root {value}: give a URL with a scheme and a host, and no user part, \
                     `.` or `..` segment, encoded slash, backslash, query or fragment"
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

    /// AL-P2: a URL that climbs out of the prefix, raw or percent-encoded,
    /// or hides another host behind a user part or a backslash, lies under
    /// no prefix; a prefix must say plainly what it opens.
    #[test]
    fn a_url_that_climbs_out_of_its_prefix_lies_under_none() {
        let open = "https://data.example.org/open";
        for url in [
            "https://data.example.org/open/../clinical/rec.edf",
            "https://data.example.org/open/%2e%2e/clinical/rec.edf",
            "https://data.example.org/open/%2E%2e/clinical/rec.edf",
            "https://data.example.org/open/./x/../../clinical",
            "https://data.example.org/open/..%2fclinical/rec.edf",
            "https://data.example.org/open%2f..%2fclinical/rec.edf",
            "https://data.example.org/open\\..\\clinical/rec.edf",
            "https://data.example.org@evil.example/open/x",
            "https://data.example.org/open//x",
            "https://data.example.org/open/%zz",
            "https://data.example.org/open/a b",
        ] {
            assert!(!url_under(url, open), "{url}");
        }
        assert!(url_under("https://data.example.org/open/%61.edf", open));
        let protected: [PathBuf; 0] = [];
        for prefix in [
            "https://data.example.org/open/..",
            "https://data.example.org/%2e%2e/open",
            "https://user@data.example.org/open",
            "https://data.example.org/open?x=1",
            "https://data.example.org/open#x",
            "https://data.example.org/open%2fclinical",
        ] {
            assert!(
                normalize(RootKind::Url, prefix, &protected).is_err(),
                "{prefix}"
            );
        }
    }

    /// AL-P3: the folder a blut binary runs from is no open root, so a file
    /// beside it (a download folder, `/tmp`) is judged as any other, and
    /// the CLI and blut-web agree.
    #[test]
    fn the_folder_of_the_running_binary_is_no_builtin_root() {
        let exe = std::env::current_exe().unwrap();
        let dir = exe.parent().unwrap();
        let canonical = std::fs::canonicalize(dir).unwrap();
        assert!(
            !builtin_roots()
                .iter()
                .any(|root| dir.starts_with(root) || canonical.starts_with(root)),
            "{} lies in a built-in root",
            dir.display()
        );
        let expected: Vec<PathBuf> = BUILTIN.iter().map(PathBuf::from).collect();
        assert!(builtin_roots().iter().all(|root| {
            expected.contains(root)
                || expected
                    .iter()
                    .any(|b| std::fs::canonicalize(b).ok().as_ref() == Some(root))
        }));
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
