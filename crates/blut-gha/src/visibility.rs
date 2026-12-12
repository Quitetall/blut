// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The visibility allow-list: only a repository that reads `private: true`
//! is served.
//!
//! A self-hosted runner on a public repository runs fork pull-request code on
//! this machine, so:
//! - `true` serves the repository;
//! - `false` refuses it PERMANENTLY and loudly (supervise.sh's exit 78): a
//!   refusal file is written and the tick exits 78 for as long as it stays,
//!   even if the repository later reads private, until the owner deletes it;
//! - anything else (a 404, a 5xx, an empty body, `null`, a string) is
//!   UNREADABLE and skips the repository for this tick only. A repository does
//!   not become public by being briefly unreachable, and an unknown answer is
//!   never dressed as a verdict.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// What `GET /repos/{owner}/{repo}` said.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    /// `private: true`.
    Private,
    /// `private: false`.
    Public,
    /// Anything else.
    Unreadable,
}

/// Classify one answer. Only the two known answers mean anything.
pub fn classify(status: u16, body: &[u8]) -> Visibility {
    if status != 200 {
        return Visibility::Unreadable;
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(body) else {
        return Visibility::Unreadable;
    };
    match value.get("private") {
        Some(serde_json::Value::Bool(true)) => Visibility::Private,
        Some(serde_json::Value::Bool(false)) => Visibility::Public,
        _ => Visibility::Unreadable,
    }
}

/// A standing refusal of one repository.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    /// `owner/repo`.
    pub repo: String,
    /// When it was refused, Unix seconds.
    pub since: u64,
    /// Why.
    pub reason: String,
}

/// The refusal files: `<state>/refused/<owner>__<repo>.json`.
#[derive(Debug, Clone)]
pub struct Refusals {
    dir: PathBuf,
}

impl Refusals {
    /// Refusals under `state_dir`.
    pub fn new(state_dir: &Path) -> Self {
        Self {
            dir: state_dir.join("refused"),
        }
    }

    /// The file that refuses `repo`.
    pub fn path(&self, repo: &str) -> PathBuf {
        self.dir.join(format!("{}.json", repo.replace('/', "__")))
    }

    /// The standing refusal of `repo`, if any. An unreadable file still refuses.
    pub fn get(&self, repo: &str) -> Option<Refusal> {
        let path = self.path(repo);
        let bytes = std::fs::read(&path).ok()?;
        Some(serde_json::from_slice(&bytes).unwrap_or(Refusal {
            repo: repo.to_string(),
            since: 0,
            reason: format!("{} is unreadable; it still refuses", path.display()),
        }))
    }

    /// Refuse `repo` from now on.
    pub fn refuse(&self, repo: &str, now: u64, reason: &str) -> std::io::Result<()> {
        let r = Refusal {
            repo: repo.to_string(),
            since: now,
            reason: reason.to_string(),
        };
        crate::state::write_private(&self.path(repo), &serde_json::to_vec_pretty(&r)?)
    }
}

/// The lines logged when `repo` reads public.
pub fn public_refusal_lines(repo: &str, refusal_file: &Path) -> Vec<String> {
    vec![
        format!("REFUSING {repo}: .private is false, not true."),
        "  A self-hosted runner on a public repository runs fork pull-request code".into(),
        "  on this machine, and public repositories get free hosted minutes anyway.".into(),
        "  This refusal is PERMANENT: blut-gha exits 78 on every tick while".into(),
        format!(
            "  {} exists. Make the repository private, or remove it",
            refusal_file.display()
        ),
        "  from gha.toml and the App installation, then delete that file.".into(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_two_known_answers_mean_anything() {
        let cases: &[(u16, &[u8], Visibility)] = &[
            (
                200,
                br#"{"private":true,"full_name":"o/r"}"#,
                Visibility::Private,
            ),
            (200, br#"{"private":false}"#, Visibility::Public),
            (404, br#"{"message":"Not Found"}"#, Visibility::Unreadable),
            (500, b"", Visibility::Unreadable),
            (502, br#"{"private":true}"#, Visibility::Unreadable),
            (403, br#"{"private":false}"#, Visibility::Unreadable),
            (200, b"", Visibility::Unreadable),
            (200, b"not json", Visibility::Unreadable),
            (200, br#"{}"#, Visibility::Unreadable),
            (200, br#"{"private":null}"#, Visibility::Unreadable),
            (200, br#"{"private":"false"}"#, Visibility::Unreadable),
            (200, br#"{"private":"true"}"#, Visibility::Unreadable),
            (200, br#"{"private":0}"#, Visibility::Unreadable),
            (200, br#"{"message":"Not Found"}"#, Visibility::Unreadable),
            (
                301,
                br#"{"message":"Moved Permanently"}"#,
                Visibility::Unreadable,
            ),
        ];
        for (status, body, want) in cases {
            assert_eq!(
                classify(*status, body),
                *want,
                "{status} {}",
                String::from_utf8_lossy(body)
            );
        }
    }

    #[test]
    fn a_refusal_stands_until_its_file_is_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let r = Refusals::new(dir.path());
        assert!(r.get("o/r").is_none());
        r.refuse("o/r", 7, "public").unwrap();
        let got = r.get("o/r").unwrap();
        assert_eq!((got.repo.as_str(), got.since), ("o/r", 7));
        assert!(r.get("o/other").is_none());
        // A corrupt file still refuses.
        std::fs::write(r.path("o/r"), b"{").unwrap();
        assert!(r.get("o/r").is_some());
        std::fs::remove_file(r.path("o/r")).unwrap();
        assert!(r.get("o/r").is_none());
        let lines = public_refusal_lines("o/r", &r.path("o/r")).join("\n");
        assert!(lines.contains("PERMANENT") && lines.contains("exits 78"));
    }
}
