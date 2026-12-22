// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The editor's workspace: the one directory the GUI reads and writes
//! (docs/GUI.md §2, item 5). Every file access of every GUI package goes through
//! [`Workspace`]; no handler joins a client path onto a directory itself.
//!
//! - A client names a file by a workspace-relative path such as
//!   `plans/train.json`: `/`-separated plain names, no `.` or `..`, no empty
//!   or hidden (`.`-led) component, no `\`, no control character, and an
//!   extension the editor knows ([`READABLE`]). [`check_syntax`] refuses
//!   anything else before the file system is touched.
//! - The root is canonicalized once, when the server starts. A file is read
//!   only when its canonical path (every symlink followed) is under the root,
//!   so a symlink cannot lead out.
//! - A write goes to an existing directory under the root (the web never
//!   creates directories), never through a symlink, and only to a
//!   [`WRITABLE`] extension. It is atomic: a temporary file beside the
//!   target, flushed, then renamed over it.
//! - A write names the version it replaces (the SHA-256 the editor read) or
//!   that it creates a new file, and is refused as stale otherwise. Writing
//!   the bytes a file already holds writes nothing.
//! - The version check and the rename are one step. Writers in this process
//!   queue on one lock; writers in other processes (two servers on one
//!   workspace) queue on an advisory lock of the target's directory, where
//!   the file system has one. A new file is linked into place, which fails
//!   rather than replace a file that appeared meanwhile. Of two writes of
//!   one version, one succeeds and the other is stale.
//!
//! Out of scope: a local user who can already write inside the workspace can
//! race a check against a rename. The threat here is a web page, not a
//! local account.

use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use axum::http::StatusCode;
use sha2::{Digest as _, Sha256};

use super::types::{FileVersion, MAX_FILE_BYTES};

/// Extensions the editor opens.
pub const READABLE: &[&str] = &["json", "star"];
/// Extensions the editor writes. A `.star` script is only ever read.
pub const WRITABLE: &[&str] = &["json"];
/// The longest path a client may name, in bytes.
const MAX_PATH_BYTES: usize = 512;
/// The most components a path may have.
const MAX_DEPTH: usize = 16;
/// A listing stops after this many files and says it was cut.
const MAX_LISTED: usize = 10_000;
/// Directories a listing does not enter.
const SKIPPED_DIRS: &[&str] = &["target", "node_modules"];

/// Why a path or a file operation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The path breaks [`check_syntax`]; the text says how.
    BadPath(String),
    /// The extension is not one the editor opens or, for a write, writes.
    Extension(String),
    /// The path resolves outside the workspace, or the write would go
    /// through a symlink.
    Outside,
    /// No such file, or (for a write) no such directory.
    NotFound,
    /// The path names a directory or a special file.
    NotAFile,
    /// The file or the new bytes are larger than [`MAX_FILE_BYTES`].
    TooLarge(u64),
    /// The file is not the version the caller named. `current` is what it is
    /// now (`None`: it does not exist).
    Stale { current: Option<FileVersion> },
    /// The file system failed.
    Io(String),
}

impl Refusal {
    /// The HTTP status a route answers this refusal with.
    pub fn status(&self) -> StatusCode {
        match self {
            Refusal::BadPath(_) | Refusal::Extension(_) => StatusCode::BAD_REQUEST,
            Refusal::Outside => StatusCode::FORBIDDEN,
            Refusal::NotFound => StatusCode::NOT_FOUND,
            Refusal::NotAFile => StatusCode::BAD_REQUEST,
            Refusal::TooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Refusal::Stale { .. } => StatusCode::CONFLICT,
            Refusal::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::BadPath(why) => write!(f, "invalid workspace path: {why}"),
            Refusal::Extension(ext) => write!(f, "the editor does not handle '{ext}' files here"),
            Refusal::Outside => f.write_str("the path leads outside the workspace"),
            Refusal::NotFound => f.write_str("no such file in the workspace"),
            Refusal::NotAFile => f.write_str("not a regular file"),
            Refusal::TooLarge(n) => write!(f, "{n} bytes is over the {MAX_FILE_BYTES}-byte limit"),
            Refusal::Stale { current: Some(v) } => write!(
                f,
                "the file changed since it was read (it is now {})",
                v.sha256
            ),
            Refusal::Stale { current: None } => {
                f.write_str("the file was removed since it was read")
            }
            Refusal::Io(e) => write!(f, "file system error: {e}"),
        }
    }
}

impl std::error::Error for Refusal {}

fn io(e: std::io::Error) -> Refusal {
    Refusal::Io(e.to_string())
}

/// Lower-case hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// The version of `bytes` at `path`.
fn version(path: &str, bytes: &[u8]) -> FileVersion {
    FileVersion {
        path: path.to_string(),
        sha256: sha256_hex(bytes),
        bytes: bytes.len() as u64,
    }
}

/// Write `bytes` to the new file `tmp` (with `perms`, when replacing a file)
/// and flush it.
fn write_temp(
    tmp: &Path,
    bytes: &[u8],
    perms: Option<std::fs::Permissions>,
) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)?;
    if let Some(perms) = perms {
        file.set_permissions(perms)?;
    }
    file.write_all(bytes)?;
    file.sync_all()
}

/// Give the file `tmp` the name `target` only if no file has it: a hard link
/// fails with `AlreadyExists` where a rename would replace. On a file system
/// without hard links it falls back to a rename; the version check, made
/// under the write locks, found no file there.
fn link_new(tmp: &Path, target: &Path) -> std::io::Result<()> {
    match std::fs::hard_link(tmp, target) {
        Ok(()) => {
            // The file has its name; a leftover temporary name is harmless.
            let _ = std::fs::remove_file(tmp);
            Ok(())
        }
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            std::fs::rename(tmp, target)
        }
        Err(e) => Err(e),
    }
}

/// Make a new name in `dir` durable. A failure leaves the new file in place,
/// which is what the caller asked for.
fn sync_dir(dir: &Path) {
    if let Ok(dir) = std::fs::File::open(dir) {
        let _ = dir.sync_all();
    }
}

/// An exclusive advisory lock on the directory `dir`, held until the file is
/// dropped, so writers in other processes queue behind this one. `None` where
/// the platform or the file system has no such lock (Windows, some network
/// file systems): there only this process's writers are serialized, which
/// the module's scope allows (a local user is not the threat).
fn lock_dir(dir: &Path) -> Option<std::fs::File> {
    #[cfg(unix)]
    {
        let file = std::fs::File::open(dir).ok()?;
        file.lock().ok().map(|()| file)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        None
    }
}

/// What is at `target` now: the target itself, never what a link points at.
/// The version, the bytes and the permissions of a regular file; `None` for
/// no file.
fn current_at(
    target: &Path,
    rel: &str,
) -> Result<Option<(FileVersion, Vec<u8>, std::fs::Permissions)>, Refusal> {
    match std::fs::symlink_metadata(target) {
        Ok(meta) if meta.file_type().is_symlink() => Err(Refusal::Outside),
        Ok(meta) if !meta.is_file() => Err(Refusal::NotAFile),
        Ok(meta) => {
            if meta.len() > MAX_FILE_BYTES as u64 {
                return Err(Refusal::TooLarge(meta.len()));
            }
            let old = std::fs::read(target).map_err(io)?;
            Ok(Some((version(rel, &old), old, meta.permissions())))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(e)),
    }
}

/// The extension of `rel`, if it is one of `allowed`.
fn extension_in<'a>(rel: &'a str, allowed: &[&str]) -> Result<&'a str, Refusal> {
    let ext = rel.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
    if allowed.contains(&ext) {
        Ok(ext)
    } else {
        Err(Refusal::Extension(ext.to_string()))
    }
}

/// Check the form of a client's workspace path, before any file system call.
pub fn check_syntax(rel: &str) -> Result<(), Refusal> {
    let bad = |why: &str| Err(Refusal::BadPath(why.to_string()));
    if rel.is_empty() {
        return bad("empty");
    }
    if rel.len() > MAX_PATH_BYTES {
        return bad("too long");
    }
    if rel.starts_with('/') {
        return bad("absolute");
    }
    if rel.chars().any(|c| c == '\\' || c.is_control()) {
        return bad("backslash or control character");
    }
    let parts: Vec<&str> = rel.split('/').collect();
    if parts.len() > MAX_DEPTH {
        return bad("too deep");
    }
    for part in &parts {
        if part.is_empty() {
            return bad("empty component");
        }
        if *part == "." || *part == ".." {
            return bad("'.' or '..' component");
        }
        if part.starts_with('.') {
            return bad("hidden component");
        }
        if part.len() > 255 {
            return bad("component too long");
        }
    }
    // Belt and braces: what the platform parses must be plain names too
    // (on Windows `C:` is a prefix, which the rules above do not see).
    if !Path::new(rel)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
    {
        return bad("not a plain relative path");
    }
    extension_in(rel, READABLE).map(|_| ())
}

/// One file of a [`Listing`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ListedFile {
    /// Workspace-relative, `/`-separated.
    pub path: String,
    pub bytes: u64,
}

/// The files the editor can open, sorted by path.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Listing {
    pub files: Vec<ListedFile>,
    /// The walk stopped at the file limit.
    pub truncated: bool,
}

/// The editor's workspace root. See the module documentation.
#[derive(Debug)]
pub struct Workspace {
    root: PathBuf,
    tmp_counter: AtomicU64,
    /// Held from a write's version check to its rename, so two writes in
    /// this process cannot both pass the check.
    writing: Mutex<()>,
}

impl Workspace {
    /// The workspace at `root`, which must be an existing directory. It is
    /// canonicalized here, once.
    pub fn open(root: &Path) -> std::io::Result<Self> {
        let root = std::fs::canonicalize(root)?;
        if !root.is_dir() {
            return Err(std::io::Error::other(format!(
                "workspace {} is not a directory",
                root.display()
            )));
        }
        Ok(Self {
            root,
            tmp_counter: AtomicU64::new(0),
            writing: Mutex::new(()),
        })
    }

    /// The canonical root.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The canonical path of the existing regular file `rel`, inside the
    /// root after every symlink is followed.
    pub fn existing(&self, rel: &str) -> Result<PathBuf, Refusal> {
        check_syntax(rel)?;
        let real = match std::fs::canonicalize(self.root.join(rel)) {
            Ok(p) => p,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(Refusal::NotFound),
            Err(e) => return Err(io(e)),
        };
        if !real.starts_with(&self.root) {
            return Err(Refusal::Outside);
        }
        let meta = std::fs::metadata(&real).map_err(io)?;
        if !meta.is_file() {
            return Err(Refusal::NotAFile);
        }
        Ok(real)
    }

    /// The bytes of file `rel` and their version.
    pub fn read(&self, rel: &str) -> Result<(Vec<u8>, FileVersion), Refusal> {
        let real = self.existing(rel)?;
        let len = std::fs::metadata(&real).map_err(io)?.len();
        if len > MAX_FILE_BYTES as u64 {
            return Err(Refusal::TooLarge(len));
        }
        let bytes = std::fs::read(&real).map_err(io)?;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(Refusal::TooLarge(bytes.len() as u64));
        }
        let v = version(rel, &bytes);
        Ok((bytes, v))
    }

    /// Write `bytes` to `rel`, replacing the version `base` names, or
    /// creating the file when `base` is `None`. Returns the new version and
    /// whether anything was written (`false`: the file already held these
    /// bytes).
    ///
    /// The check of `base` and the rename are one step (see the module
    /// documentation): of concurrent writes naming one version, exactly one
    /// succeeds and the rest are [`Refusal::Stale`]. It blocks while another
    /// write holds the locks; call it from a blocking task.
    pub fn write(
        &self,
        rel: &str,
        bytes: &[u8],
        base: Option<&str>,
    ) -> Result<(FileVersion, bool), Refusal> {
        check_syntax(rel)?;
        extension_in(rel, WRITABLE)?;
        if bytes.len() > MAX_FILE_BYTES {
            return Err(Refusal::TooLarge(bytes.len() as u64));
        }
        let (parent_rel, name) = match rel.rsplit_once('/') {
            Some((p, n)) => (Some(p), n),
            None => (None, rel),
        };
        let parent = match parent_rel {
            None => self.root.clone(),
            Some(p) => match std::fs::canonicalize(self.root.join(p)) {
                Ok(p) => p,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(Refusal::NotFound);
                }
                Err(e) => return Err(io(e)),
            },
        };
        if !parent.starts_with(&self.root) {
            return Err(Refusal::Outside);
        }
        if !parent.is_dir() {
            return Err(Refusal::NotFound);
        }
        let target = parent.join(name);
        // From here to the rename, no other writer of this file runs: this
        // process's wait on `writing`, other processes' on the directory.
        let _in_process = self.writing.lock().unwrap_or_else(PoisonError::into_inner);
        let _across_processes = lock_dir(&parent);
        let current = current_at(&target, rel)?;
        match (&current, base) {
            (Some((v, _, _)), Some(base)) if v.sha256 == base => {}
            (None, None) => {}
            (current, _) => {
                return Err(Refusal::Stale {
                    current: current.as_ref().map(|(v, _, _)| v.clone()),
                });
            }
        }
        let new = version(rel, bytes);
        if let Some((_, old, _)) = &current
            && old.as_slice() == bytes
        {
            return Ok((new, false));
        }
        let n = self.tmp_counter.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".{name}.blut-web-{}-{n}.tmp", std::process::id()));
        let perms = current.as_ref().map(|(_, _, perms)| perms.clone());
        if let Err(e) = write_temp(&tmp, bytes, perms) {
            let _ = std::fs::remove_file(&tmp);
            return Err(io(e));
        }
        let placed = match &current {
            Some(_) => std::fs::rename(&tmp, &target),
            None => link_new(&tmp, &target),
        };
        if let Err(e) = placed {
            let _ = std::fs::remove_file(&tmp);
            if current.is_none() && e.kind() == std::io::ErrorKind::AlreadyExists {
                // A writer that takes no lock created the file after the
                // check; it is not overwritten.
                let now = current_at(&target, rel).ok().flatten();
                return Err(Refusal::Stale {
                    current: now.map(|(v, _, _)| v),
                });
            }
            return Err(io(e));
        }
        sync_dir(&parent);
        Ok((new, true))
    }

    /// Every file under the root the editor can open: hidden entries,
    /// `target` and `node_modules` skipped, symlinks never followed.
    pub fn list(&self) -> Result<Listing, Refusal> {
        let mut files = Vec::new();
        let mut truncated = false;
        let mut stack = vec![(self.root.clone(), String::new(), 0usize)];
        while let Some((dir, prefix, depth)) = stack.pop() {
            for entry in std::fs::read_dir(&dir).map_err(io)? {
                let entry = entry.map_err(io)?;
                let Ok(name) = entry.file_name().into_string() else {
                    continue; // not UTF-8: a client could not name it
                };
                if name.starts_with('.') {
                    continue;
                }
                let rel = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                // `DirEntry::file_type` does not follow a symlink.
                let kind = entry.file_type().map_err(io)?;
                if kind.is_dir() {
                    if depth + 1 < MAX_DEPTH && !SKIPPED_DIRS.contains(&name.as_str()) {
                        stack.push((entry.path(), rel, depth + 1));
                    }
                } else if kind.is_file() && check_syntax(&rel).is_ok() {
                    if files.len() == MAX_LISTED {
                        truncated = true;
                        break;
                    }
                    let bytes = entry.metadata().map_err(io)?.len();
                    files.push(ListedFile { path: rel, bytes });
                }
            }
            if truncated {
                break;
            }
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(Listing { files, truncated })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws() -> (tempfile::TempDir, Workspace) {
        let td = tempfile::tempdir().unwrap();
        let root = td.path().join("ws");
        std::fs::create_dir_all(root.join("plans")).unwrap();
        std::fs::write(root.join("plans/a.json"), b"{\"name\":\"a\"}").unwrap();
        let ws = Workspace::open(&root).unwrap();
        (td, ws)
    }

    #[test]
    fn traversal_and_odd_paths_are_refused_before_any_file_call() {
        for bad in [
            "",
            "/etc/passwd.json",
            "../x.json",
            "plans/../../x.json",
            "plans/./a.json",
            "plans//a.json",
            ".git/config.json",
            "plans/.hidden.json",
            "plans\\a.json",
            "a\u{0}.json",
            "plans/a.json/",
        ] {
            assert!(
                matches!(check_syntax(bad), Err(Refusal::BadPath(_))),
                "{bad:?}: {:?}",
                check_syntax(bad)
            );
        }
        assert!(matches!(
            check_syntax("plans/a.txt"),
            Err(Refusal::Extension(_))
        ));
        assert!(matches!(check_syntax("noext"), Err(Refusal::Extension(_))));
        check_syntax("plans/a.json").unwrap();
        check_syntax("s.star").unwrap();
    }

    #[test]
    fn a_file_is_read_with_its_version() {
        let (_td, ws) = ws();
        let (bytes, v) = ws.read("plans/a.json").unwrap();
        assert_eq!(bytes, b"{\"name\":\"a\"}");
        assert_eq!(v.sha256, sha256_hex(&bytes));
        assert_eq!(v.bytes, bytes.len() as u64);
        assert_eq!(ws.read("plans/none.json").unwrap_err(), Refusal::NotFound);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_out_of_the_workspace_is_not_followed() {
        let (td, ws) = ws();
        let secret = td.path().join("secret.json");
        std::fs::write(&secret, b"{\"k\":1}").unwrap();
        std::os::unix::fs::symlink(&secret, ws.root().join("plans/link.json")).unwrap();
        std::os::unix::fs::symlink(td.path(), ws.root().join("up")).unwrap();
        assert_eq!(ws.read("plans/link.json").unwrap_err(), Refusal::Outside);
        assert_eq!(ws.read("up/secret.json").unwrap_err(), Refusal::Outside);
        // Writes neither replace the link nor go through a linked directory.
        let (_, v) = ws.read("plans/a.json").unwrap();
        assert_eq!(
            ws.write("plans/link.json", b"{}", Some(&v.sha256))
                .unwrap_err(),
            Refusal::Outside
        );
        assert_eq!(
            ws.write("up/new.json", b"{}", None).unwrap_err(),
            Refusal::Outside
        );
        assert_eq!(std::fs::read(&secret).unwrap(), b"{\"k\":1}");
        assert!(!td.path().join("new.json").exists());
        // A link inside the workspace is fine to read.
        std::os::unix::fs::symlink(ws.root().join("plans/a.json"), ws.root().join("b.json"))
            .unwrap();
        ws.read("b.json").unwrap();
        // And a listing does not follow either link.
        let listed: Vec<String> = ws
            .list()
            .unwrap()
            .files
            .into_iter()
            .map(|f| f.path)
            .collect();
        assert_eq!(listed, ["plans/a.json"]);
    }

    #[test]
    fn writes_name_the_version_they_replace() {
        let (_td, ws) = ws();
        let (_, v) = ws.read("plans/a.json").unwrap();
        // Creating over an existing file, or replacing a version that is not
        // there, is stale; nothing is written.
        let stale = ws.write("plans/a.json", b"{}", None).unwrap_err();
        assert_eq!(
            stale,
            Refusal::Stale {
                current: Some(v.clone())
            }
        );
        assert_eq!(stale.status(), StatusCode::CONFLICT);
        assert!(matches!(
            ws.write("plans/a.json", b"{}", Some("0000")),
            Err(Refusal::Stale { current: Some(_) })
        ));
        assert!(matches!(
            ws.write("plans/gone.json", b"{}", Some(&v.sha256)),
            Err(Refusal::Stale { current: None })
        ));
        assert_eq!(ws.read("plans/a.json").unwrap().1, v);
        // The right version is replaced.
        let (new, wrote) = ws
            .write("plans/a.json", b"{\"name\":\"b\"}", Some(&v.sha256))
            .unwrap();
        assert!(wrote);
        assert_eq!(ws.read("plans/a.json").unwrap().1, new);
        // A new file is created; its directory must exist.
        ws.write("c.json", b"[]", None).unwrap();
        assert_eq!(
            ws.write("missing/c.json", b"[]", None).unwrap_err(),
            Refusal::NotFound
        );
        // `.star` is read-only.
        assert!(matches!(
            ws.write("s.star", b"x", None),
            Err(Refusal::Extension(_))
        ));
        // No temporary file is left behind.
        let leftovers: Vec<_> = std::fs::read_dir(ws.root().join("plans"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    /// One racing writer's bytes and what its write returned.
    type Outcome = (Vec<u8>, Result<(FileVersion, bool), Refusal>);

    /// `writers` threads, released together, each write `rel` with `base`
    /// through `spaces[i % spaces.len()]`, each its own bytes (unique to the
    /// round, so none is a no-op save). Returns the result of each, by
    /// writer.
    fn race(
        spaces: &[&Workspace],
        writers: usize,
        round: usize,
        rel: &str,
        base: Option<&str>,
    ) -> Vec<Outcome> {
        let start = std::sync::Barrier::new(writers);
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..writers)
                .map(|i| {
                    let (ws, start) = (spaces[i % spaces.len()], &start);
                    s.spawn(move || {
                        let bytes = format!("{{\"round\":{round},\"writer\":{i}}}").into_bytes();
                        start.wait();
                        let result = ws.write(rel, &bytes, base);
                        (bytes, result)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    /// Of `results`, exactly one wrote, every other is stale and names the
    /// winner's version, and the file holds the winner's bytes.
    fn exactly_one_won(ws: &Workspace, rel: &str, round: usize, results: &[Outcome]) {
        let won: Vec<_> = results
            .iter()
            .filter_map(|(bytes, r)| match r {
                Ok((v, true)) => Some((bytes, v)),
                _ => None,
            })
            .collect();
        assert_eq!(won.len(), 1, "round {round}: {results:?}");
        let (bytes, v) = won[0];
        for (_, r) in results {
            match r {
                Ok((_, true)) => {}
                Err(Refusal::Stale { current }) => {
                    assert_eq!(current.as_ref(), Some(v), "round {round}");
                }
                other => panic!("round {round}: {other:?}"),
            }
        }
        assert_eq!(&ws.read(rel).unwrap().0, bytes, "round {round}");
    }

    /// Two saves of one version: one wins, the other gets 409 (GUI.md §2
    /// item 5), never two "written" answers with one save lost. Two
    /// `Workspace`s on one root stand for two servers, which share no
    /// in-process lock.
    #[test]
    fn concurrent_writes_of_one_version_let_exactly_one_through() {
        let (_td, ws) = ws();
        let other = Workspace::open(ws.root()).unwrap();
        for spaces in [vec![&ws], vec![&ws, &other]] {
            for round in 0..40 {
                let (_, v) = ws.read("plans/a.json").unwrap();
                let results = race(&spaces, 8, round, "plans/a.json", Some(&v.sha256));
                exactly_one_won(&ws, "plans/a.json", round, &results);
            }
        }
    }

    /// Two creates of one new file: one creates it, the other is stale and
    /// does not overwrite it.
    #[test]
    fn concurrent_creates_of_one_file_let_exactly_one_through() {
        let (_td, ws) = ws();
        let other = Workspace::open(ws.root()).unwrap();
        for (n, spaces) in [vec![&ws], vec![&ws, &other]].into_iter().enumerate() {
            for round in 0..40 {
                let rel = format!("plans/new-{n}-{round}.json");
                let results = race(&spaces, 8, round, &rel, None);
                exactly_one_won(&ws, &rel, round, &results);
            }
        }
        let leftovers: Vec<_> = std::fs::read_dir(ws.root().join("plans"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    /// A file that appears between the check and the link (a writer that
    /// takes no lock) is not replaced: the create is stale.
    #[test]
    fn a_create_never_replaces_a_file_that_appeared() {
        let (_td, ws) = ws();
        let tmp = ws.root().join("plans/.x.tmp");
        let target = ws.root().join("plans/x.json");
        std::fs::write(&tmp, b"mine").unwrap();
        std::fs::write(&target, b"theirs").unwrap();
        assert_eq!(
            link_new(&tmp, &target).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
        std::fs::remove_file(&target).unwrap();
        link_new(&tmp, &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"mine");
        assert!(!tmp.exists(), "the temporary name is gone");
    }

    #[test]
    fn saving_the_bytes_already_there_writes_nothing() {
        let (_td, ws) = ws();
        let path = ws.root().join("plans/a.json");
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        let (bytes, v) = ws.read("plans/a.json").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (again, wrote) = ws.write("plans/a.json", &bytes, Some(&v.sha256)).unwrap();
        assert!(!wrote);
        assert_eq!(again, v);
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            before
        );
    }

    #[test]
    fn oversized_files_are_refused_both_ways() {
        let (_td, ws) = ws();
        let big = vec![b' '; MAX_FILE_BYTES + 1];
        assert!(matches!(
            ws.write("big.json", &big, None),
            Err(Refusal::TooLarge(_))
        ));
        std::fs::write(ws.root().join("big.json"), &big).unwrap();
        assert!(matches!(ws.read("big.json"), Err(Refusal::TooLarge(_))));
    }

    #[test]
    fn the_listing_skips_hidden_build_and_foreign_files() {
        let (_td, ws) = ws();
        let root = ws.root();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/x.json"), b"{}").unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(root.join("target/y.json"), b"{}").unwrap();
        std::fs::write(root.join("notes.txt"), b"hi").unwrap();
        std::fs::write(root.join("s.star"), b"def build(args): pass").unwrap();
        let listing = ws.list().unwrap();
        let paths: Vec<&str> = listing.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, ["plans/a.json", "s.star"]);
        assert!(!listing.truncated);
    }
}
