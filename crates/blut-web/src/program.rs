// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The programs blut-web starts (`--cli`, `--dsl`), resolved to absolute
//! paths once, when the server starts (docs/GUI.md §2, item 8).
//!
//! A program named by a relative path is found from the directory it is
//! started in, and so is a bare name found through a relative `PATH` entry.
//! The GUI starts its runs from the workspace and the exec bridge from
//! wherever blut-web was started, so one `--cli` could name two files, one of
//! them inside the directory the editor writes to. [`resolve`] fixes the file
//! first:
//!
//! - a path with a separator (`bin/blut`, `./blut`, `/usr/bin/blut`) is taken
//!   against `cwd`, the directory blut-web was started from;
//! - a bare name (`blut`) is looked up in the absolute directories of `PATH`,
//!   in order; an empty or relative entry is skipped;
//! - what it names must be an executable regular file (an `x` bit on Unix);
//! - the answer is that file's directory, canonicalized, joined with its file
//!   name as given. A symlink there stays the name that is started, so a tool
//!   sees the name it was installed as; [`inside`] checks both the link and
//!   the file it leads to.
//!
//! [`command`] starts only an absolute path.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// `program`, resolved from `cwd` and the `PATH` value `path_var` (see the
/// module documentation). The error says why it was not found.
pub fn resolve(program: &Path, cwd: &Path, path_var: Option<&OsStr>) -> Result<PathBuf, String> {
    if program.as_os_str().is_empty() {
        return Err("an empty program name".into());
    }
    if has_separator(program) {
        if !cwd.is_absolute() {
            return Err(format!(
                "the start directory {} is not absolute",
                cwd.display()
            ));
        }
        let candidate = cwd.join(program);
        executable(&candidate).map_err(|why| format!("{}: {why}", candidate.display()))?;
        return absolute(&candidate);
    }
    let dirs: Vec<PathBuf> = path_var
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    for dir in dirs.iter().filter(|d| d.is_absolute()) {
        for name in names(program.as_os_str()) {
            let candidate = dir.join(name);
            if executable(&candidate).is_ok() {
                return absolute(&candidate);
            }
        }
    }
    Err(format!(
        "no executable {} in an absolute PATH directory (a relative or empty \
         PATH entry is not searched); give its path instead",
        program.display()
    ))
}

/// [`resolve`] from this process's working directory and `PATH`.
pub fn resolve_here(program: &Path) -> Result<PathBuf, String> {
    let cwd = std::env::current_dir()
        .map_err(|e| format!("the current directory cannot be read: {e}"))?;
    resolve(program, &cwd, std::env::var_os("PATH").as_deref())
}

/// Whether `program`, or the file a symlink there leads to, lies under
/// `root`, which must be canonical.
pub fn inside(program: &Path, root: &Path) -> bool {
    program.starts_with(root)
        || std::fs::canonicalize(program).is_ok_and(|real| real.starts_with(root))
}

/// A command for `program`, which must be absolute: a path [`resolve`]
/// answered. Anything else is refused with `NotFound`, never looked up in
/// `PATH` or taken against a working directory.
pub fn command(program: &Path) -> std::io::Result<std::process::Command> {
    if !program.is_absolute() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "{} was not found when blut-web started; install it and restart blut-web",
                program.display()
            ),
        ));
    }
    Ok(std::process::Command::new(program))
}

/// Whether `program` is a bare name, looked up in `PATH`: not empty and
/// with no path separator.
pub fn is_bare(program: &Path) -> bool {
    !program.as_os_str().is_empty() && !has_separator(program)
}

/// Whether `program` holds a path separator: then it names a file by path,
/// and is never looked up in `PATH` (as `execvp` does).
fn has_separator(program: &Path) -> bool {
    program
        .as_os_str()
        .as_encoded_bytes()
        .iter()
        .any(|&b| b.is_ascii() && std::path::is_separator(char::from(b)))
}

/// The file names a bare `program` is found under: with the platform's
/// executable suffix first, where it has one.
fn names(program: &OsStr) -> Vec<std::ffi::OsString> {
    let mut names = Vec::with_capacity(2);
    if !std::env::consts::EXE_SUFFIX.is_empty() {
        let mut with_suffix = program.to_os_string();
        with_suffix.push(std::env::consts::EXE_SUFFIX);
        names.push(with_suffix);
    }
    names.push(program.to_os_string());
    names
}

/// `Ok` when `path` (every symlink followed) is a regular file this user
/// could run.
fn executable(path: &Path) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err("not executable".into());
        }
    }
    Ok(())
}

/// `candidate`'s canonical directory joined with its file name.
fn absolute(candidate: &Path) -> Result<PathBuf, String> {
    let (Some(dir), Some(name)) = (candidate.parent(), candidate.file_name()) else {
        return Err(format!("{} names no file", candidate.display()));
    };
    let dir = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir.join(name))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// An executable file at `path` that prints `marker`.
    fn exe(path: &Path, marker: &str) {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("#!/bin/sh\necho {marker}\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn root() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        (dir, root)
    }

    #[test]
    fn a_path_with_a_separator_is_taken_against_the_start_directory() {
        let (_dir, root) = root();
        let start = root.join("start");
        exe(&start.join("bin/blut"), "start");
        let found = resolve(Path::new("bin/blut"), &start, None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        let found = resolve(Path::new("./bin/../bin/blut"), &start, None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        // An absolute path is itself, wherever blut-web started.
        let found = resolve(&start.join("bin/blut"), Path::new("/"), None).unwrap();
        assert_eq!(found, start.join("bin/blut"));
        // A path is never looked up in PATH.
        let path = std::env::join_paths([start.join("bin")]).unwrap();
        let why = resolve(Path::new("./blut"), &root, Some(&path)).unwrap_err();
        assert!(why.contains("No such file"), "{why}");
    }

    #[test]
    fn a_bare_name_is_found_only_in_absolute_path_directories() {
        let (_dir, root) = root();
        let start = root.join("start");
        exe(&start.join("bin/blut"), "relative");
        exe(&start.join("blut"), "empty");
        exe(&root.join("abs/blut"), "absolute");
        // A relative entry and an empty one (the start directory) come
        // first, and both hold a `blut`: neither is searched.
        let path = std::env::join_paths([
            PathBuf::from("bin"),
            PathBuf::new(),
            PathBuf::from("."),
            root.join("abs"),
        ])
        .unwrap();
        let found = resolve(Path::new("blut"), &start, Some(&path)).unwrap();
        assert_eq!(found, root.join("abs/blut"));
        // A relative entry that does lead to a `blut` from this process's
        // own directory is skipped as well.
        let here = std::env::current_dir().unwrap();
        let up: PathBuf = here.components().skip(1).map(|_| "..").collect();
        let relative = up.join(start.join("bin").strip_prefix("/").unwrap());
        assert!(relative.is_relative() && relative.join("blut").is_file());
        let path = std::env::join_paths([relative, root.join("abs")]).unwrap();
        let found = resolve(Path::new("blut"), &start, Some(&path)).unwrap();
        assert_eq!(found, root.join("abs/blut"));
        // With only relative entries it is not found at all.
        let path = std::env::join_paths(["bin", "", "."]).unwrap();
        let why = resolve(Path::new("blut"), &start, Some(&path)).unwrap_err();
        assert!(why.contains("absolute PATH directory"), "{why}");
        let why = resolve(Path::new("blut"), &start, None).unwrap_err();
        assert!(why.contains("absolute PATH directory"), "{why}");
    }

    #[test]
    fn only_an_executable_regular_file_resolves() {
        use std::os::unix::fs::PermissionsExt as _;
        let (_dir, root) = root();
        let first = root.join("first");
        let second = root.join("second");
        // A directory named `blut`, then a `blut` that is not executable,
        // then the real one.
        std::fs::create_dir_all(first.join("blut")).unwrap();
        exe(&second.join("blut"), "x");
        std::fs::set_permissions(second.join("blut"), std::fs::Permissions::from_mode(0o644))
            .unwrap();
        exe(&root.join("third/blut"), "x");
        let path = std::env::join_paths([&first, &second, &root.join("third")]).unwrap();
        let found = resolve(Path::new("blut"), &root, Some(&path)).unwrap();
        assert_eq!(found, root.join("third/blut"));
        let why = resolve(Path::new("second/blut"), &root, None).unwrap_err();
        assert!(why.contains("not executable"), "{why}");
        let why = resolve(Path::new("first/blut"), &root, None).unwrap_err();
        assert!(why.contains("not a regular file"), "{why}");
        let why = resolve(Path::new(""), &root, Some(&path)).unwrap_err();
        assert!(why.contains("empty"), "{why}");
    }

    #[test]
    fn a_symlink_keeps_its_name_and_inside_follows_it() {
        let (_dir, root) = root();
        let ws = root.join("ws");
        exe(&ws.join("blut"), "workspace");
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::os::unix::fs::symlink(ws.join("blut"), root.join("bin/blut")).unwrap();
        // The directory is canonicalized, the file name kept.
        std::os::unix::fs::symlink(root.join("bin"), root.join("linked-bin")).unwrap();
        let found = resolve(Path::new("linked-bin/blut"), &root, None).unwrap();
        assert_eq!(found, root.join("bin/blut"));
        // Outside by its name, inside by the file it leads to.
        assert!(inside(&found, &ws));
        assert!(inside(&ws.join("blut"), &ws));
        assert!(!inside(&root.join("bin/blut"), &root.join("elsewhere")));
    }

    #[test]
    fn command_starts_only_an_absolute_path() {
        let err = command(Path::new("blut")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("restart"), "{err}");
        assert!(command(Path::new("bin/blut")).is_err());
        assert!(command(Path::new("/bin/true")).is_ok());
    }
}
