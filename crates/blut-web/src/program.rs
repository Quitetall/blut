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
//! - the answer is that file, canonical: every symlink on the way, the last
//!   one included, is followed once, here. What starts later is that file,
//!   whatever a link in the chain is pointed at after start-up. The program
//!   sees the canonical path as its `argv[0]`.
//!
//! [`command`] starts only an absolute path, and hands it the search lists
//! of this process's environment ([`SEARCH_PATHS`]) cut to their absolute
//! entries: a program started in the workspace never finds a program,
//! library or module there through an entry that is relative to it.

use std::ffi::{OsStr, OsString};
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
        return canonical(&candidate);
    }
    let dirs: Vec<PathBuf> = path_var
        .map(|p| std::env::split_paths(p).collect())
        .unwrap_or_default();
    for dir in dirs.iter().filter(|d| d.is_absolute()) {
        for name in names(program.as_os_str()) {
            let candidate = dir.join(name);
            if executable(&candidate).is_ok() {
                return canonical(&candidate);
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
/// `root`, which must be canonical. A path [`resolve`] answered is canonical
/// already; the second check covers a path that is not.
pub fn inside(program: &Path, root: &Path) -> bool {
    program.starts_with(root)
        || std::fs::canonicalize(program).is_ok_and(|real| real.starts_with(root))
}

/// The environment variables that list directories a program searches for
/// another program (`PATH`), a shared library (`LD_LIBRARY_PATH`) or a
/// Python module (`PYTHONPATH`). An empty or relative entry in any of them
/// is found from the working directory of the process that reads it.
pub const SEARCH_PATHS: [&str; 3] = ["PATH", "LD_LIBRARY_PATH", "PYTHONPATH"];

/// The absolute entries of `list` (in `PATH` form), in order; `None` when
/// none is left. An empty entry (the working directory) and a relative one
/// are dropped.
pub fn absolute_entries(list: &OsStr) -> Option<OsString> {
    let kept: Vec<PathBuf> = std::env::split_paths(list)
        .filter(|dir| dir.is_absolute())
        .collect();
    if kept.is_empty() {
        return None;
    }
    std::env::join_paths(kept).ok()
}

/// What [`command`] changes in the environment a child inherits, given the
/// value `get` reads for each of [`SEARCH_PATHS`]: a list with a relative or
/// empty entry is set to its absolute entries, or removed when it has none
/// (an empty `PATH` would mean the working directory). A list that is
/// already absolute, or not set, is left alone.
pub fn search_path_overrides(
    get: impl Fn(&str) -> Option<OsString>,
) -> Vec<(&'static str, Option<OsString>)> {
    SEARCH_PATHS
        .iter()
        .filter_map(|&var| {
            let value = get(var)?;
            let kept = absolute_entries(&value);
            (kept.as_deref() != Some(value.as_os_str())).then_some((var, kept))
        })
        .collect()
}

/// A command for `program`, which must be absolute: a path [`resolve`]
/// answered. Anything else is refused with `NotFound`, never looked up in
/// `PATH` or taken against a working directory. The child inherits this
/// process's environment with [`SEARCH_PATHS`] cut to their absolute
/// entries ([`search_path_overrides`]), so a working directory set on the
/// command (the workspace, for a run) decides nothing the child looks up.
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
    let mut cmd = std::process::Command::new(program);
    for (var, value) in search_path_overrides(|var| std::env::var_os(var)) {
        match value {
            Some(value) => cmd.env(var, value),
            None => cmd.env_remove(var),
        };
    }
    Ok(cmd)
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

/// `candidate`, canonical: the file it names, every symlink followed.
fn canonical(candidate: &Path) -> Result<PathBuf, String> {
    std::fs::canonicalize(candidate).map_err(|e| format!("{}: {e}", candidate.display()))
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

    /// What `program`, started by [`command`], prints. A script written a
    /// moment ago can fail to start while another test's fork still holds
    /// it open (ETXTBSY): that is retried.
    fn run(program: &Path) -> String {
        for _ in 0..50 {
            match command(program).unwrap().output() {
                Ok(out) => return String::from_utf8_lossy(&out.stdout).into_owned(),
                Err(e) if e.raw_os_error() == Some(26) => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Err(e) => panic!("{}: {e}", program.display()),
            }
        }
        panic!("{} stayed busy", program.display())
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
    fn a_symlink_resolves_to_the_file_it_leads_to_and_inside_follows_it() {
        let (_dir, root) = root();
        let ws = root.join("ws");
        exe(&ws.join("blut"), "workspace");
        std::fs::create_dir_all(root.join("bin")).unwrap();
        std::os::unix::fs::symlink(ws.join("blut"), root.join("bin/blut")).unwrap();
        // A symlinked directory and a symlinked file, both followed.
        std::os::unix::fs::symlink(root.join("bin"), root.join("linked-bin")).unwrap();
        let found = resolve(Path::new("linked-bin/blut"), &root, None).unwrap();
        assert_eq!(found, ws.join("blut"));
        assert!(inside(&found, &ws));
        // A path that is not canonical is checked by the file it leads to.
        assert!(inside(&root.join("bin/blut"), &ws));
        assert!(!inside(&root.join("bin/blut"), &root.join("elsewhere")));
    }

    #[test]
    fn a_symlink_chain_is_followed_once_and_a_later_retarget_changes_nothing() {
        use std::os::unix::fs::symlink;
        // opt-bin/blut -> ws/tools/blut -> real/blut: through the workspace
        // and out again.
        let (_dir, root) = root();
        exe(&root.join("real/blut"), "real");
        exe(&root.join("ws/evil"), "workspace");
        std::fs::create_dir_all(root.join("ws/tools")).unwrap();
        std::fs::create_dir_all(root.join("opt-bin")).unwrap();
        symlink(root.join("real/blut"), root.join("ws/tools/blut")).unwrap();
        symlink(root.join("ws/tools/blut"), root.join("opt-bin/blut")).unwrap();
        let found = resolve(Path::new("opt-bin/blut"), &root, None).unwrap();
        assert_eq!(found, root.join("real/blut"));
        assert!(!inside(&found, &root.join("ws")));
        // The link in the workspace is pointed elsewhere: what was resolved
        // still names the real file, and starts it.
        std::fs::remove_file(root.join("ws/tools/blut")).unwrap();
        symlink(root.join("ws/evil"), root.join("ws/tools/blut")).unwrap();
        assert_eq!(run(&found), "real\n");
        // Resolved again, the same name leads into the workspace now.
        let again = resolve(Path::new("opt-bin/blut"), &root, None).unwrap();
        assert_eq!(again, root.join("ws/evil"));
    }

    #[test]
    fn a_search_list_keeps_only_its_absolute_entries() {
        let os = |s: &str| OsString::from(s);
        assert_eq!(
            absolute_entries(&os("bin::/abs:.:/usr/bin:")),
            Some(os("/abs:/usr/bin"))
        );
        assert_eq!(absolute_entries(&os("/abs")), Some(os("/abs")));
        // Nothing absolute: nothing at all, never an empty list.
        assert_eq!(absolute_entries(&os("")), None);
        assert_eq!(absolute_entries(&os("bin:.:")), None);

        // The overrides: a list with a relative entry is cut, one with
        // nothing absolute is removed, an absolute or unset one is left.
        let env = |var: &str| match var {
            "PATH" => Some(os("bin:/abs:/usr/bin")),
            "LD_LIBRARY_PATH" => Some(os(":lib")),
            "PYTHONPATH" => Some(os("/py")),
            _ => None,
        };
        assert_eq!(
            search_path_overrides(env),
            [
                ("PATH", Some(os("/abs:/usr/bin"))),
                ("LD_LIBRARY_PATH", None)
            ]
        );
        assert!(search_path_overrides(|_| None).is_empty());
        let env = |var: &str| (var == "PYTHONPATH").then(|| os("py"));
        assert_eq!(search_path_overrides(env), [("PYTHONPATH", None)]);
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
