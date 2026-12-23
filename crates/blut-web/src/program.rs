// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The programs blut-web starts (`--cli`, `--dsl`), resolved to absolute
//! paths once, when the server starts, and the environment the GUI starts
//! them with (docs/GUI.md §2, item 8).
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
//! With the GUI on, a [`Launcher`] starts every program blut-web starts: a
//! run, `plan check`, `catalog export`, `blut-dsl` and the exec bridge's
//! launches and cancels. It starts only an absolute path, in a working
//! directory outside the workspace unless it is given one (a run is given
//! the workspace). It hands the program this process's environment, with
//! every variable that leads to a file changed so that it leads to the same
//! file from any working directory, and never into the workspace through a
//! list the program searches ([`Kind`] says which variable gets what):
//!
//! - a search list (`PATH`, `PYTHONPATH`, `LD_LIBRARY_PATH`) and a list of
//!   libraries the dynamic loader loads (`LD_PRELOAD`, `LD_AUDIT`), split as
//!   the program that reads it splits it, keep the entries that are
//!   absolute and lead to something that exists outside the workspace;
//! - a variable that names one file, directory or program (`HOME`,
//!   `BLUT_TRAIN_DATA_DIR`, `BLUT_SYSTEMCTL`, …) and is relative is made
//!   absolute against the directory blut-web was started in, which is how
//!   blut-web itself reads it, or is not passed when that directory is in
//!   the workspace;
//! - a command line (`BLUT_MODEL_GATE_CMD`, `BLUT_REBUILD_CMD`) is passed
//!   only to a program that runs in the directory blut-web was started in.
//!
//! The launcher decides all this once, when the server starts, from the
//! environment and the files that exist then.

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

/// What a [`Launcher`] does with one variable of this process's environment
/// in the environment of a program it starts. [`kind_of`] says which
/// variable is which; a variable it does not name is passed as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Directories searched in order, split like `PATH`
    /// ([`std::env::split_paths`]): `PATH` and `PYTHONPATH`. An entry is kept
    /// when it is absolute and leads to something that exists outside the
    /// workspace. An empty entry (the working directory), a relative one, a
    /// missing one and one that leads into the workspace are dropped.
    SearchList,
    /// `LD_LIBRARY_PATH`: a [`Kind::SearchList`] that the dynamic loader
    /// splits at `;` as well as `:`, and in which it expands `$ORIGIN`,
    /// `$LIB` and `$PLATFORM`. An entry with a `$` in it is dropped too, and
    /// what is kept is joined with `:`.
    LibraryList,
    /// Libraries the dynamic loader loads into every program, split at each
    /// of the given bytes: `LD_PRELOAD` (`:` and space), `LD_AUDIT` (`:`). A
    /// bare name is found through the library path, cut as above, and is
    /// kept. A path is kept when it is absolute, has no `$` in it and leads
    /// to a regular file outside the workspace. What is kept is joined with
    /// `:`.
    LoaderList(&'static [u8]),
    /// One file or directory. A relative value is made absolute against the
    /// directory blut-web was started in, which is how blut-web itself reads
    /// it; when that directory is in the workspace, or unknown, the variable
    /// is not passed. An empty value is not passed. An absolute path and a
    /// URL (`s3://…`) are passed as they are.
    Path,
    /// One program: a bare name, looked up in `PATH` (cut as above), is
    /// passed as it is; a path is treated as a [`Kind::Path`].
    Program,
    /// An XDG base directory. The specification ignores a value that is not
    /// absolute, and so does BLUT; such a value is not passed, so no program
    /// takes it from its working directory either.
    BaseDir,
    /// A command line, run through `sh -c` or split at whitespace: blut-web
    /// cannot tell which of its words are paths. It is passed only to a
    /// program that runs in the directory blut-web was started in, where
    /// its words mean what they meant when blut-web started.
    CommandLine,
}

/// Variables, besides BLUT's own, that name one file or directory BLUT or a
/// program it starts reads: the home and temporary directories, Cargo's and
/// rustup's, and the Python interpreter's. Then BLUT's own whose names do
/// not end in one of [`PATH_SUFFIXES`].
const PATHS: &[&str] = &[
    "HOME",
    "TMPDIR",
    "CARGO_HOME",
    "CARGO_TARGET_DIR",
    "RUSTUP_HOME",
    "PYTHONHOME",
    "PYTHONUSERBASE",
    "PYTHONPYCACHEPREFIX",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "BLUT_TRAIN_POLICY",
    "LAMU_TRAIN_POLICY",
    "BLUT_SLA_RULES",
    "BLUT_COST_LEDGER",
    "BLUT_BUDGET_CAP",
    "BLUT_TRIGGERS",
    "BLUT_PROC_PRESSURE",
    "BLUT_RUN_SUMMARY",
    "BLUT_ADMISSION_READINGS",
    "BLUT_P2P_KEY",
    "BLUT_REMOTE_CACHE",
];

/// BLUT's variables that name a program, whose names do not end in one of
/// [`PROGRAM_SUFFIXES`].
const PROGRAMS: &[&str] = &[
    "BLUT_SYSTEMCTL",
    "BLUT_SYSTEMD_RUN",
    "BLUT_LOGINCTL",
    "BLUT_BUSCTL",
    "BLUT_XPROP",
    "BLUT_KUBECTL",
];

/// The XDG base directories.
const BASE_DIRS: &[&str] = &[
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
];

/// The ends of a `BLUT_*` or `LAMU_*` name that names one file or directory
/// (`BLUT_TRAIN_DATA_DIR`, `BLUT_REGISTRY_DB`, `BLUT_SLA_PATH`,
/// `BLUT_COOKBOOKS_FILE`, `BLUT_BROKER_CONFIG`, `BLUT_SYSFS_ROOT`,
/// `BLUT_HOME`, a trainer script's `BLUT_<NAME>_PY`).
const PATH_SUFFIXES: &[&str] = &[
    "_DIR", "_DB", "_PATH", "_FILE", "_CONFIG", "_ROOT", "_HOME", "_PY",
];

/// The ends of a `BLUT_*` or `LAMU_*` name that names one program
/// (`BLUT_DSL_BIN`, `BLUT_TRAIN_PYTHON`, `BLUT_SSH_PROGRAM`).
const PROGRAM_SUFFIXES: &[&str] = &["_BIN", "_PYTHON", "_PROGRAM"];

/// The end of a `BLUT_*` or `LAMU_*` name that holds a command line
/// (`BLUT_MODEL_GATE_CMD`, `BLUT_REBUILD_CMD`).
const COMMAND_SUFFIX: &str = "_CMD";

/// What a [`Launcher`] does with the variable `name`; `None` when it passes
/// it as it is.
pub fn kind_of(name: &str) -> Option<Kind> {
    let kind = match name {
        "PATH" | "PYTHONPATH" => Kind::SearchList,
        "LD_LIBRARY_PATH" => Kind::LibraryList,
        "LD_PRELOAD" => Kind::LoaderList(b": "),
        "LD_AUDIT" => Kind::LoaderList(b":"),
        _ if BASE_DIRS.contains(&name) => Kind::BaseDir,
        _ if PATHS.contains(&name) => Kind::Path,
        _ if PROGRAMS.contains(&name) => Kind::Program,
        _ if !(name.starts_with("BLUT_") || name.starts_with("LAMU_")) => return None,
        _ if name.ends_with(COMMAND_SUFFIX) => Kind::CommandLine,
        _ if PROGRAM_SUFFIXES.iter().any(|end| name.ends_with(end)) => Kind::Program,
        _ if PATH_SUFFIXES.iter().any(|end| name.ends_with(end)) => Kind::Path,
        _ => return None,
    };
    Some(kind)
}

/// Starts the programs of a GUI (see the module documentation): only an
/// absolute path, with the environment this process had when the launcher
/// was made, changed as [`Kind`] says, so that no variable leads the
/// program into the workspace through a list it searches, and a relative
/// one means what it means to blut-web.
#[derive(Clone)]
pub struct Launcher {
    /// The directory blut-web was started in, canonical, when it is known
    /// and outside the workspace.
    start: Option<PathBuf>,
    /// Where a program runs unless it is given a directory.
    dir: PathBuf,
    /// What changes in every program's environment: a new value, or `None`
    /// to remove the variable.
    env: Vec<(OsString, Option<OsString>)>,
    /// The [`Kind::CommandLine`] variables that are set: removed for a
    /// program that does not run in `start`.
    command_lines: Vec<OsString>,
    /// What was dropped or not passed, and why: one line each.
    notes: Vec<String>,
}

impl Launcher {
    /// A launcher for this process's environment and working directory
    /// (see [`Launcher::new`]).
    pub fn from_env(root: &Path, fallback: &Path) -> Self {
        let start = std::env::current_dir().ok();
        Self::new(root, start.as_deref(), fallback, std::env::vars_os())
    }

    /// A launcher for a GUI whose workspace has the canonical root `root`,
    /// in a server started in `start` (`None` when that could not be read)
    /// with the environment `vars`. A program runs in `start` when that lies
    /// outside the workspace, else in `fallback`, which must lie outside it
    /// (the GUI's state dir).
    pub fn new(
        root: &Path,
        start: Option<&Path>,
        fallback: &Path,
        vars: impl IntoIterator<Item = (OsString, OsString)>,
    ) -> Self {
        let start = start
            .and_then(|dir| std::fs::canonicalize(dir).ok())
            .filter(|dir| !dir.starts_with(root));
        let mut launcher = Self {
            dir: start.clone().unwrap_or_else(|| fallback.to_path_buf()),
            start,
            env: Vec::new(),
            command_lines: Vec::new(),
            notes: Vec::new(),
        };
        for (name, value) in vars {
            let Some(kind) = name.to_str().and_then(kind_of) else {
                continue;
            };
            let label = name.to_string_lossy().into_owned();
            let change = change(kind, &value, root, launcher.start.as_deref(), &mut |what| {
                launcher.notes.push(format!("{label}: {what}"))
            });
            match change {
                Change::Keep => {}
                Change::Set(value) => launcher.env.push((name, Some(value))),
                Change::Remove => launcher.env.push((name, None)),
                Change::CommandLine => launcher.command_lines.push(name),
            }
        }
        launcher
    }

    /// The directory a program runs in when [`Launcher::command`] starts
    /// it: blut-web's start directory, or the fallback when that is in the
    /// workspace.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// What changes in the environment of every program: a variable set to
    /// a new value, or removed (`None`). The [`Kind::CommandLine`]
    /// variables are not in it.
    pub fn changes(&self) -> &[(OsString, Option<OsString>)] {
        &self.env
    }

    /// What was dropped from a list or not passed, and why, one line each,
    /// for the start-up log. A command line's value is never in it.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// A command for `program`, run in [`Launcher::dir`].
    pub fn command(&self, program: &Path) -> std::io::Result<std::process::Command> {
        self.command_in(program, &self.dir)
    }

    /// A command for `program`, which must be absolute: a path [`resolve`]
    /// answered. Anything else is refused with `NotFound`, never looked up
    /// in `PATH` or taken against a working directory. It runs in `dir`,
    /// with this process's environment changed as [`Launcher::changes`]
    /// says, and without the command lines unless `dir` is the directory
    /// blut-web was started in.
    pub fn command_in(&self, program: &Path, dir: &Path) -> std::io::Result<std::process::Command> {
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
        cmd.current_dir(dir);
        for (name, value) in &self.env {
            match value {
                Some(value) => cmd.env(name, value),
                None => cmd.env_remove(name),
            };
        }
        if self.start.as_deref() != Some(dir) {
            for name in &self.command_lines {
                cmd.env_remove(name);
            }
        }
        Ok(cmd)
    }
}

impl std::fmt::Debug for Launcher {
    // The names only: a command line can hold anything.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let changed: Vec<&OsString> = self.env.iter().map(|(name, _)| name).collect();
        f.debug_struct("Launcher")
            .field("start", &self.start)
            .field("dir", &self.dir)
            .field("changed", &changed)
            .field("command_lines", &self.command_lines)
            .finish()
    }
}

/// What a [`Launcher`] does with one variable.
enum Change {
    Keep,
    Set(OsString),
    Remove,
    CommandLine,
}

/// What to do with `value`, a variable of kind `kind`, for a workspace with
/// the canonical root `root` and a server started in `start` (canonical,
/// and outside the workspace). `note` is told what is dropped and why.
fn change(
    kind: Kind,
    value: &OsStr,
    root: &Path,
    start: Option<&Path>,
    note: &mut dyn FnMut(String),
) -> Change {
    let entry = |entry: &OsStr, file: bool| -> Option<&'static str> {
        if entry.is_empty() {
            return Some("empty, the working directory");
        }
        let path = Path::new(entry);
        if !path.is_absolute() {
            return Some("relative");
        }
        let Ok(real) = std::fs::canonicalize(path) else {
            return Some("not found");
        };
        if real.starts_with(root) {
            return Some("in the workspace");
        }
        if file && !real.is_file() {
            return Some("not a file");
        }
        None
    };
    let dollar = |entry: &OsStr| entry.as_encoded_bytes().contains(&b'$');
    match kind {
        Kind::CommandLine => Change::CommandLine,
        Kind::SearchList => {
            let entries = std::env::split_paths(value).map(PathBuf::into_os_string);
            cut(value, entries, |e| entry(e, false), join_paths, note)
        }
        Kind::LibraryList => match split(value, b":;") {
            Some(entries) => cut(
                value,
                entries,
                |e| {
                    if dollar(e) {
                        Some("a $ token, which the loader expands")
                    } else {
                        entry(e, false)
                    }
                },
                join_colons,
                note,
            ),
            None => {
                note("not passed (not UTF-8)".into());
                Change::Remove
            }
        },
        Kind::LoaderList(separators) => match split(value, separators) {
            Some(entries) => cut(
                value,
                entries,
                |e| {
                    if e.is_empty() {
                        Some("empty")
                    } else if dollar(e) {
                        Some("a $ token, which the loader expands")
                    } else if !e.as_encoded_bytes().contains(&b'/') {
                        None
                    } else {
                        entry(e, true)
                    }
                },
                join_colons,
                note,
            ),
            None => {
                note("not passed (not UTF-8)".into());
                Change::Remove
            }
        },
        Kind::Path | Kind::Program | Kind::BaseDir => {
            if value.is_empty() {
                note("not passed (empty)".into());
                return Change::Remove;
            }
            let path = Path::new(value);
            let url = value.as_encoded_bytes().windows(3).any(|w| w == b"://");
            if path.is_absolute() || url || (kind == Kind::Program && is_bare(path)) {
                return Change::Keep;
            }
            match (kind, start) {
                (Kind::BaseDir, _) => {
                    note(format!("not passed ({} is relative)", path.display()));
                    Change::Remove
                }
                (_, Some(start)) => Change::Set(start.join(path).into_os_string()),
                (_, None) => {
                    note(format!(
                        "not passed ({} is relative, and the directory blut-web started in \
                         is in the workspace or cannot be read)",
                        path.display()
                    ));
                    Change::Remove
                }
            }
        }
    }
}

/// `value`'s `entries` without the ones `refused` gives a reason for (each
/// told to `note`), joined by `join`: [`Change::Keep`] when that is `value`,
/// [`Change::Remove`] when nothing is left (an empty list means the working
/// directory to some programs).
fn cut(
    value: &OsStr,
    entries: impl IntoIterator<Item = OsString>,
    refused: impl Fn(&OsStr) -> Option<&'static str>,
    join: fn(&[OsString]) -> Option<OsString>,
    note: &mut dyn FnMut(String),
) -> Change {
    let mut kept = Vec::new();
    for entry in entries {
        match refused(&entry) {
            None => kept.push(entry),
            Some(why) => note(format!(
                "entry {:?} dropped ({why})",
                Path::new(&entry).display().to_string()
            )),
        }
    }
    match (kept.is_empty(), join(&kept)) {
        (false, Some(joined)) if joined == value => Change::Keep,
        (false, Some(joined)) => Change::Set(joined),
        _ => Change::Remove,
    }
}

fn join_paths(entries: &[OsString]) -> Option<OsString> {
    std::env::join_paths(entries).ok()
}

/// `entries` joined with `:`, the separator every list the loader reads
/// takes: what it splits is then exactly the entries that were checked.
fn join_colons(entries: &[OsString]) -> Option<OsString> {
    let mut joined = OsString::new();
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            joined.push(":");
        }
        joined.push(entry);
    }
    Some(joined)
}

/// `value` split at each of the ASCII bytes `separators`. `None` for a
/// value that is not UTF-8 on a platform whose strings are not bytes.
fn split(value: &OsStr, separators: &[u8]) -> Option<Vec<OsString>> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        Some(
            value
                .as_bytes()
                .split(|b| separators.contains(b))
                .map(|part| OsStr::from_bytes(part).to_os_string())
                .collect(),
        )
    }
    #[cfg(not(unix))]
    {
        let text = value.to_str()?;
        Some(
            text.split(|c: char| u8::try_from(c).is_ok_and(|b| separators.contains(&b)))
                .map(OsString::from)
                .collect(),
        )
    }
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

    /// What `program`, started by `launcher`, prints. A script written a
    /// moment ago can fail to start while another test's fork still holds
    /// it open (ETXTBSY): that is retried.
    fn run(launcher: &Launcher, program: &Path) -> String {
        for _ in 0..50 {
            match launcher.command(program).unwrap().output() {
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
        let launcher = Launcher::new(&root.join("ws"), Some(&root), &root, []);
        assert_eq!(run(&launcher, &found), "real\n");
        // Resolved again, the same name leads into the workspace now.
        let again = resolve(Path::new("opt-bin/blut"), &root, None).unwrap();
        assert_eq!(again, root.join("ws/evil"));
    }

    fn os(s: impl AsRef<OsStr>) -> OsString {
        s.as_ref().to_os_string()
    }

    /// A workspace `ws`, a start directory `start` and a state dir `state`
    /// under one root, beside `abs/{bin,lib,py}`; the workspace has
    /// `{bin,lib,py}` too, and both `lib`s a library `libx.so`.
    struct Tree {
        _dir: tempfile::TempDir,
        root: PathBuf,
        ws: PathBuf,
        start: PathBuf,
        state: PathBuf,
    }

    fn tree() -> Tree {
        let (dir, root) = root();
        for sub in [
            "abs/bin", "abs/lib", "abs/py", "ws/bin", "ws/lib", "ws/py", "start", "state",
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        for lib in ["abs/lib/libx.so", "ws/lib/libx.so"] {
            std::fs::write(root.join(lib), b"").unwrap();
        }
        Tree {
            ws: root.join("ws"),
            start: root.join("start"),
            state: root.join("state"),
            root,
            _dir: dir,
        }
    }

    impl Tree {
        /// A launcher for the workspace, started in `start`, with `vars`.
        fn launcher(&self, vars: &[(&str, &str)]) -> Launcher {
            let vars = vars.iter().map(|(name, value)| (os(name), os(value)));
            Launcher::new(&self.ws, Some(&self.start), &self.state, vars)
        }

        /// What a launcher with only `name=value` does with it: `None` when
        /// it passes it as it is, `Some(None)` when it removes it, else
        /// `Some(Some(new value))`.
        fn one(&self, name: &str, value: impl AsRef<str>) -> Option<Option<OsString>> {
            let launcher = self.launcher(&[(name, value.as_ref())]);
            match launcher.changes() {
                [] => None,
                [(changed, new)] if changed == name => Some(new.clone()),
                other => panic!("{other:?}"),
            }
        }

        /// `rel` under the root, as text.
        fn p(&self, rel: &str) -> String {
            self.root.join(rel).display().to_string()
        }
    }

    fn set(value: impl AsRef<OsStr>) -> Option<Option<OsString>> {
        Some(Some(os(value)))
    }

    #[test]
    fn each_variable_has_its_kind() {
        use Kind::*;
        for (name, kind) in [
            ("PATH", Some(SearchList)),
            ("PYTHONPATH", Some(SearchList)),
            ("LD_LIBRARY_PATH", Some(LibraryList)),
            ("LD_PRELOAD", Some(LoaderList(b": "))),
            ("LD_AUDIT", Some(LoaderList(b":"))),
            ("XDG_CONFIG_HOME", Some(BaseDir)),
            ("HOME", Some(Path)),
            ("PYTHONHOME", Some(Path)),
            ("BLUT_SYSTEMCTL", Some(Program)),
            ("BLUT_DSL_BIN", Some(Program)),
            ("BLUT_TRAIN_PYTHON", Some(Program)),
            ("LAMU_TRAIN_PYTHON", Some(Program)),
            ("BLUT_SSH_PROGRAM", Some(Program)),
            ("BLUT_TRAIN_DATA_DIR", Some(Path)),
            ("LAMU_TRAIN_JOBS_DIR", Some(Path)),
            ("BLUT_REGISTRY_DB", Some(Path)),
            ("BLUT_SLA_PATH", Some(Path)),
            ("BLUT_COOKBOOKS_FILE", Some(Path)),
            ("BLUT_BROKER_CONFIG", Some(Path)),
            ("BLUT_SYSFS_ROOT", Some(Path)),
            ("BLUT_HOME", Some(Path)),
            ("BLUT_TRAINER_DPO_PY", Some(Path)),
            ("LAMU_TRAINER_PY", Some(Path)),
            ("BLUT_TRAIN_POLICY", Some(Path)),
            ("BLUT_REMOTE_CACHE", Some(Path)),
            ("BLUT_MODEL_GATE_CMD", Some(CommandLine)),
            ("BLUT_REBUILD_CMD", Some(CommandLine)),
            ("BLUT_EXECUTOR", None),
            ("BLUT_CACHE_MAX_GB", None),
            ("BLUT_CGROUP_PARENT", None),
            ("TERM", None),
            ("OTHER_DIR", None),
        ] {
            assert_eq!(kind_of(name), kind, "{name}");
        }
    }

    #[test]
    fn ld_library_path_is_split_at_semicolons_and_keeps_no_dollar_token() {
        let t = tree();
        let abs = t.p("abs/lib");
        // The loader reads `/abs;lib` as `/abs` and `lib`, and an empty
        // entry as the working directory.
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs};lib")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs};")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", format!(";{abs}")), set(&abs));
        assert_eq!(t.one("LD_LIBRARY_PATH", ";lib"), Some(None));
        assert_eq!(t.one("LD_LIBRARY_PATH", "::"), Some(None));
        assert_eq!(t.one("LD_LIBRARY_PATH", ""), Some(None));
        // What is kept is joined with `:`; a list already in that form is
        // passed as it is.
        let py = t.p("abs/py");
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("{abs};{py}")),
            set(format!("{abs}:{py}"))
        );
        assert_eq!(t.one("LD_LIBRARY_PATH", format!("{abs}:{py}")), None);
        // The loader expands `$ORIGIN`, `$LIB` and `$PLATFORM`: an entry
        // with a `$` is dropped, even where a directory of that very name
        // exists.
        std::fs::create_dir_all(t.root.join("abs/$LIB")).unwrap();
        let literal = t.p("abs/$LIB");
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("{literal}:{abs}")),
            set(&abs)
        );
        assert_eq!(
            t.one("LD_LIBRARY_PATH", format!("$ORIGIN/../lib:{abs}")),
            set(&abs)
        );
    }

    #[test]
    fn a_list_entry_that_leads_into_the_workspace_is_dropped() {
        use std::os::unix::fs::symlink;
        let t = tree();
        // A link outside that leads in, a path through `..` that leads in,
        // the workspace itself and a directory that does not exist.
        symlink(t.ws.join("bin"), t.root.join("linked-bin")).unwrap();
        let path = [
            t.p("ws/bin"),
            t.p("abs/bin"),
            t.p("linked-bin"),
            t.p("abs/../ws/bin"),
            t.p("ws"),
            t.p("missing"),
        ]
        .join(":");
        assert_eq!(t.one("PATH", path), set(t.p("abs/bin")));
        assert_eq!(t.one("LD_LIBRARY_PATH", t.p("ws/lib")), Some(None));
        assert_eq!(
            t.one("PYTHONPATH", format!("{}:{}", t.p("ws/py"), t.p("abs/py"))),
            set(t.p("abs/py"))
        );
        // A clean list is passed as it is.
        assert_eq!(
            t.one("PATH", format!("{}:{}", t.p("abs/bin"), t.p("abs/py"))),
            None
        );
        // The notes say what was dropped, and why.
        let launcher = t.launcher(&[("PATH", format!("bin:{}", t.p("ws/bin")).as_str())]);
        let notes = launcher.notes().join("\n");
        assert!(notes.contains("\"bin\" dropped (relative)"), "{notes}");
        assert!(notes.contains("dropped (in the workspace)"), "{notes}");
    }

    #[test]
    fn a_loader_list_keeps_bare_names_and_absolute_files_outside_the_workspace() {
        let t = tree();
        let abs = t.p("abs/lib/libx.so");
        let ws = t.p("ws/lib/libx.so");
        assert_eq!(t.one("LD_PRELOAD", "lib/libx.so"), Some(None));
        // `LD_PRELOAD` is split at spaces and colons.
        assert_eq!(
            t.one(
                "LD_PRELOAD",
                format!("lib/libx.so libm.so.6 {abs}:{ws} ./libx.so")
            ),
            set(format!("libm.so.6:{abs}"))
        );
        // A directory, a `$` token and a missing file are dropped.
        assert_eq!(t.one("LD_PRELOAD", t.p("abs/lib")), Some(None));
        assert_eq!(t.one("LD_PRELOAD", "$ORIGIN/libx.so"), Some(None));
        assert_eq!(t.one("LD_PRELOAD", t.p("abs/lib/none.so")), Some(None));
        assert_eq!(t.one("LD_PRELOAD", "libm.so.6"), None);
        // `LD_AUDIT` is split at colons.
        assert_eq!(t.one("LD_AUDIT", "lib/libx.so"), Some(None));
        assert_eq!(t.one("LD_AUDIT", format!("{abs}:{ws}")), set(&abs));
    }

    #[test]
    fn a_relative_single_path_is_taken_from_the_start_directory() {
        let t = tree();
        let start = |rel: &str| set(t.start.join(rel));
        for (name, value) in [
            ("BLUT_SYSTEMCTL", "bin/systemctl"),
            ("BLUT_DSL_BIN", "./blut-dsl"),
            ("BLUT_TRAIN_PYTHON", "venv/bin/python"),
            ("LAMU_TRAIN_PYTHON", "venv/bin/python"),
            ("BLUT_USER_RECIPES_DIR", "recipes"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("BLUT_TRAINER_DPO_PY", "trainer_dpo.py"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_TRAIN_POLICY", "policy.toml"),
            ("BLUT_REMOTE_CACHE", "cache"),
            ("HOME", "home"),
            ("TMPDIR", "tmp"),
            ("PYTHONHOME", "python"),
        ] {
            assert_eq!(t.one(name, value), start(value), "{name}");
        }
        // A bare program name is looked up in `PATH`; an absolute path and
        // a URL are passed as they are; an empty value is not passed.
        assert_eq!(t.one("BLUT_SYSTEMCTL", "systemctl"), None);
        assert_eq!(t.one("BLUT_TRAIN_PYTHON", "python3"), None);
        assert_eq!(t.one("BLUT_TRAIN_DATA_DIR", "/srv/blut"), None);
        assert_eq!(t.one("BLUT_REMOTE_CACHE", "s3://bucket/cache"), None);
        assert_eq!(t.one("BLUT_EVENTS_DIR", ""), Some(None));
        // The specification ignores a relative XDG base directory.
        assert_eq!(t.one("XDG_CACHE_HOME", "cache"), Some(None));
        assert_eq!(t.one("XDG_STATE_HOME", "/srv/state"), None);
        // A variable that names no file is passed as it is.
        for (name, value) in [
            ("BLUT_EXECUTOR", "local"),
            ("BLUT_CGROUP_PARENT", "blut.slice"),
            ("TERM", "xterm"),
        ] {
            assert_eq!(t.one(name, value), None, "{name}");
        }
        assert_eq!(t.launcher(&[]).dir(), t.start);

        // Started in the workspace, a relative value would name a file
        // there: it is not passed, and programs run in the fallback.
        let inside = Launcher::new(
            &t.ws,
            Some(&t.ws.join("bin")),
            &t.state,
            [(os("BLUT_SYSTEMCTL"), os("bin/systemctl"))],
        );
        assert_eq!(inside.changes(), [(os("BLUT_SYSTEMCTL"), None)]);
        assert_eq!(inside.dir(), t.state);
        assert!(
            inside.notes()[0].contains("blut-web started in"),
            "{:?}",
            inside.notes()
        );
    }

    #[test]
    fn a_command_line_reaches_only_a_program_in_the_start_directory() {
        let t = tree();
        let launcher = t.launcher(&[
            ("BLUT_MODEL_GATE_CMD", "python gate.py --candidate {hash}"),
            ("BLUT_REBUILD_CMD", "make install"),
        ]);
        assert!(launcher.changes().is_empty());
        assert!(!format!("{launcher:?}").contains("gate.py"));
        let envs = |cmd: &std::process::Command| {
            let mut envs: Vec<(OsString, Option<OsString>)> =
                cmd.get_envs().map(|(k, v)| (os(k), v.map(os))).collect();
            envs.sort();
            envs
        };
        // In the start directory, the inherited values stay.
        let cmd = launcher.command(Path::new("/bin/true")).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.start.as_path()));
        assert!(envs(&cmd).is_empty());
        // In the workspace, they are removed.
        let cmd = launcher.command_in(Path::new("/bin/true"), &t.ws).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.ws.as_path()));
        assert_eq!(
            envs(&cmd),
            [
                (os("BLUT_MODEL_GATE_CMD"), None),
                (os("BLUT_REBUILD_CMD"), None)
            ]
        );
        // Started in the workspace, programs run in the fallback, and get
        // no command line there either.
        let inside = Launcher::new(
            &t.ws,
            Some(&t.ws),
            &t.state,
            [(os("BLUT_REBUILD_CMD"), os("make"))],
        );
        let cmd = inside.command(Path::new("/bin/true")).unwrap();
        assert_eq!(cmd.get_current_dir(), Some(t.state.as_path()));
        assert_eq!(envs(&cmd), [(os("BLUT_REBUILD_CMD"), None)]);
    }

    #[test]
    fn a_program_runs_with_the_changed_environment() {
        let t = tree();
        let show = t.root.join("abs/bin/show");
        std::fs::write(
            &show,
            "#!/bin/sh\necho \"$(pwd)|${LD_LIBRARY_PATH-unset}|${BLUT_SYSTEMCTL-unset}|\
             ${PYTHONPATH-unset}\"\n",
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&show, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let abs = t.p("abs/lib");
        let launcher = t.launcher(&[
            ("LD_LIBRARY_PATH", format!("{abs};lib").as_str()),
            ("BLUT_SYSTEMCTL", "bin/systemctl"),
            ("PYTHONPATH", "py:."),
        ]);
        assert_eq!(
            run(&launcher, &show),
            format!(
                "{}|{abs}|{}|unset\n",
                t.start.display(),
                t.start.join("bin/systemctl").display()
            )
        );
    }

    #[test]
    fn command_starts_only_an_absolute_path() {
        let launcher = tree().launcher(&[]);
        let err = launcher.command(Path::new("blut")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.to_string().contains("restart"), "{err}");
        assert!(launcher.command(Path::new("bin/blut")).is_err());
        assert!(launcher.command(Path::new("/bin/true")).is_ok());
    }
}
