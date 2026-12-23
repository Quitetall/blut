// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! "Open BLUT": the GUI when it is installed, else the TUI in a terminal.
//!
//! 1. `blut-web open` when `blut-web` is on `PATH` (it opens the GUI in the
//!    browser);
//! 2. else `blut tui` in a terminal: `$TERMINAL` when it names a program on
//!    `PATH`, else the first of konsole, gnome-terminal, kgx, kitty,
//!    alacritty, foot, xterm found on `PATH`.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// Terminals tried in order, with the arguments that run a command in them.
const TERMINALS: &[(&str, &[&str])] = &[
    ("konsole", &["-e"]),
    ("gnome-terminal", &["--"]),
    ("kgx", &["--"]),
    ("kitty", &[]),
    ("alacritty", &["-e"]),
    ("foot", &[]),
    ("xterm", &["-e"]),
];

/// `name` as an executable file in one of `path`'s directories.
pub fn find_on_path(name: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    if name.is_empty() || name.contains('/') {
        return None;
    }
    std::env::split_paths(path?)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(name))
        .find(|p| is_executable(p))
}

fn is_executable(p: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(p) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// The command line that opens BLUT, or why there is none. `cli` is the
/// `blut` program the tray runs; `terminal` is `$TERMINAL`.
pub fn open_argv(
    cli: &Path,
    path: Option<&OsStr>,
    terminal: Option<&str>,
) -> Result<Vec<String>, String> {
    if let Some(web) = find_on_path("blut-web", path) {
        return Ok(vec![web.display().to_string(), "open".into()]);
    }
    let tui = [cli.display().to_string(), "tui".into()];
    if let Some(term) = terminal.map(str::trim).filter(|t| !t.is_empty())
        && let Some(found) = find_on_path(term, path)
    {
        let args = TERMINALS
            .iter()
            .find(|(name, _)| *name == term)
            .map_or(&["-e"][..], |(_, args)| *args);
        return Ok(command(found, args, &tui));
    }
    for (name, args) in TERMINALS {
        if let Some(found) = find_on_path(name, path) {
            return Ok(command(found, args, &tui));
        }
    }
    Err("no blut-web and no terminal (konsole, gnome-terminal, xterm, …) on PATH".into())
}

fn command(program: PathBuf, args: &[&str], tui: &[String]) -> Vec<String> {
    let mut argv = vec![program.display().to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    argv.extend(tui.iter().cloned());
    argv
}

/// Start `argv` and leave it running; a thread reaps it when it exits.
pub fn spawn_detached(argv: &[String]) -> Result<(), String> {
    let (program, args) = argv.split_first().ok_or("nothing to run")?;
    let mut child = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}
