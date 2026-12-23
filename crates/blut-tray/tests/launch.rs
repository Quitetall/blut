// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! "Open BLUT" picks `blut-web open`, else `blut tui` in a terminal, from a
//! PATH the test builds; nothing is started.

use std::ffi::OsString;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use blut_tray::launch::{find_on_path, open_argv};

fn exe(dir: &Path, name: &str) {
    let p = dir.join(name);
    std::fs::write(&p, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn path_of(dirs: &[&Path]) -> OsString {
    std::env::join_paths(dirs).unwrap()
}

#[test]
fn the_gui_wins_when_blut_web_is_installed() {
    let d = tempfile::tempdir().unwrap();
    exe(d.path(), "blut-web");
    exe(d.path(), "konsole");
    let argv = open_argv(Path::new("blut"), Some(&path_of(&[d.path()])), None).unwrap();
    assert_eq!(
        argv,
        vec![
            d.path().join("blut-web").display().to_string(),
            "open".into()
        ]
    );
}

#[test]
fn else_the_tui_opens_in_a_terminal() {
    let d = tempfile::tempdir().unwrap();
    exe(d.path(), "xterm");
    exe(d.path(), "konsole");
    let path = path_of(&[d.path()]);
    // konsole comes before xterm in the list.
    let argv = open_argv(Path::new("/opt/blut"), Some(&path), None).unwrap();
    assert_eq!(
        argv,
        vec![
            d.path().join("konsole").display().to_string(),
            "-e".into(),
            "/opt/blut".into(),
            "tui".into()
        ]
    );
    // $TERMINAL wins when it is on PATH; an unknown one gets `-e`.
    exe(d.path(), "myterm");
    let argv = open_argv(Path::new("blut"), Some(&path), Some("myterm")).unwrap();
    assert_eq!(argv[1..], ["-e", "blut", "tui"]);
    let argv = open_argv(Path::new("blut"), Some(&path), Some("xterm")).unwrap();
    assert_eq!(argv[0], d.path().join("xterm").display().to_string());
    // A $TERMINAL that is not installed falls through to the list.
    let argv = open_argv(Path::new("blut"), Some(&path), Some("nope")).unwrap();
    assert_eq!(argv[0], d.path().join("konsole").display().to_string());
}

#[test]
fn nothing_to_open_with_is_an_error() {
    let d = tempfile::tempdir().unwrap();
    let err = open_argv(Path::new("blut"), Some(&path_of(&[d.path()])), None).unwrap_err();
    assert!(err.contains("no blut-web and no terminal"), "{err}");
    assert!(open_argv(Path::new("blut"), None, None).is_err());
}

#[test]
fn path_lookup_skips_what_is_not_an_executable_file() {
    let d = tempfile::tempdir().unwrap();
    std::fs::create_dir(d.path().join("blut-web")).unwrap();
    std::fs::write(d.path().join("konsole"), "").unwrap();
    let path = path_of(&[Path::new("relative/dir"), d.path()]);
    assert_eq!(find_on_path("blut-web", Some(&path)), None, "a directory");
    assert_eq!(find_on_path("konsole", Some(&path)), None, "not executable");
    assert_eq!(
        find_on_path("../konsole", Some(&path)),
        None,
        "a path, not a name"
    );
    exe(d.path(), "kitty");
    assert_eq!(
        find_on_path("kitty", Some(&path)),
        Some(d.path().join("kitty"))
    );
}
