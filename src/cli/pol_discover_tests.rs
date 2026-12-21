// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-discover: what `blut --help` and a mistyped command tell a user.

use clap::CommandFactory;

use super::Cli;

// ---- the grouped command index -------------------------------------------

fn visible_commands() -> Vec<String> {
    Cli::command()
        .get_subcommands()
        .filter(|c| !c.is_hide_set())
        .map(|c| c.get_name().to_string())
        .collect()
}

#[test]
fn every_visible_command_is_in_exactly_one_group() {
    let visible = visible_commands();
    assert!(visible.len() >= 25, "{visible:?}");
    let grouped: Vec<&str> = super::discover::command_groups()
        .into_iter()
        .flat_map(|(_, names)| names)
        .collect();
    for name in &visible {
        let n = grouped.iter().filter(|g| **g == name.as_str()).count();
        assert_eq!(n, 1, "`{name}` is in {n} groups");
    }
    for name in &grouped {
        assert!(
            visible.iter().any(|v| v == name),
            "group lists `{name}`, which is no visible command"
        );
    }
    let groups = super::discover::command_groups();
    assert!(groups.len() <= 7, "at most 7 groups: {groups:?}");
}

#[test]
fn the_top_level_help_lists_commands_under_task_headings() {
    let help = Cli::command().render_help().to_string();
    for heading in [
        "Daily:",
        "Work:",
        "Results:",
        "Queue:",
        "Triggers:",
        "Setup:",
    ] {
        assert!(
            help.lines().any(|l| l == heading),
            "no `{heading}` heading:\n{help}"
        );
    }
    assert!(
        !help.contains("\nCommands:\n"),
        "clap's flat list is replaced:\n{help}"
    );
    assert!(
        help.contains("  exp (experiment)  "),
        "a shortcut shows its expansion:\n{help}"
    );
    // Only the internal plumbing stays hidden.
    let visible = visible_commands();
    for shown in ["host", "node", "cookbook", "status", "init"] {
        assert!(visible.iter().any(|v| v == shown), "{shown} is hidden");
    }
    assert!(
        !visible.iter().any(|v| v == "node-exec"),
        "node-exec is listed"
    );
}

#[test]
fn model_list_and_show_are_listed() {
    let mut cli = Cli::command();
    cli.build();
    let model = cli.find_subcommand("model").expect("model");
    for verb in ["list", "show"] {
        let sub = model.find_subcommand(verb).expect(verb);
        assert!(!sub.is_hide_set(), "model {verb} is hidden");
    }
}

// ---- a mistyped command ---------------------------------------------------

#[test]
fn edit_distance_counts_a_swap_as_one() {
    use super::discover::edit_distance;
    assert_eq!(edit_distance("jbos", "jobs"), 1);
    assert_eq!(edit_distance("recipes", "recipe"), 1);
    assert_eq!(edit_distance("lgos", "logs"), 1);
    assert_eq!(edit_distance("", "log"), 3);
    assert_eq!(edit_distance("same", "same"), 0);
    assert_eq!(edit_distance("kitten", "sitting"), 3);
}

#[test]
fn a_typo_names_the_nearest_builtin_not_a_sidecar() {
    for (typo, want) in [
        ("jbos", "jobs"),
        ("recipes", "recipe"),
        ("comapre", "compare"),
        ("Jobs", "jobs"),
        ("experimnet", "experiment"),
        ("lineag", "lineage"),
    ] {
        let err =
            super::run_external_in(vec![typo.to_string()], None).expect_err("a typo must fail");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("unknown subcommand `{typo}`"))
                && msg.contains(&format!("a similar command exists: `blut {want}`")),
            "{typo}: {msg}"
        );
        assert!(!msg.contains("sidecar"), "{typo}: {msg}");
        assert!(!msg.contains("could not be executed"), "{typo}: {msg}");
        assert_eq!(
            super::exit::exit_code_of(&err),
            super::exit::EXIT_USAGE,
            "{typo}"
        );
    }
}

#[test]
fn a_missing_companion_program_exits_not_installed() {
    let err = super::run_external_in(vec!["web".to_string()], Some(std::ffi::OsString::new()))
        .expect_err("blut-web is not on an empty PATH");
    assert_eq!(
        super::exit::exit_code_of(&err),
        super::exit::EXIT_NOT_INSTALLED
    );
    assert!(err.to_string().contains("cargo install blut-web"), "{err}");
}

#[test]
fn hidden_commands_are_never_suggested_and_far_names_get_no_tip() {
    use super::discover::nearest_builtin;
    assert_eq!(nearest_builtin("node-exce"), None, "`node-exec` is hidden");
    assert_eq!(nearest_builtin("zzzzzz"), None);
    let msg = super::discover::unknown_command_message("zzzzzz");
    assert!(!msg.contains("tip:"), "{msg}");
    assert!(msg.contains("blut --help"), "{msg}");
}

#[test]
fn a_known_companion_names_its_crate() {
    let msg = super::discover::unknown_command_message("web");
    assert!(msg.contains("cargo install blut-web"), "{msg}");
    assert!(!msg.contains("sidecar"), "{msg}");
}

#[test]
fn find_on_path_takes_the_first_directory_holding_the_program() {
    let a = tempfile::tempdir().unwrap();
    let b = tempfile::tempdir().unwrap();
    let name = format!("blut-pol-x{}", std::env::consts::EXE_SUFFIX);
    std::fs::write(b.path().join(&name), "").unwrap();
    let path = std::env::join_paths([a.path(), b.path()]).unwrap();
    assert_eq!(
        super::discover::find_on_path("blut-pol-x", Some(path.clone())),
        Some(b.path().join(&name))
    );
    assert_eq!(
        super::discover::find_on_path("blut-pol-y", Some(path)),
        None
    );
    assert_eq!(super::discover::find_on_path("blut-pol-x", None), None);
}

/// A `blut-<name>` program on PATH runs, even when its name is one edit from
/// a built-in (cargo's order: the program first, then the suggestion).
#[cfg(unix)]
#[test]
fn a_program_on_path_runs_and_one_that_cannot_run_says_sidecar() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let ok = dir.path().join("blut-jbos");
    std::fs::write(&ok, "#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&ok, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = Some(dir.path().as_os_str().to_owned());
    super::run_external_in(vec!["jbos".to_string()], path.clone())
        .expect("an installed blut-jbos runs");

    let broken = dir.path().join("blut-polbroken");
    std::fs::write(&broken, "not a program").unwrap();
    std::fs::set_permissions(&broken, std::fs::Permissions::from_mode(0o644)).unwrap();
    let err = super::run_external_in(vec!["polbroken".to_string()], path)
        .expect_err("a file that cannot run is an error");
    let msg = err.to_string();
    assert!(
        msg.contains("could not be executed") && msg.contains("sidecar"),
        "{msg}"
    );
}
