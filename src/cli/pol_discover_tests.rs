// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-discover: what `blut --help` and a mistyped command tell a user.

use clap::CommandFactory;

use super::Cli;

/// Internal references a help text must not carry: ADR and issue numbers,
/// release-phase names and planning labels. They stay in code comments.
fn internal_refs(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let bytes = text.as_bytes();
    let digit_at = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    for (i, _) in text.char_indices() {
        let rest = &text[i..];
        let hit = (rest.starts_with("ADR ") && digit_at(i + 4))
            || (rest.starts_with('#') && digit_at(i + 1))
            || (rest.starts_with("Phase ")
                && bytes
                    .get(i + 6)
                    .is_some_and(|b| b.is_ascii_uppercase() || b.is_ascii_digit()))
            || (rest.starts_with("v0.") && digit_at(i + 3))
            || (rest.starts_with("(G") && digit_at(i + 2))
            || (rest.starts_with("slice-") && digit_at(i + 6))
            || (rest.starts_with(" T") && digit_at(i + 2) && bytes.get(i + 3) == Some(&b'.'))
            || rest.starts_with("general runner")
            || rest.starts_with("scheduling track")
            || rest.starts_with("until release");
        if hit {
            found.push(rest.chars().take(24).collect());
        }
    }
    found
}

fn help_texts(cmd: &clap::Command, path: &str, out: &mut Vec<(String, String)>) {
    let mut push = |what: &str, text: Option<&clap::builder::StyledStr>| {
        if let Some(t) = text {
            out.push((format!("{path} {what}"), t.to_string()));
        }
    };
    push("about", cmd.get_about());
    push("long_about", cmd.get_long_about());
    push("before_help", cmd.get_before_help());
    push("after_help", cmd.get_after_help());
    push("after_long_help", cmd.get_after_long_help());
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str().to_string();
        push(&format!("--{id}"), arg.get_help());
        push(&format!("--{id} (long)"), arg.get_long_help());
    }
    for sub in cmd.get_subcommands() {
        help_texts(sub, &format!("{path} {}", sub.get_name()), out);
    }
}

#[test]
fn help_names_no_adr_issue_or_phase() {
    let mut cli = Cli::command();
    cli.build();
    let mut texts = Vec::new();
    help_texts(&cli, "blut", &mut texts);
    assert!(texts.len() > 200, "the walk saw only {} texts", texts.len());
    let offenders: Vec<String> = texts
        .iter()
        .flat_map(|(at, text)| {
            internal_refs(text)
                .into_iter()
                .map(move |hit| format!("{at}: {hit}"))
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "{} help texts name internal references:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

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
    assert!(visible.len() >= 30, "{visible:?}");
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
}

#[test]
fn the_top_level_help_carries_the_index_and_hides_exp_host_and_scheduling() {
    let help = Cli::command().render_help().to_string();
    assert!(help.contains("Commands by task:"), "{help}");
    assert!(help.contains("  Run work:"), "{help}");
    assert!(!help.contains("Subcommands: recipe"), "{help}");
    // Unchanged visibility: `host` and `node-exec` stay hidden (a release
    // decision); `exp` keeps the visibility it had.
    let visible = visible_commands();
    for hidden in ["host", "node-exec", "registry", "cookbook"] {
        assert!(!visible.iter().any(|v| v == hidden), "{hidden} is listed");
    }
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
    assert_eq!(edit_distance("lgo", "log"), 1);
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
    assert_eq!(nearest_builtin("hots"), None, "`host` is hidden");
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
