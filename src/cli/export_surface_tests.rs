// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Every command is classified for the export boundary
//! (`blut::export::surfaces::CLI_COMMANDS`, docs/EXPORT_BOUNDARY.md §5.4): a
//! new command fails here until it is classified (an export, a local view, or
//! one that reads no tenant data), and an entry that names no command fails
//! too. Turning a local view into an export is then a reviewed edit of the
//! table, and the export matrix drives every export.

use crate::export::surfaces::{CLI_COMMANDS, Class, EXPORT_SURFACES};

/// Every leaf command path, by the words after `blut`.
fn leaves(cmd: &clap::Command, path: &str, out: &mut Vec<String>) {
    let subs: Vec<&clap::Command> = cmd
        .get_subcommands()
        .filter(|s| s.get_name() != "help")
        .collect();
    if subs.is_empty() && !path.is_empty() {
        out.push(path.to_string());
    }
    for sub in subs {
        let sub_path = if path.is_empty() {
            sub.get_name().to_string()
        } else {
            format!("{path} {}", sub.get_name())
        };
        leaves(sub, &sub_path, out);
    }
}

/// Whether `path`'s top command is built in this configuration.
fn in_this_build(path: &str) -> bool {
    let top = path.split(' ').next().unwrap_or_default();
    !super::discover::FEATURE_GATED.contains(&top)
        || super::command().find_subcommand(top).is_some()
}

#[test]
fn every_command_is_classified_for_the_export_boundary() {
    let mut cli = super::command();
    cli.build();
    let mut found = Vec::new();
    leaves(&cli, "", &mut found);
    let commands: Vec<&str> = CLI_COMMANDS
        .iter()
        .map(|(path, _)| path.split(" --").next().unwrap_or(path))
        .collect();
    let unclassified: Vec<&String> = found
        .iter()
        .filter(|leaf| !commands.contains(&leaf.as_str()))
        .collect();
    assert!(
        unclassified.is_empty(),
        "classify these commands in export::surfaces::CLI_COMMANDS: {unclassified:?}"
    );
    let stale: Vec<&&str> = commands
        .iter()
        .filter(|c| in_this_build(c) && !found.iter().any(|f| f == *c))
        .collect();
    assert!(
        stale.is_empty(),
        "CLI_COMMANDS names no such command: {stale:?}"
    );
    for (path, class) in CLI_COMMANDS {
        assert_eq!(
            CLI_COMMANDS.iter().filter(|(p, _)| p == path).count(),
            1,
            "{path} is listed twice"
        );
        // A flag entry names a flag of its command.
        if let Some((command, flag)) = path.split_once(" --")
            && in_this_build(command)
        {
            let mut cmd = &cli;
            for word in command.split(' ') {
                cmd = cmd.find_subcommand(word).expect("a listed command");
            }
            assert!(
                cmd.get_arguments().any(|a| a.get_long() == Some(flag)),
                "{command} has no --{flag}"
            );
        }
        if let Class::Export(surface) = class {
            assert!(EXPORT_SURFACES.contains(surface), "{path}: {surface:?}");
        }
    }
}

/// A planted command is caught: the walk sees every leaf.
#[test]
fn the_command_walk_finds_a_planted_leaf() {
    let planted = clap::Command::new("blut")
        .subcommand(clap::Command::new("lineage").subcommand(clap::Command::new("leak")));
    let mut found = Vec::new();
    leaves(&planted, "", &mut found);
    assert_eq!(found, ["lineage leak"]);
}
