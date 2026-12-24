// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut` tells a user who mistypes a command, and the grouped command
//! index under `blut --help`.
//!
//! `blut <name>` with no built-in match runs `blut-<name>` from PATH (the
//! cargo-style external subcommand, ADR 0083). A typo used to reach that
//! dispatch too, so `blut jbos` failed with "`blut-jbos` could not be
//! executed". As cargo does, the dispatch now looks for the program first and,
//! when there is none, reports an unknown command with the nearest built-in.

use std::ffi::OsString;
use std::path::PathBuf;

use clap::CommandFactory;

use super::Cli;

/// The commands under `blut --help`, by task (docs/CLI_STANDARD.md, "Help").
/// Every visible top-level command is in exactly one group
/// (`pol_discover_tests` checks it). Commands of an off-by-default feature
/// (`cluster` and `p2p` need `p2p`, `cloud` needs `cloud`) are listed only in
/// builds that have them.
const COMMAND_GROUPS: &[(&str, &[&str])] = &[
    (
        "Daily",
        &[
            "run", "jobs", "logs", "cancel", "pause", "resume", "status", "tui",
        ],
    ),
    (
        "Work",
        &[
            "recipe", "plan", "exp", "hpo", "study", "cookbook", "catalog",
        ],
    ),
    (
        "Results",
        &[
            "compare", "results", "dag", "lineage", "model", "artifact", "dataset", "export",
        ],
    ),
    (
        "Queue",
        &["queue", "node", "cluster", "host", "p2p", "cloud"],
    ),
    ("Triggers", &["schedule"]),
    (
        "Setup",
        &[
            "init",
            "doctor",
            "config",
            "completions",
            "man",
            "update",
            "cache",
        ],
    ),
];

/// Commands that exist only in builds with an off-by-default feature.
#[cfg(test)]
pub(super) const FEATURE_GATED: &[&str] = &["cluster", "p2p", "cloud"];

/// The top-level command tree, without the help text that lists it (the
/// list is built from this, so it cannot come from [`Cli::command`]).
fn top_level_commands() -> clap::Command {
    <super::Command as clap::Subcommand>::augment_subcommands(clap::Command::new("blut"))
}

/// The groups of [`COMMAND_GROUPS`], with the commands this build has.
pub(super) fn command_groups() -> Vec<(&'static str, Vec<&'static str>)> {
    let tree = top_level_commands();
    COMMAND_GROUPS
        .iter()
        .map(|(group, names)| {
            let names = names
                .iter()
                .copied()
                .filter(|name| tree.find_subcommand(name).is_some())
                .collect();
            (*group, names)
        })
        .collect()
}

/// The command list of `blut --help`: each group under its heading, a
/// command and its about a line, a shortcut shown beside the command it
/// expands to.
pub(super) fn grouped_commands() -> String {
    let tree = top_level_commands();
    let groups = command_groups();
    let label = |name: &str| -> String {
        let sub = tree
            .find_subcommand(name)
            .expect("a grouped command exists");
        let aliases: Vec<&str> = sub.get_visible_aliases().collect();
        if aliases.is_empty() {
            name.to_string()
        } else {
            format!("{name} ({})", aliases.join(", "))
        }
    };
    let width = groups
        .iter()
        .flat_map(|(_, names)| names.iter().map(|n| label(n).chars().count()))
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (group, names) in groups {
        if names.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&format!("{group}:\n"));
        for name in names {
            let about = tree
                .find_subcommand(name)
                .and_then(|c| c.get_about())
                .map(|a| a.to_string())
                .unwrap_or_default();
            out.push_str(&format!("  {:<width$}  {about}\n", label(name)));
        }
    }
    out.push_str("\nRun `blut <command> --help` for a command's options and examples.");
    out
}

/// Programs from the BLUT workspace that run as `blut <name>`, with the crate
/// that installs each.
const COMPANIONS: &[(&str, &str)] = &[
    ("tui", "blut-tui"),
    ("web", "blut-web"),
    ("notify", "blut-notify"),
    ("track", "blut-track"),
    ("gha", "blut-gha"),
    ("metrics", "blut-metrics"),
    ("operator", "blut-operator"),
];

/// The crate that installs `blut-<name>`, when it is one of [`COMPANIONS`].
pub(super) fn companion_crate(name: &str) -> Option<&'static str> {
    COMPANIONS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, krate)| *krate)
}

/// The visible built-in command (or visible alias) closest to `name`, when it
/// is close enough to be a typo of it: at most 1 edit for names up to 4
/// characters, 2 up to 8, else 3. A swap of two adjacent characters is one
/// edit. Ties go to the command listed first.
pub(super) fn nearest_builtin(name: &str) -> Option<String> {
    let name = name.to_ascii_lowercase();
    let max = match name.chars().count() {
        0..=4 => 1,
        5..=8 => 2,
        _ => 3,
    };
    let cli = Cli::command();
    let mut best: Option<(usize, &str)> = None;
    for sub in cli.get_subcommands().filter(|c| !c.is_hide_set()) {
        for candidate in std::iter::once(sub.get_name()).chain(sub.get_visible_aliases()) {
            let distance = edit_distance(&name, candidate);
            if distance <= max && best.is_none_or(|(d, _)| distance < d) {
                best = Some((distance, candidate));
            }
        }
    }
    best.map(|(_, c)| c.to_string())
}

/// Optimal-string-alignment distance: insertions, deletions, substitutions
/// and swaps of two adjacent characters each cost 1.
pub(super) fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let (n, m) = (a.len(), b.len());
    let mut d = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in d[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut v = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = v;
        }
    }
    d[n][m]
}

/// The file `program` (plus the platform's executable suffix) in the first
/// directory of `path` (a `PATH` value) that holds one, as the OS would find
/// it to run.
pub(super) fn find_on_path(program: &str, path: Option<OsString>) -> Option<PathBuf> {
    let path = path?;
    let names: Vec<String> = if std::env::consts::EXE_SUFFIX.is_empty() {
        vec![program.to_string()]
    } else {
        vec![
            format!("{program}{}", std::env::consts::EXE_SUFFIX),
            program.to_string(),
        ]
    };
    std::env::split_paths(&path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .flat_map(|dir| names.iter().map(move |n| dir.join(n)))
        .find(|candidate| candidate.is_file())
}

/// The error for `blut <name>` when `name` is no built-in command and no
/// `blut-<name>` program is on PATH.
pub(super) fn unknown_command_message(name: &str) -> String {
    let mut msg = format!("unknown subcommand `{name}`");
    if let Some(similar) = nearest_builtin(name) {
        msg.push_str(&format!(
            "\n\n  tip: a similar command exists: `blut {similar}`"
        ));
    } else if let Some(krate) = companion_crate(name) {
        msg.push_str(&format!(
            "\n\n  `blut {name}` runs the `blut-{name}` program, which is not on PATH; \
             install it with `cargo install {krate}`"
        ));
    }
    msg.push_str("\n\nRun `blut --help` for the commands.");
    msg
}
