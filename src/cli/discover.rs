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

/// The commands under `blut --help`, by task. Every visible top-level command
/// is in exactly one group (`pol_discover_tests` checks it). `p2p` and `cloud`
/// exist only in builds with those features, so [`command_index`] adds them.
const COMMAND_GROUPS: &[(&str, &[&str])] = &[
    (
        "Run work",
        &[
            "recipe",
            "run",
            "plan",
            "queue",
            "pause",
            "unpause",
            "cancel",
            "schedule",
            "policy",
            "partition",
        ],
    ),
    ("Watch jobs", &["jobs", "log", "dag", "tui"]),
    (
        "Results",
        &[
            "results", "compare", "runs", "lineage", "ledger", "artifact",
        ],
    ),
    ("Experiments and search", &["exp", "hpo", "study"]),
    (
        "Models, data and cache",
        &["model", "dataset", "catalog", "cache", "footprint"],
    ),
    (
        "Checks and triggers",
        &["checks", "errors", "sla", "sensor", "sensord", "connectors"],
    ),
    (
        "Maintenance",
        &["doctor", "config", "completions", "man", "update"],
    ),
];

/// The groups of [`COMMAND_GROUPS`], with the feature-gated commands of this
/// build added to "Run work".
pub(super) fn command_groups() -> Vec<(&'static str, Vec<&'static str>)> {
    COMMAND_GROUPS
        .iter()
        .map(|(group, names)| {
            let mut names = names.to_vec();
            if *group == "Run work" {
                if cfg!(feature = "p2p") {
                    names.push("p2p");
                }
                if cfg!(feature = "cloud") {
                    names.push("cloud");
                }
            }
            (*group, names)
        })
        .collect()
}

/// The `after_help` of `blut --help`: [`command_groups`], one line a group.
pub(super) fn command_index() -> String {
    let groups = command_groups();
    let width = groups.iter().map(|(g, _)| g.len()).max().unwrap_or(0) + 1;
    let mut out = String::from("Commands by task:\n");
    for (group, names) in groups {
        out.push_str(&format!(
            "  {:<width$} {}\n",
            format!("{group}:"),
            names.join(", ")
        ));
    }
    out.push_str("\nRun `blut <command> --help` for a command's options.");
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
