// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The command reference in docs/CLI.md is generated from the clap tree, and
//! this test holds the two together (docs/CLI_STANDARD.md, "Help matches
//! code"): every visible command, its one-line about and its visible flags.
//!
//! The reference is the default-feature surface; the commands behind a cargo
//! feature are named in one line. To regenerate it after a change to the
//! tree, run this test with `BLUT_WRITE_CLI_REFERENCE=1`, then review the
//! diff of docs/CLI.md.

const BEGIN: &str = "<!-- BEGIN generated: command reference (src/cli/reference_tests.rs) -->";
const END: &str = "<!-- END generated: command reference -->";

/// One table cell: no line breaks, no bare `|`.
fn cell(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

/// The visible flags and arguments of `cmd`, as they are typed. Global flags
/// are listed once, on the top level.
fn flags(cmd: &clap::Command, top: bool) -> String {
    let mut out = Vec::new();
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str();
        if arg.is_hide_set() || id == "help" || id == "version" || (!top && arg.is_global_set()) {
            continue;
        }
        let shown = match (arg.get_long(), arg.get_short()) {
            (Some(long), _) => format!("--{long}"),
            (None, Some(short)) => format!("-{short}"),
            (None, None) => {
                let name = arg
                    .get_value_names()
                    .and_then(|v| v.first())
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| id.to_uppercase());
                format!("<{name}>")
            }
        };
        out.push(format!("`{shown}`"));
    }
    out.join(" ")
}

fn rows(cmd: &clap::Command, path: &str, out: &mut Vec<String>) {
    for sub in cmd.get_subcommands() {
        if sub.is_hide_set() || sub.get_name() == "help" {
            continue;
        }
        let sub_path = format!("{path} {}", sub.get_name());
        let about = sub.get_about().map(|a| a.to_string()).unwrap_or_default();
        out.push(format!(
            "| `{sub_path}` | {} | {} |",
            cell(&about),
            flags(sub, false)
        ));
        rows(sub, &sub_path, out);
    }
}

/// The generated reference, markers included.
fn reference() -> String {
    let mut cli = super::command();
    cli.build();
    let mut out = vec![
        BEGIN.to_string(),
        String::new(),
        format!("Flags on every command: {}.", flags(&cli, true)),
        String::new(),
        format!(
            "Behind a cargo feature, and not listed here: {}.",
            super::discover::FEATURE_GATED
                .iter()
                .map(|c| format!("`blut {c}`"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        String::new(),
        "| Command | What it does | Flags and arguments |".to_string(),
        "|---|---|---|".to_string(),
    ];
    rows(&cli, "blut", &mut out);
    out.push(String::new());
    out.push(END.to_string());
    out.join("\n")
}

#[cfg(not(feature = "p2p"))]
#[test]
fn cli_reference_matches_the_tree() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/CLI.md");
    // A Windows checkout may turn the file's line ends into CRLF.
    let doc = std::fs::read_to_string(path)
        .expect("read docs/CLI.md")
        .replace("\r\n", "\n");
    let start = doc
        .find(BEGIN)
        .expect("docs/CLI.md has the reference start marker");
    let end = doc[start..]
        .find(END)
        .expect("docs/CLI.md has the reference end marker")
        + start;
    let current = &doc[start..end + END.len()];
    let want = reference();
    if current == want {
        return;
    }
    if std::env::var_os("BLUT_WRITE_CLI_REFERENCE").is_some() {
        let updated = format!("{}{want}{}", &doc[..start], &doc[end + END.len()..]);
        std::fs::write(path, updated).expect("write docs/CLI.md");
        return;
    }
    panic!(
        "docs/CLI.md's command reference differs from the command tree; rerun \
         this test with BLUT_WRITE_CLI_REFERENCE=1 and review the diff"
    );
}

/// A hidden command or flag never reaches the reference, and a visible one
/// always does, so a blind generator fails here.
#[test]
fn the_reference_lists_visible_items_only() {
    let mut planted = clap::Command::new("t")
        .subcommand(
            clap::Command::new("shown")
                .about("Shown | here")
                .arg(clap::Arg::new("seen").long("seen"))
                .arg(clap::Arg::new("unseen").long("unseen").hide(true)),
        )
        .subcommand(clap::Command::new("secret").hide(true));
    planted.build();
    let mut out = Vec::new();
    rows(&planted, "t", &mut out);
    assert_eq!(out, ["| `t shown` | Shown \\| here | `--seen` |"]);
    let all = reference();
    assert!(
        all.contains("| `blut exp try` |"),
        "a visible command is missing"
    );
    assert!(!all.contains("node-exec"), "a hidden command is listed");
    assert!(!all.contains("queue tick`"), "a hidden command is listed");
}
