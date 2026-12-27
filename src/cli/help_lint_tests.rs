// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The help standard, held to the whole rendered clap tree, hidden commands
//! included (docs/CLI_STANDARD.md, "Help"):
//!
//! - no jargon: design-record and issue numbers, version tags, internal
//!   planning ids, section signs, "Phase", or one project's domain terms;
//! - every about is one line of at most 80 characters;
//! - every leaf has an `Examples:` block, and every example parses.
//!
//! Each check is a plain function over text, and a planted violation of each
//! kind must be caught, so a check that has gone blind fails too.

use super::examples;

/// Domain terms of one project that the engine's help must not use. Matched
/// as whole words, any case.
const DOMAIN_TERMS: &[&str] = &[
    "val_r",
    "best_val_r",
    "prd",
    "eeg",
    "codec",
    "lamquant",
    "tuh",
    "truth_ledger",
    "phi",
    "clinical",
];

/// Uppercase ids that look like planning ids but are ordinary words here.
const ID_ALLOWLIST: &[&str] = &["S3"];

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The words of `text`: maximal runs of letters, digits and `_`, with their
/// byte offsets.
fn words(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        match (start, is_word_char(c)) {
            (None, true) => start = Some(i),
            (Some(s), false) => {
                out.push((s, &text[s..i]));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        out.push((s, &text[s..]));
    }
    out
}

/// Every piece of jargon in `text`, each with a little context.
pub(super) fn jargon(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let context = |at: usize| -> String {
        let start = text[..at]
            .char_indices()
            .rev()
            .nth(8)
            .map(|(i, _)| i)
            .unwrap_or(0);
        text[start..].chars().take(32).collect()
    };
    let bytes = text.as_bytes();
    let ws = words(text);
    for (n, (at, word)) in ws.iter().enumerate() {
        let lower = word.to_ascii_lowercase();
        let next = ws.get(n + 1);
        let gap = next.map(|(next_at, _)| &text[at + word.len()..*next_at]);
        let next_is_number = next.is_some_and(|(_, w)| w.chars().all(|c| c.is_ascii_digit()));
        // ADR 0170, adr-0170, ADR0170.
        let adr = (lower == "adr"
            && next_is_number
            && gap.is_some_and(|g| g == " " || g == "-" || g.is_empty()))
            || (lower.starts_with("adr")
                && lower.len() > 3
                && lower[3..].chars().all(|c| c.is_ascii_digit()));
        // v0.4, v1.2 (a version tag).
        let version = word.len() >= 2
            && word.starts_with('v')
            && word[1..].chars().all(|c| c.is_ascii_digit())
            && gap == Some(".")
            && next_is_number;
        // G2, A3, P137, S5, D8: one capital and digits.
        let id = word.len() >= 2
            && word.as_bytes()[0].is_ascii_uppercase()
            && word[1..].chars().all(|c| c.is_ascii_digit())
            && !ID_ALLOWLIST.contains(word);
        // PT-PLACE, EX-3: a planning prefix and a dash.
        let prefixed = (*word == "PT" || *word == "EX") && gap == Some("-");
        let phase = *word == "Phase";
        let domain = DOMAIN_TERMS.contains(&lower.as_str());
        if adr || version || id || prefixed || phase || domain {
            found.push(context(*at));
        }
    }
    for (i, c) in text.char_indices() {
        // #123, an issue reference.
        let issue = c == '#' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
        if issue || c == '§' {
            found.push(context(i));
        }
    }
    found
}

/// What is wrong with one about line.
pub(super) fn about_problem(about: &str) -> Option<String> {
    if about.contains('\n') {
        return Some("is more than one line".into());
    }
    let len = about.chars().count();
    if len > 80 {
        return Some(format!("is {len} characters (at most 80)"));
    }
    if about.trim().is_empty() {
        return Some("is empty".into());
    }
    None
}

/// One command of the tree, at `path`.
struct Node<'a> {
    path: String,
    cmd: &'a clap::Command,
}

fn walk<'a>(cmd: &'a clap::Command, path: &str, out: &mut Vec<Node<'a>>) {
    for sub in cmd.get_subcommands() {
        if sub.get_name() == "help" {
            continue;
        }
        let sub_path = if path.is_empty() {
            sub.get_name().to_string()
        } else {
            format!("{path} {}", sub.get_name())
        };
        out.push(Node {
            path: sub_path.clone(),
            cmd: sub,
        });
        walk(sub, &sub_path, out);
    }
}

fn built() -> clap::Command {
    let mut cli = super::command();
    cli.build();
    cli
}

/// Every help text of `cmd` and its arguments.
fn texts(cmd: &clap::Command) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut push = |what: &str, text: Option<&clap::builder::StyledStr>| {
        if let Some(t) = text {
            out.push((what.to_string(), t.to_string()));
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
        for value in arg.get_possible_values() {
            push(&format!("--{id} {}", value.get_name()), value.get_help());
        }
    }
    out
}

#[test]
fn no_help_text_carries_jargon() {
    let cli = built();
    let mut nodes = vec![Node {
        path: "blut".into(),
        cmd: &cli,
    }];
    walk(&cli, "", &mut nodes);
    assert!(
        nodes.len() > 150,
        "the walk saw only {} commands",
        nodes.len()
    );
    let mut offenders = Vec::new();
    for node in &nodes {
        for (what, text) in texts(node.cmd) {
            for hit in jargon(&text) {
                offenders.push(format!("{} {what}: {hit}", node.path));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "{} help texts carry jargon:\n{}",
        offenders.len(),
        offenders.join("\n")
    );
}

#[test]
fn every_about_is_one_short_line() {
    let cli = built();
    let mut nodes = Vec::new();
    walk(&cli, "", &mut nodes);
    let mut offenders: Vec<String> = nodes
        .iter()
        .filter_map(|n| {
            let about = n.cmd.get_about().map(|a| a.to_string()).unwrap_or_default();
            about_problem(&about).map(|p| format!("{}: about {p}: {about:?}", n.path))
        })
        .collect();
    if let Some(p) = about_problem(&cli.get_about().map(|a| a.to_string()).unwrap_or_default()) {
        offenders.push(format!("blut: about {p}"));
    }
    assert!(offenders.is_empty(), "{}", offenders.join("\n"));
}

/// Whether `path` names a command this build has: the commands behind a
/// cargo feature (`discover::FEATURE_GATED`) are checked only in a build
/// with it.
fn in_this_build(path: &str) -> bool {
    let top = path.split(' ').next().unwrap_or_default();
    !super::discover::FEATURE_GATED.contains(&top)
        || super::command().find_subcommand(top).is_some()
}

#[test]
fn every_leaf_has_examples_and_every_entry_is_a_leaf() {
    let cli = built();
    let mut nodes = Vec::new();
    walk(&cli, "", &mut nodes);
    let leaves: Vec<&Node> = nodes
        .iter()
        .filter(|n| n.cmd.get_subcommands().all(|s| s.get_name() == "help"))
        .collect();
    let mut problems = Vec::new();
    for leaf in &leaves {
        if examples::NO_EXAMPLE.contains(&leaf.path.as_str()) {
            continue;
        }
        let after = leaf
            .cmd
            .get_after_help()
            .map(|a| a.to_string())
            .unwrap_or_default();
        if !after.contains("Examples:\n  blut ") {
            problems.push(format!("`{}` has no examples", leaf.path));
        }
    }
    for (path, list) in examples::EXAMPLES {
        if !in_this_build(path) {
            continue;
        }
        if !leaves.iter().any(|l| l.path == *path) {
            problems.push(format!("examples for `{path}`, which is no leaf"));
        }
        if list.is_empty() {
            problems.push(format!("`{path}` has an empty example list"));
        }
        if examples::EXAMPLES.iter().filter(|(p, _)| p == path).count() > 1 {
            problems.push(format!("`{path}` is listed twice"));
        }
    }
    problems.dedup();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn every_example_parses_as_the_command_it_documents() {
    use clap::error::ErrorKind;
    let mut problems = Vec::new();
    for (path, list) in examples::EXAMPLES.iter().filter(|(p, _)| in_this_build(p)) {
        for example in *list {
            // A shell redirection (`> file`) is not an argument.
            let mut argv = examples::split(example);
            if let Some(at) = argv.iter().position(|w| w == ">") {
                argv.truncate(at);
            }
            let want: Vec<&str> = path.split(' ').collect();
            if argv.first().map(String::as_str) != Some("blut") {
                problems.push(format!("`{example}` does not start with `blut`"));
                continue;
            }
            // The example must run the command it is listed under.
            let words: Vec<&str> = argv[1..]
                .iter()
                .map(String::as_str)
                .filter(|w| !w.starts_with('-'))
                .take(want.len())
                .collect();
            if words != want {
                problems.push(format!("`{example}` is listed under `{path}`"));
            }
            match super::command().try_get_matches_from(&argv) {
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::DisplayHelp => {}
                Err(e) => problems.push(format!(
                    "`{example}`: {}",
                    e.render().to_string().lines().next().unwrap_or("")
                )),
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// Each check catches a planted violation of each kind it exists for, and
/// passes clean text, so a blind check fails here.
#[test]
fn the_checks_catch_planted_violations() {
    for planted in [
        "removed by ADR 0170",
        "see adr-0154",
        "fixes #142",
        "since v0.20",
        "hidden until the release (D8)",
        "the G2 sensor",
        "slice P137",
        "as PT-PLACE reads",
        "EX-3 decided",
        "§2 rows",
        "Phase G",
        "best_val_r",
        "the per-band PRD",
        "an EEG corpus",
        "the codec",
        "LamQuant tree",
        "dataset://tuh@v3",
        "docs/TRUTH_LEDGER.md",
        "excludes PHI",
        "clinical data",
    ] {
        assert!(!jargon(planted).is_empty(), "missed: {planted:?}");
    }
    for clean in [
        "Run a recipe on S3-compatible storage at 0.05 significance",
        "List jobs, running and finished",
        "a P2P mesh of peers; UTF-8 names; sha256 hashes",
        "Exit 0 when READY",
    ] {
        assert_eq!(jargon(clean), Vec::<String>::new(), "flagged: {clean:?}");
    }
    assert!(about_problem("two\nlines").is_some());
    assert!(about_problem(&"x".repeat(81)).is_some());
    assert!(about_problem(&"x".repeat(80)).is_none());
    assert!(about_problem("").is_some());
    assert_eq!(
        examples::split(r#"blut recipe run train --args '{"lr": 0.1}'"#),
        ["blut", "recipe", "run", "train", "--args", r#"{"lr": 0.1}"#]
    );
}

/// The only commands that stay out of `--help`: internal plumbing a person
/// never types (docs/CLI_STANDARD.md). Everything else is visible.
const HIDDEN_PLUMBING: &[&str] = &[
    "node-exec",
    "queue tick",
    "queue install-tick",
    "queue prune-jobs",
    "queue outside",
];

/// Every hidden command and hidden argument under `cmd`, by path.
fn hidden_surface(cmd: &clap::Command) -> Vec<String> {
    let mut nodes = vec![Node {
        path: String::new(),
        cmd,
    }];
    walk(cmd, "", &mut nodes);
    let mut out = Vec::new();
    for node in &nodes {
        if node.cmd.is_hide_set() {
            out.push(node.path.clone());
        }
        for arg in node.cmd.get_arguments().filter(|a| a.is_hide_set()) {
            out.push(
                format!("{} --{}", node.path, arg.get_id())
                    .trim()
                    .to_string(),
            );
        }
    }
    out
}

#[test]
fn only_the_plumbing_is_hidden() {
    let cli = built();
    let mut hidden = hidden_surface(&cli);
    hidden.sort();
    let mut want: Vec<String> = HIDDEN_PLUMBING.iter().map(|s| s.to_string()).collect();
    want.sort();
    assert_eq!(hidden, want, "the hidden surface changed");
    // The check sees a planted hidden command and a planted hidden flag.
    let planted = clap::Command::new("t")
        .subcommand(clap::Command::new("a").hide(true))
        .subcommand(clap::Command::new("b").arg(clap::Arg::new("x").long("x").hide(true)));
    assert_eq!(hidden_surface(&planted), ["a", "b --x"]);
}

/// The commands and flags that were hidden until this release, each shown
/// in an example of its command, so a reader sees how to use it.
const NEWLY_VISIBLE_FLAGS: &[(&str, &[&str])] = &[
    (
        "run",
        &[
            "--priority",
            "--project",
            "--supersede",
            "--supersede-ref",
            "--generation",
            "--freezable",
            "--after",
            "--retain",
            "--env-pass",
            "--env-pass-prefix",
            "--attach",
            "--label",
            "--log-max-bytes",
            "--shared-cache",
        ],
    ),
    ("recipe run", &["--intent"]),
    ("plan run", &["--intent", "--after"]),
    ("model resolve", &["--json"]),
    ("model history", &["--json"]),
    (
        "queue estimate",
        &[
            "--node",
            "--place",
            "--cpu",
            "--ram-gib",
            "--gpus",
            "--class",
            "--input-bytes",
            "--input-on",
            "--nodes",
        ],
    ),
    ("queue rules", &["--pool", "--gpu"]),
];

/// The flags of `NEWLY_VISIBLE_FLAGS` that no example of their command uses.
fn flags_without_example(table: &[(&str, &[&str])]) -> Vec<String> {
    let mut missing = Vec::new();
    for (path, flags) in table {
        let list = examples::EXAMPLES
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, e)| *e)
            .unwrap_or_default();
        for flag in *flags {
            let used = list
                .iter()
                .any(|e| examples::split(e).iter().any(|w| w == flag));
            if !used {
                missing.push(format!("`blut {path} {flag}`"));
            }
        }
    }
    missing
}

#[test]
fn every_newly_visible_flag_has_an_example() {
    let missing = flags_without_example(NEWLY_VISIBLE_FLAGS);
    assert!(
        missing.is_empty(),
        "no example uses:\n{}",
        missing.join("\n")
    );
    // And a flag no example uses is caught.
    assert_eq!(
        flags_without_example(&[("run", &["--no-such-flag"])]),
        ["`blut run --no-such-flag`"]
    );
}
