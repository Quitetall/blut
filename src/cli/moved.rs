// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Spellings that moved (docs/CLI_STANDARD.md, "Renames"). An old spelling
//! is refused before the arguments are parsed, with exit 2 and a message
//! naming the new one: a refusal, never an alias.

use super::exit::{CliExit, ErrorCode};

/// One moved spelling: the words of the old command (after `blut`) and those
/// of its replacement.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Moved {
    pub(crate) old: &'static [&'static str],
    pub(crate) new: &'static [&'static str],
}

/// Every moved spelling.
pub(crate) const MOVED: &[Moved] = &[];

/// The words of `args` (`args[0]` is the program) after any leading shared
/// flags, up to the first other option.
fn command_words(args: &[std::ffi::OsString]) -> Vec<&str> {
    let mut words = Vec::new();
    let mut iter = args.iter().skip(1).map(|a| a.to_str());
    while let Some(arg) = iter.next() {
        let Some(arg) = arg else { break };
        match arg {
            "--json" | "-y" | "--yes" | "-q" | "--quiet" | "-v" | "--verbose" => {}
            "--color" => {
                iter.next();
            }
            _ if arg.starts_with("--color=") => {}
            _ if arg.starts_with('-') => break,
            _ => words.push(arg),
        }
    }
    words
}

/// The refusal for `args` when they start with a spelling in `table`.
pub(crate) fn refusal(table: &[Moved], args: &[std::ffi::OsString]) -> Option<anyhow::Error> {
    let words = command_words(args);
    let moved = table
        .iter()
        .filter(|m| words.starts_with(m.old))
        .max_by_key(|m| m.old.len())?;
    let new = moved.new.join(" ");
    let mut remedy = vec!["blut".to_string()];
    remedy.extend(moved.new.iter().map(|w| w.to_string()));
    Some(CliExit::coded(
        ErrorCode::Moved,
        format!("`blut {}` is now `blut {new}`", moved.old.join(" ")),
        Some(format!("blut {new} --help")),
        Some(remedy),
    ))
}

/// What is wrong with `table` against the real command tree: a replacement
/// that does not parse, an old spelling equal to its new one, or an old
/// spelling listed twice.
#[cfg(test)]
pub(crate) fn check_table(table: &[Moved]) -> Vec<String> {
    use clap::CommandFactory;
    let mut problems = Vec::new();
    for (i, moved) in table.iter().enumerate() {
        let old = moved.old.join(" ");
        if moved.old.is_empty() || moved.new.is_empty() {
            problems.push(format!("entry {i}: an empty spelling"));
            continue;
        }
        if moved.old == moved.new {
            problems.push(format!("`{old}` moves to itself"));
        }
        if table[..i].iter().any(|m| m.old == moved.old) {
            problems.push(format!("`{old}` is listed twice"));
        }
        let mut argv = vec!["blut"];
        argv.extend(moved.new);
        argv.push("--help");
        match super::Cli::command().try_get_matches_from(argv) {
            Err(e) if e.kind() == clap::error::ErrorKind::DisplayHelp => {}
            Err(e) => problems.push(format!(
                "`{old}` → `{}` does not parse: {}",
                moved.new.join(" "),
                e.render().to_string().lines().next().unwrap_or("")
            )),
            Ok(_) => problems.push(format!("`{}` did not reach --help", moved.new.join(" "))),
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(args: &[&str]) -> Vec<std::ffi::OsString> {
        args.iter().map(Into::into).collect()
    }

    /// Every replacement in the real table parses against the real tree.
    #[test]
    fn every_replacement_parses() {
        let problems = check_table(MOVED);
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn the_check_catches_a_planted_bad_entry() {
        let bad = [
            Moved {
                old: &["gone"],
                new: &["no-such-command"],
            },
            Moved {
                old: &["jobs"],
                new: &["jobs"],
            },
        ];
        let problems = check_table(&bad);
        assert_eq!(problems.len(), 2, "{problems:?}");
        let good = [Moved {
            old: &["gone"],
            new: &["queue"],
        }];
        assert!(check_table(&good).is_empty());
    }

    #[test]
    fn an_old_spelling_is_refused_with_exit_2_naming_the_new_one() {
        let table = [
            Moved {
                old: &["runs"],
                new: &["compare"],
            },
            Moved {
                old: &["runs", "diff"],
                new: &["compare", "--by", "recipe"],
            },
        ];
        let err = refusal(&table, &os(&["blut", "--json", "runs", "diff", "x"])).unwrap();
        assert_eq!(super::super::exit_code_of(&err), 2);
        assert_eq!(
            err.to_string(),
            "`blut runs diff` is now `blut compare --by recipe`"
        );
        let exit = super::super::exit::find(&err).unwrap();
        assert_eq!(exit.error_code(), ErrorCode::Moved);
        assert_eq!(
            exit.remedy().unwrap(),
            ["blut", "compare", "--by", "recipe"]
        );
        assert!(refusal(&table, &os(&["blut", "runs", "--json"])).is_some());
        assert!(refusal(&table, &os(&["blut", "jobs", "runs"])).is_none());
        assert!(refusal(&table, &os(&["blut", "--color", "runs", "runs"])).is_some());
        assert!(refusal(&table, &os(&["blut", "--id", "runs"])).is_none());
    }
}
