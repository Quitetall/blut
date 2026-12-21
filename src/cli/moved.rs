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

/// Every moved spelling (0.4). `join` and `leave` moved under `cluster`,
/// which exists only in builds with the `p2p` feature.
pub(crate) const MOVED: &[Moved] = &[
    Moved {
        old: &["log"],
        new: &["logs"],
    },
    Moved {
        old: &["unpause"],
        new: &["resume"],
    },
    Moved {
        old: &["runs"],
        new: &["compare", "--by", "recipe"],
    },
    Moved {
        old: &["runs", "diff"],
        new: &["compare"],
    },
    Moved {
        old: &["runs", "compare"],
        new: &["compare", "--by", "recipe"],
    },
    Moved {
        old: &["runs", "resolve"],
        new: &["lineage", "resolve"],
    },
    Moved {
        old: &["lineage", "diff"],
        new: &["compare", "--by", "lineage"],
    },
    Moved {
        old: &["exp", "compare"],
        new: &["compare", "--by", "recipe"],
    },
    Moved {
        old: &["exp", "resolve"],
        new: &["lineage", "resolve"],
    },
    Moved {
        old: &["experiment", "compare"],
        new: &["compare", "--by", "recipe"],
    },
    Moved {
        old: &["experiment", "resolve"],
        new: &["lineage", "resolve"],
    },
    Moved {
        old: &["ledger"],
        new: &["exp", "ledger"],
    },
    Moved {
        old: &["ledger", "promote"],
        new: &["exp", "ledger", "mark-canonical"],
    },
    Moved {
        old: &["registry"],
        new: &["catalog"],
    },
    Moved {
        old: &["errors"],
        new: &["results", "--errors"],
    },
    Moved {
        old: &["errors", "list"],
        new: &["catalog", "errors"],
    },
    Moved {
        old: &["errors", "show"],
        new: &["results", "--errors"],
    },
    Moved {
        old: &["checks"],
        new: &["results", "--checks"],
    },
    Moved {
        old: &["connectors"],
        new: &["catalog", "connectors"],
    },
    Moved {
        old: &["partition"],
        new: &["recipe", "partition"],
    },
    Moved {
        old: &["footprint"],
        new: &["queue", "footprint"],
    },
    Moved {
        old: &["policy"],
        new: &["schedule", "policy"],
    },
    Moved {
        old: &["sensor"],
        new: &["schedule", "sensor"],
    },
    Moved {
        old: &["sensord"],
        new: &["schedule", "daemon"],
    },
    Moved {
        old: &["sla"],
        new: &["schedule", "sla"],
    },
    Moved {
        old: &["catalog", "rebuild"],
        new: &["dataset", "catalog", "rebuild"],
    },
    Moved {
        old: &["catalog", "search"],
        new: &["dataset", "catalog", "search"],
    },
    Moved {
        old: &["catalog", "show"],
        new: &["dataset", "catalog", "show"],
    },
    Moved {
        old: &["catalog", "tag"],
        new: &["dataset", "catalog", "tag"],
    },
    Moved {
        old: &["data"],
        new: &["dataset", "ingest"],
    },
    #[cfg(feature = "p2p")]
    Moved {
        old: &["join"],
        new: &["cluster", "join"],
    },
    #[cfg(feature = "p2p")]
    Moved {
        old: &["leave"],
        new: &["cluster", "leave"],
    },
];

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
/// that does not parse, an old spelling that is still a command, an old
/// spelling equal to its new one, or an old spelling listed twice.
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
        // An old spelling that is still a command would shadow it.
        let mut cmd = super::Cli::command();
        cmd.build();
        let mut node = Some(&cmd);
        for word in moved.old {
            node = node.and_then(|c| c.find_subcommand(word));
        }
        if node.is_some() {
            problems.push(format!("`{old}` is still a command"));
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

    /// Every top-level spelling 0.4 removed is refused with exit 2, and the
    /// message names a replacement that parses.
    #[test]
    fn every_removed_0_3_spelling_is_refused() {
        let mut removed = vec![
            "log",
            "unpause",
            "runs",
            "ledger",
            "registry",
            "errors",
            "checks",
            "connectors",
            "partition",
            "footprint",
            "policy",
            "sensor",
            "sensord",
            "sla",
            "data",
        ];
        if cfg!(feature = "p2p") {
            removed.extend(["join", "leave"]);
        }
        for old in removed {
            let err = refusal(MOVED, &os(&["blut", old, "x"]))
                .unwrap_or_else(|| panic!("`blut {old}` is not refused"));
            assert_eq!(super::super::exit_code_of(&err), 2, "{old}");
            let message = err.to_string();
            assert!(
                message.starts_with(&format!("`blut {old}` is now `blut ")),
                "{message}"
            );
        }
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
        // `jobs` moves to itself, and is still a command.
        assert_eq!(problems.len(), 3, "{problems:?}");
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
