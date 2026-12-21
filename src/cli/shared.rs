// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The shared flags (docs/CLI_STANDARD.md, "Shared flags"): `--json`,
//! `-y/--yes`, `-q/--quiet`, `-v/--verbose` and `--color`, defined once here
//! and flattened into the top level as global flags, so every command
//! accepts them before or after its name.
//!
//! A command that declares its own `json` (or `yes`) field keeps it: clap
//! skips propagating a global flag into a command that already has an
//! argument of the same id, and fills that argument from the global one
//! when the flag is given at another level. `blut --json jobs` and
//! `blut jobs --json` therefore mean the same. A test holds every such
//! local copy to the global's spelling and kind.
//!
//! What the flags were after parsing is kept in [`current`],
//! for code that does not see the parsed tree (the error printer).

use std::io::IsTerminal;
use std::sync::RwLock;

/// The long names of the shared flags.
#[cfg(test)]
pub(crate) const SHARED_LONGS: &[&str] = &["json", "yes", "quiet", "verbose", "color"];

/// The shared flags, flattened into the top level.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Eq)]
#[command(next_help_heading = "Global options")]
pub(crate) struct SharedFlags {
    /// Print one JSON object on stdout, errors included.
    #[arg(long, global = true)]
    pub(crate) json: bool,
    /// Apply without asking.
    ///
    /// Without it, a change asks at a terminal, and only shows its plan on a
    /// pipe or with --json.
    #[arg(short = 'y', long, global = true)]
    pub(crate) yes: bool,
    /// Print only errors and the result.
    #[arg(short = 'q', long, global = true, conflicts_with = "verbose")]
    pub(crate) quiet: bool,
    /// Also print debug notices on stderr (`RUST_LOG` overrides).
    ///
    /// The notices say where each command was placed, which lock a launch
    /// holds and which admission floor it was billed.
    #[arg(short = 'v', long, global = true)]
    pub(crate) verbose: bool,
    /// When to use color.
    ///
    /// `auto` colors a terminal, unless NO_COLOR is set; CLICOLOR_FORCE
    /// colors a pipe too.
    #[arg(long, global = true, value_enum, default_value_t = Color::Auto, value_name = "WHEN")]
    pub(crate) color: Color,
}

/// `--color`.
#[derive(clap::ValueEnum, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Color {
    #[default]
    Auto,
    Always,
    Never,
}

impl Color {
    /// Whether to color a stream: `tty` is whether that stream is a
    /// terminal, `no_color` and `clicolor_force` the values of `NO_COLOR` and
    /// `CLICOLOR_FORCE`. An empty `NO_COLOR` does not count (no-color.org);
    /// `CLICOLOR_FORCE=0` does not either.
    pub(crate) fn enabled(
        self,
        tty: bool,
        no_color: Option<&str>,
        clicolor_force: Option<&str>,
    ) -> bool {
        match self {
            Color::Always => true,
            Color::Never => false,
            Color::Auto => {
                if no_color.is_some_and(|v| !v.is_empty()) {
                    false
                } else if clicolor_force.is_some_and(|v| !v.is_empty() && v != "0") {
                    true
                } else {
                    tty
                }
            }
        }
    }

    /// The clap color choice for help and usage errors. `Auto` leaves the
    /// terminal check to clap.
    pub(crate) fn clap(self) -> clap::ColorChoice {
        let env = |name| std::env::var(name).ok();
        match self {
            Color::Always => clap::ColorChoice::Always,
            Color::Never => clap::ColorChoice::Never,
            Color::Auto => {
                let (no_color, force) = (env("NO_COLOR"), env("CLICOLOR_FORCE"));
                if !self.enabled(true, no_color.as_deref(), force.as_deref()) {
                    clap::ColorChoice::Never
                } else if self.enabled(false, no_color.as_deref(), force.as_deref()) {
                    clap::ColorChoice::Always
                } else {
                    clap::ColorChoice::Auto
                }
            }
        }
    }
}

static CURRENT: RwLock<Option<SharedFlags>> = RwLock::new(None);

/// Record the parsed shared flags for the process.
pub(crate) fn set_current(flags: &SharedFlags) {
    if let Ok(mut current) = CURRENT.write() {
        *current = Some(flags.clone());
    }
}

/// The shared flags this process was given, or the defaults before parsing.
pub(crate) fn current() -> SharedFlags {
    CURRENT
        .read()
        .ok()
        .and_then(|c| c.clone())
        .unwrap_or_default()
}

/// Whether to color stderr, after `--color`, `NO_COLOR` and `CLICOLOR_FORCE`.
pub(crate) fn color_stderr() -> bool {
    let env = |name| std::env::var(name).ok();
    current().color.enabled(
        std::io::stderr().is_terminal(),
        env("NO_COLOR").as_deref(),
        env("CLICOLOR_FORCE").as_deref(),
    )
}

/// What a command that changes something does (docs/CLI_STANDARD.md,
/// "Confirmation").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Confirm {
    /// `--yes`: apply without asking.
    Apply,
    /// At a terminal without `--yes`: ask, and apply only on a yes.
    Ask,
    /// On a pipe or with `--json`, without `--yes`: show the plan, change
    /// nothing.
    PlanOnly,
}

/// The confirmation rule: `--yes` applies; otherwise a terminal (stdin and
/// stderr both) asks, and anything else (a pipe, `--json`) only shows the
/// plan.
pub(crate) fn confirm(yes: bool, json: bool, interactive: bool) -> Confirm {
    if yes {
        Confirm::Apply
    } else if interactive && !json {
        Confirm::Ask
    } else {
        Confirm::PlanOnly
    }
}

/// Whether stdin and stderr are both terminals, so a question can be asked.
pub(crate) fn interactive() -> bool {
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Ask `question` on stderr and read the answer from stdin: `y` or `yes`
/// is a yes, anything else (an empty line, end of input) a no.
pub(crate) fn ask(question: &str) -> anyhow::Result<bool> {
    use std::io::Write;
    eprint!("{question} [y/N] ");
    std::io::stderr().flush().ok();
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    Ok(matches!(
        answer.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// Whether `--json` is among `args` (`args[0]` is the program), before any
/// `--` that ends the options. For errors raised before the arguments parse.
pub(crate) fn json_in_argv(args: &[std::ffi::OsString]) -> bool {
    args.iter()
        .skip(1)
        .take_while(|a| a.as_os_str() != "--")
        .any(|a| a.as_os_str() == "--json")
}

/// The `--color` value in `args`, if it is given and valid, for clap's own
/// help and usage-error rendering, which happen before the parse completes.
pub(crate) fn color_in_argv(args: &[std::ffi::OsString]) -> Color {
    use clap::ValueEnum;
    let mut found = Color::Auto;
    let mut iter = args.iter().skip(1).take_while(|a| a.as_os_str() != "--");
    while let Some(arg) = iter.next() {
        let Some(arg) = arg.to_str() else { continue };
        let value = if arg == "--color" {
            iter.next().and_then(|v| v.to_str())
        } else {
            arg.strip_prefix("--color=")
        };
        if let Some(choice) = value.and_then(|v| Color::from_str(v, false).ok()) {
            found = choice;
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{Arg, CommandFactory};

    fn os(args: &[&str]) -> Vec<std::ffi::OsString> {
        args.iter().map(Into::into).collect()
    }

    /// Every argument in the tree, with the path of the command that
    /// declares it.
    fn all_args(cmd: &clap::Command, path: &str, out: &mut Vec<(String, Arg)>) {
        for arg in cmd.get_arguments() {
            out.push((path.to_string(), arg.clone()));
        }
        for sub in cmd.get_subcommands() {
            all_args(sub, &format!("{path} {}", sub.get_name()), out);
        }
    }

    /// Each shared flag is declared once, as a global flag at the top
    /// level, and no command redeclares its long or short spelling for
    /// anything else. A command's own `--json` (or `--yes`) is allowed only
    /// as the same id and kind, which clap fills from the global flag.
    #[test]
    fn shared_flags_are_defined_once() {
        let mut cli = super::super::Cli::command();
        let globals: Vec<Arg> = cli
            .get_arguments()
            .filter(|a| a.is_global_set())
            .cloned()
            .collect();
        for long in SHARED_LONGS {
            let at_top: Vec<&Arg> = globals
                .iter()
                .filter(|a| a.get_long() == Some(long))
                .collect();
            assert_eq!(
                at_top.len(),
                1,
                "--{long} must be one global flag at the top"
            );
            assert_eq!(
                at_top[0].get_id().as_str(),
                *long,
                "--{long} has id `{long}`"
            );
        }
        let shorts: Vec<(char, &str)> = globals
            .iter()
            .filter_map(|a| a.get_short().map(|s| (s, a.get_id().as_str())))
            .collect();
        // Unbuilt, so only declared arguments are visited: no propagated copy.
        let mut args = Vec::new();
        for sub in cli.get_subcommands() {
            all_args(sub, &format!("blut {}", sub.get_name()), &mut args);
        }
        let mut problems = Vec::new();
        for (path, arg) in &args {
            let id = arg.get_id().as_str();
            if let Some(long) = arg.get_long()
                && SHARED_LONGS.contains(&long)
            {
                let global = globals.iter().find(|g| g.get_long() == Some(long)).unwrap();
                let same_kind = id == long
                    && arg.get_num_args() == global.get_num_args()
                    && format!("{:?}", arg.get_action()) == format!("{:?}", global.get_action());
                if !same_kind || long != "json" {
                    problems.push(format!("{path}: redeclares --{long} as `{id}`"));
                }
            } else if SHARED_LONGS.contains(&id) {
                problems.push(format!(
                    "{path}: argument id `{id}` shadows the shared flag"
                ));
            }
            if let Some(short) = arg.get_short()
                && let Some((_, owner)) = shorts.iter().find(|(s, _)| *s == short)
                && id != *owner
            {
                problems.push(format!("{path}: -{short} is the shared flag --{owner}"));
            }
        }
        assert!(
            problems.is_empty(),
            "shared flags redeclared:\n{}",
            problems.join("\n")
        );
        // The whole tree passes clap's own consistency checks.
        cli.build();
        cli.debug_assert();
    }

    #[test]
    fn a_global_flag_reaches_a_commands_own_json_from_either_side() {
        use clap::FromArgMatches;
        for argv in [["blut", "--json", "jobs"], ["blut", "jobs", "--json"]] {
            let matches = super::super::Cli::command()
                .try_get_matches_from(argv)
                .unwrap();
            let cli = super::super::Cli::from_arg_matches(&matches).unwrap();
            assert!(cli.shared.json, "{argv:?}: the global is set");
            match cli.command {
                Some(super::super::Command::Jobs { json, .. }) => {
                    assert!(json, "{argv:?}: the command's own --json is set")
                }
                other => panic!("{argv:?}: parsed as {other:?}"),
            }
        }
        use clap::Parser;
        let parsed = super::super::Cli::try_parse_from(["blut", "-q", "jobs", "-y"])
            .unwrap()
            .shared;
        assert!(parsed.quiet && parsed.yes && !parsed.json && !parsed.verbose);
        assert!(super::super::Cli::try_parse_from(["blut", "-q", "-v", "jobs"]).is_err());
    }

    #[test]
    fn color_follows_flag_then_no_color_then_clicolor_force_then_tty() {
        assert!(Color::Always.enabled(false, Some("1"), None));
        assert!(!Color::Never.enabled(true, None, Some("1")));
        assert!(Color::Auto.enabled(true, None, None));
        assert!(!Color::Auto.enabled(false, None, None));
        assert!(
            !Color::Auto.enabled(true, Some("1"), None),
            "NO_COLOR wins at a tty"
        );
        assert!(
            !Color::Auto.enabled(true, Some("1"), Some("1")),
            "NO_COLOR beats force"
        );
        assert!(
            Color::Auto.enabled(true, Some(""), None),
            "empty NO_COLOR is unset"
        );
        assert!(
            Color::Auto.enabled(false, None, Some("1")),
            "CLICOLOR_FORCE on a pipe"
        );
        assert!(!Color::Auto.enabled(false, None, Some("0")));
    }

    #[test]
    fn confirmation_applies_only_with_yes_and_asks_only_at_a_terminal() {
        assert_eq!(confirm(true, false, false), Confirm::Apply);
        assert_eq!(confirm(true, true, true), Confirm::Apply);
        assert_eq!(confirm(false, false, true), Confirm::Ask);
        assert_eq!(confirm(false, true, true), Confirm::PlanOnly);
        assert_eq!(confirm(false, false, false), Confirm::PlanOnly);
    }

    #[test]
    fn argv_scans_stop_at_the_option_terminator() {
        assert!(json_in_argv(&os(&["blut", "jobs", "--json"])));
        assert!(!json_in_argv(&os(&["blut", "run", "--", "tool", "--json"])));
        assert!(
            !json_in_argv(&os(&["--json"])),
            "the program name is not an option"
        );
        assert_eq!(
            color_in_argv(&os(&["blut", "--color", "never"])),
            Color::Never
        );
        assert_eq!(
            color_in_argv(&os(&["blut", "--color=always", "x"])),
            Color::Always
        );
        assert_eq!(color_in_argv(&os(&["blut", "--color=bogus"])), Color::Auto);
    }
}
