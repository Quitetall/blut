// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The exit codes (docs/CLI_STANDARD.md, "Exit codes"): the one table every
//! command exits by, printed under the top-level `--help`.
//!
//! An error carries its exit code as a [`CliExit`] somewhere in its chain.
//! [`run`](super::run) exits with that code after every drop has run; every
//! other error exits [`EXIT_FAILED`]. No other file names an exit code by
//! number; a test holds the sources to that.

use std::fmt;

/// Success.
pub const EXIT_OK: i32 = 0;
/// The command failed, or a check it ran found something.
pub const EXIT_FAILED: i32 = 1;
/// A usage error (bad flags or arguments), or a refusal.
pub const EXIT_USAGE: i32 = 2;
/// Not comparable, not ready, or not certain: the question had no answer.
pub const EXIT_NOT_COMPARABLE: i32 = 3;
/// Temporarily unavailable (`EX_TEMPFAIL`): the host did not admit the work
/// in time; try again later.
pub const EXIT_NOT_ADMITTED: i32 = 75;
/// Not Open (`EX_NOPERM`): `--require-open` refused a launch whose custody
/// is not Open, before any job existed (docs/EXPORT_BOUNDARY.md §4.1).
pub const EXIT_NOT_OPEN: i32 = 77;
/// A program the command needs is not installed.
pub const EXIT_NOT_INSTALLED: i32 = 127;
/// Interrupted: stopped by Ctrl-C, a signal or `blut cancel`.
pub const EXIT_INTERRUPTED: i32 = 130;

/// The table, in the order `--help` prints it.
pub const EXIT_TABLE: &[(i32, &str)] = &[
    (EXIT_OK, "ok"),
    (EXIT_FAILED, "failed, or a check found something"),
    (EXIT_USAGE, "usage error or refusal"),
    (
        EXIT_NOT_COMPARABLE,
        "not comparable, not ready or not certain",
    ),
    (
        EXIT_NOT_ADMITTED,
        "temporarily unavailable; try again later",
    ),
    (EXIT_NOT_OPEN, "refused: the launch's custody is not open"),
    (EXIT_NOT_INSTALLED, "a needed program is not installed"),
    (EXIT_INTERRUPTED, "interrupted"),
];

/// The table as `--help` prints it.
pub(crate) fn exit_table_help() -> String {
    let mut out = String::from("Exit codes:\n");
    for (code, meaning) in EXIT_TABLE {
        out.push_str(&format!("  {code:<4} {meaning}\n"));
    }
    out
}

/// The stable error codes of `blut.error/v1` (docs/CLI_STANDARD.md,
/// "Errors"). Append-only: a code once published is never renamed, reused
/// or removed; a test holds the list to its published prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    /// The command failed.
    Failed,
    /// Bad flags or arguments, or a refusal.
    Usage,
    /// The sides of a comparison are not comparable.
    NotComparable,
    /// The host did not admit the work in time.
    NotAdmitted,
    /// A needed program is not installed.
    NotInstalled,
    /// Stopped by Ctrl-C, a signal or `blut cancel`.
    Interrupted,
    /// A spelling that moved: the message names the new one.
    Moved,
    /// `--json` given to a command that has no JSON output.
    JsonUnsupported,
    /// `--require-open` refused a launch whose custody is not Open.
    NotOpen,
}

impl ErrorCode {
    /// Every code, in registration order.
    pub const ALL: &'static [ErrorCode] = &[
        ErrorCode::Failed,
        ErrorCode::Usage,
        ErrorCode::NotComparable,
        ErrorCode::NotAdmitted,
        ErrorCode::NotInstalled,
        ErrorCode::Interrupted,
        ErrorCode::Moved,
        ErrorCode::JsonUnsupported,
        ErrorCode::NotOpen,
    ];

    /// The code as `blut.error/v1` spells it.
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorCode::Failed => "failed",
            ErrorCode::Usage => "usage",
            ErrorCode::NotComparable => "not_comparable",
            ErrorCode::NotAdmitted => "not_admitted",
            ErrorCode::NotInstalled => "not_installed",
            ErrorCode::Interrupted => "interrupted",
            ErrorCode::Moved => "moved",
            ErrorCode::JsonUnsupported => "json_unsupported",
            ErrorCode::NotOpen => "not_open",
        }
    }

    /// The exit code an error of this code exits with.
    pub fn exit_code(self) -> i32 {
        match self {
            ErrorCode::Failed => EXIT_FAILED,
            ErrorCode::Usage | ErrorCode::Moved | ErrorCode::JsonUnsupported => EXIT_USAGE,
            ErrorCode::NotComparable => EXIT_NOT_COMPARABLE,
            ErrorCode::NotAdmitted => EXIT_NOT_ADMITTED,
            ErrorCode::NotInstalled => EXIT_NOT_INSTALLED,
            ErrorCode::Interrupted => EXIT_INTERRUPTED,
            ErrorCode::NotOpen => EXIT_NOT_OPEN,
        }
    }

    /// The code an error that names only its exit code has.
    pub fn for_exit(exit: i32) -> ErrorCode {
        match exit {
            EXIT_USAGE => ErrorCode::Usage,
            EXIT_NOT_COMPARABLE => ErrorCode::NotComparable,
            EXIT_NOT_ADMITTED => ErrorCode::NotAdmitted,
            EXIT_NOT_INSTALLED => ErrorCode::NotInstalled,
            EXIT_INTERRUPTED => ErrorCode::Interrupted,
            EXIT_NOT_OPEN => ErrorCode::NotOpen,
            _ => ErrorCode::Failed,
        }
    }
}

/// An error that sets the process exit code. Display and Debug are the inner
/// error's, so messages are unchanged.
pub struct CliExit {
    code: i32,
    source: anyhow::Error,
    error_code: Option<ErrorCode>,
    hint: Option<String>,
    remedy: Option<Vec<String>>,
    silent: bool,
}

impl CliExit {
    /// Attach exit code `code` to `err`.
    pub fn wrap(code: i32, err: anyhow::Error) -> anyhow::Error {
        anyhow::Error::new(CliExit::bare(code, err))
    }

    fn bare(code: i32, source: anyhow::Error) -> Self {
        CliExit {
            code,
            source,
            error_code: None,
            hint: None,
            remedy: None,
            silent: false,
        }
    }

    /// An error with a registered `error_code`, its message `msg`, and an
    /// optional `hint` line: the exact command to run next. When the hint
    /// is a command, `remedy` is its argv.
    pub fn coded(
        error_code: ErrorCode,
        msg: impl fmt::Display,
        hint: Option<String>,
        remedy: Option<Vec<String>>,
    ) -> anyhow::Error {
        anyhow::Error::new(CliExit {
            error_code: Some(error_code),
            hint,
            remedy,
            ..CliExit::bare(error_code.exit_code(), anyhow::anyhow!("{msg}"))
        })
    }

    /// Exit with `code` and print nothing more: the command already
    /// reported why (a check that printed its finding).
    pub fn silent(code: i32) -> anyhow::Error {
        anyhow::Error::new(CliExit {
            silent: true,
            ..CliExit::bare(code, anyhow::anyhow!("exit {code}"))
        })
    }

    /// An error with message `msg` and exit code `code`. Returns the
    /// `anyhow::Error` callers propagate, not a bare `CliExit`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(code: i32, msg: impl fmt::Display) -> anyhow::Error {
        Self::wrap(code, anyhow::anyhow!("{msg}"))
    }

    /// The exit code.
    pub fn code(&self) -> i32 {
        self.code
    }

    /// The registered code: the one given, else the exit code's.
    pub fn error_code(&self) -> ErrorCode {
        self.error_code
            .unwrap_or_else(|| ErrorCode::for_exit(self.code))
    }

    /// The `hint:` line, if any.
    pub fn hint(&self) -> Option<&str> {
        self.hint.as_deref()
    }

    /// The remedy's argv, if any.
    pub fn remedy(&self) -> Option<&[String]> {
        self.remedy.as_deref()
    }

    /// Whether the command already reported this error itself.
    pub fn is_silent(&self) -> bool {
        self.silent
    }

    /// The error it wraps. [`source`](std::error::Error::source) skips it,
    /// so a walk of the chain does not see that error itself.
    pub(crate) fn inner(&self) -> &anyhow::Error {
        &self.source
    }
}

impl fmt::Display for CliExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.source, f)
    }
}

impl fmt::Debug for CliExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.source, f)
    }
}

impl std::error::Error for CliExit {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.source()
    }
}

/// The exit code `err` asks for: the first [`CliExit`] in its chain, else 1
/// (failed).
pub fn exit_code_of(err: &anyhow::Error) -> i32 {
    find(err).map_or(EXIT_FAILED, CliExit::code)
}

/// The first [`CliExit`] in `err`'s chain.
pub(crate) fn find(err: &anyhow::Error) -> Option<&CliExit> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<CliExit>())
}

/// The exit code of the [`CliExit`] in `err`'s chain, if any.
pub(crate) fn cli_exit_in(err: &anyhow::Error) -> Option<i32> {
    find(err).map(CliExit::code)
}

/// A plan-run error: exit code 75 when a node was not admitted by the host.
pub(crate) fn plan_exit(err: anyhow::Error) -> anyhow::Error {
    let not_admitted = err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<crate::framework::PlanError>(),
            Some(crate::framework::PlanError::NotAdmitted { .. })
        )
    });
    if not_admitted && cli_exit_in(&err).is_none() {
        CliExit::wrap(EXIT_NOT_ADMITTED, err)
    } else {
        err
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_errors_exit_1_and_wrapped_ones_their_code() {
        assert_eq!(exit_code_of(&anyhow::anyhow!("boom")), 1);
        let wrapped = CliExit::wrap(75, anyhow::anyhow!("held"));
        assert_eq!(exit_code_of(&wrapped), 75);
        assert_eq!(wrapped.to_string(), "held", "the message is unchanged");
        let deeper = wrapped.context("plan run");
        assert_eq!(exit_code_of(&deeper), 75, "found anywhere in the chain");
        assert_eq!(exit_code_of(&CliExit::new(2, "bad flag")), 2);
    }

    #[test]
    fn not_admitted_plan_errors_exit_75() {
        let held = anyhow::Error::from(crate::framework::PlanError::NotAdmitted {
            node_idx: 1,
            stage: "s".into(),
            waited: std::time::Duration::from_secs(0),
            holds: Vec::new(),
        })
        .context("execute plan");
        assert_eq!(exit_code_of(&plan_exit(held)), EXIT_NOT_ADMITTED);
        let other = plan_exit(anyhow::anyhow!("stage failed"));
        assert_eq!(exit_code_of(&other), 1);
    }

    #[test]
    fn the_table_is_the_constants_once_each() {
        let codes: Vec<i32> = EXIT_TABLE.iter().map(|(c, _)| *c).collect();
        assert_eq!(codes, [0, 1, 2, 3, 75, 77, 127, 130]);
        assert_eq!(
            [
                EXIT_OK,
                EXIT_FAILED,
                EXIT_USAGE,
                EXIT_NOT_COMPARABLE,
                EXIT_NOT_ADMITTED,
                EXIT_NOT_OPEN,
                EXIT_NOT_INSTALLED,
                EXIT_INTERRUPTED
            ],
            codes.as_slice()
        );
        let help = exit_table_help();
        for (code, meaning) in EXIT_TABLE {
            assert!(help.contains(&format!("{code:<4} {meaning}")), "{help}");
        }
    }

    /// Published error codes, in order. Append a new code here and to
    /// [`ErrorCode::ALL`]; never edit or remove a line.
    const PUBLISHED: &[&str] = &[
        "failed",
        "usage",
        "not_comparable",
        "not_admitted",
        "not_installed",
        "interrupted",
        "moved",
        "json_unsupported",
        "not_open",
    ];

    #[test]
    fn error_codes_are_append_only_and_exit_by_the_table() {
        let names: Vec<&str> = ErrorCode::ALL.iter().map(|c| c.as_str()).collect();
        assert!(
            names.starts_with(PUBLISHED),
            "a published error code was renamed, removed or reordered: {names:?}"
        );
        assert_eq!(
            names.len(),
            PUBLISHED.len(),
            "add the new code to PUBLISHED"
        );
        let table: Vec<i32> = EXIT_TABLE.iter().map(|(c, _)| *c).collect();
        for code in ErrorCode::ALL {
            assert!(table.contains(&code.exit_code()), "{code:?}");
        }
        for (exit, _) in EXIT_TABLE.iter().filter(|(c, _)| *c != EXIT_OK) {
            assert_eq!(ErrorCode::for_exit(*exit).exit_code(), *exit);
        }
        let coded = CliExit::coded(ErrorCode::Moved, "old", Some("blut x".into()), None);
        assert_eq!(exit_code_of(&coded), EXIT_USAGE);
        let found = find(&coded).unwrap();
        assert_eq!(found.error_code(), ErrorCode::Moved);
        assert_eq!(found.hint(), Some("blut x"));
        assert_eq!(
            find(&CliExit::new(3, "x")).unwrap().error_code(),
            ErrorCode::NotComparable
        );
        assert!(find(&CliExit::silent(1)).unwrap().is_silent());
    }

    /// Scattered exit codes in `text`: a number handed to `CliExit` or
    /// `process::exit`, or an `EXIT_*` constant of its own.
    fn scattered(text: &str) -> Vec<String> {
        let mut found = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap_or("");
            let digit_after = |pat: &str| {
                code.match_indices(pat).any(|(i, _)| {
                    code[i + pat.len()..]
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_digit())
                })
            };
            let bad = digit_after("CliExit::new(")
                || digit_after("CliExit::wrap(")
                || digit_after("CliExit::silent(")
                || code.match_indices("process::exit(").any(|(i, _)| {
                    code[i + 14..]
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_digit() && c != '0')
                })
                || (code.contains("const EXIT_") && code.contains(": i32"));
            if bad {
                found.push(format!("{}: {}", n + 1, line.trim()));
            }
        }
        found
    }

    #[test]
    fn the_scan_finds_a_planted_scattered_code() {
        assert_eq!(scattered("Err(CliExit::new(1, \"x\"))").len(), 1);
        assert_eq!(scattered("std::process::exit(1);").len(), 1);
        assert_eq!(scattered("const EXIT_X: i32 = 3;").len(), 1);
        assert_eq!(scattered("CliExit::wrap( 130, e)").len(), 1);
        assert!(scattered("CliExit::new(EXIT_USAGE, m); std::process::exit(code)").is_empty());
    }

    /// Every exit code in the engine comes from this file's table.
    #[test]
    fn no_exit_code_is_named_outside_the_table() {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let this = src.join("cli").join("exit.rs");
        let mut files = Vec::new();
        walk(&src, &mut files);
        assert!(files.len() > 50, "the walk found the sources");
        let mut problems = Vec::new();
        for file in files.iter().filter(|f| **f != this) {
            let text = std::fs::read_to_string(file).unwrap();
            for hit in scattered(&text) {
                problems.push(format!("{}:{hit}", file.display()));
            }
        }
        assert!(
            problems.is_empty(),
            "use the constants of src/cli/exit.rs:\n{}",
            problems.join("\n")
        );
    }
}
