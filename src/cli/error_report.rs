// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! How an error is printed (docs/CLI_STANDARD.md, "Errors"):
//!
//! ```text
//! blut: error: <what>
//!   caused by: <why>
//! hint: <the command to run next>
//! ```
//!
//! on stderr, and under `--json` also one `blut.error/v1` object on stdout:
//! `{"schema":"blut.error/v1","code","message","hint"?,"remedy"?:{"argv"}}`,
//! unless the command already printed its own JSON object there (a run's
//! `blut.run-result/v1` carries its error itself).

use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;

use super::exit::{self, CliExit, ErrorCode};

/// The schema of the error object.
pub(crate) const ERROR_SCHEMA: &str = "blut.error/v1";

static JSON_ARGV: AtomicBool = AtomicBool::new(false);
static STDOUT_JSON: AtomicBool = AtomicBool::new(false);

/// Record whether `--json` was in the arguments, for an error raised before
/// they parse.
pub(crate) fn set_json_argv(json: bool) {
    JSON_ARGV.store(json, Ordering::Relaxed);
}

/// Whether `--json` was in the arguments.
pub(crate) fn json_argv() -> bool {
    JSON_ARGV.load(Ordering::Relaxed)
}

/// Note that the command printed its JSON object on stdout, so an error
/// after it adds no second object.
pub(crate) fn note_stdout_json() {
    STDOUT_JSON.store(true, Ordering::Relaxed);
}

/// What to print for an error.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Report {
    /// The `blut.error/v1` line, under `--json`.
    pub(crate) stdout: Option<String>,
    /// The text for stderr, ending in a newline.
    pub(crate) stderr: Option<String>,
}

/// The `blut.error/v1` object.
#[derive(Serialize, Debug)]
struct ErrorObject<'a> {
    schema: &'static str,
    code: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    remedy: Option<Remedy<'a>>,
}

#[derive(Serialize, Debug)]
struct Remedy<'a> {
    argv: &'a [String],
}

/// The report for `err`, with `json` from `--json`.
pub(crate) fn render(err: &anyhow::Error, json: bool) -> Report {
    render_with(err, json, STDOUT_JSON.load(Ordering::Relaxed))
}

fn render_with(err: &anyhow::Error, json: bool, stdout_used: bool) -> Report {
    let found = exit::find(err);
    if found.is_some_and(CliExit::is_silent) {
        return Report {
            stdout: None,
            stderr: None,
        };
    }
    // Each message in the chain as its first line and the lines after it,
    // without repeats.
    let mut messages: Vec<(String, Vec<String>)> = Vec::new();
    for cause in err.chain() {
        let text = cause.to_string();
        let mut lines = text.lines();
        let first = lines.next().unwrap_or("").trim().to_string();
        if first.is_empty() || messages.last().is_some_and(|(f, _)| *f == first) {
            continue;
        }
        let mut rest: Vec<String> = lines.map(str::to_string).collect();
        while rest.last().is_some_and(|l| l.trim().is_empty()) {
            rest.pop();
        }
        messages.push((first, rest));
    }
    if messages.is_empty() {
        messages.push(("failed".to_string(), Vec::new()));
    }
    // For JSON, each message is its first line and the lines that directly
    // continue it (a list of missing arguments), not what follows a blank
    // line (a tip, a usage line).
    let lines: Vec<String> = messages
        .iter()
        .map(|(first, rest)| {
            let mut line = first.clone();
            for more in rest.iter().take_while(|l| !l.trim().is_empty()) {
                line.push(' ');
                line.push_str(more.trim());
            }
            line
        })
        .collect();
    let code = found.map_or(ErrorCode::Failed, CliExit::error_code);
    let hint = found.and_then(CliExit::hint);
    let mut text = String::new();
    for (i, (first, rest)) in messages.iter().enumerate() {
        if i == 0 {
            text.push_str(&format!("blut: error: {first}\n"));
        } else {
            text.push_str(&format!("  caused by: {first}\n"));
        }
        for line in rest {
            text.push_str(&format!("{line}\n"));
        }
    }
    if let Some(hint) = hint {
        text.push_str(&format!("hint: {hint}\n"));
    }
    let stdout = (json && !stdout_used).then(|| {
        let object = ErrorObject {
            schema: ERROR_SCHEMA,
            code: code.as_str(),
            message: lines.join(": "),
            hint,
            remedy: found.and_then(CliExit::remedy).map(|argv| Remedy { argv }),
        };
        serde_json::to_string(&object).unwrap_or_else(|_| {
            format!(
                r#"{{"schema":"{ERROR_SCHEMA}","code":"{}","message":"?"}}"#,
                code.as_str()
            )
        })
    });
    Report {
        stdout,
        stderr: Some(text),
    }
}

/// A clap parse error as a usage error: clap's first line is the message,
/// what follows it stays in the message for stderr (without clap's own "For
/// more information" line), and `blut <command> --help` is the hint.
pub(crate) fn usage(error: &clap::Error) -> anyhow::Error {
    let rendered = error.render().to_string();
    let mut hint = None;
    let mut kept: Vec<&str> = Vec::new();
    for (i, line) in rendered.lines().enumerate() {
        if line.starts_with("For more information, try") {
            continue;
        }
        if hint.is_none()
            && let Some(usage) = line.trim().strip_prefix("Usage: ")
        {
            let words: Vec<&str> = usage
                .split_whitespace()
                .take_while(|w| !w.starts_with(['[', '<', '-']))
                .collect();
            if !words.is_empty() {
                hint = Some(format!("{} --help", words.join(" ")));
            }
        }
        kept.push(if i == 0 {
            line.strip_prefix("error: ").unwrap_or(line)
        } else {
            line
        });
    }
    while kept.last().is_some_and(|l| l.trim().is_empty()) {
        kept.pop();
    }
    CliExit::coded(ErrorCode::Usage, kept.join("\n"), hint, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn json(report: &Report) -> serde_json::Value {
        serde_json::from_str(report.stdout.as_deref().expect("a JSON line")).unwrap()
    }

    #[test]
    fn a_plain_error_is_one_error_line_and_its_causes() {
        let err = anyhow::anyhow!("disk full").context("write the ledger");
        let report = render_with(&err, false, false);
        assert_eq!(report.stdout, None);
        assert_eq!(
            report.stderr.unwrap(),
            "blut: error: write the ledger\n  caused by: disk full\n"
        );
        let tip =
            anyhow::anyhow!("no command `jbos`\n\n  tip: a similar command exists: `blut jobs`");
        assert_eq!(
            render_with(&tip, true, false).stderr.unwrap(),
            "blut: error: no command `jbos`\n\n  tip: a similar command exists: `blut jobs`\n"
        );
        assert_eq!(
            json(&render_with(&tip, true, false))["message"],
            "no command `jbos`"
        );
    }

    #[test]
    fn under_json_the_error_object_goes_to_stdout() {
        let err = CliExit::coded(
            ErrorCode::Moved,
            "`blut a` is now `blut b`",
            Some("blut b --help".into()),
            Some(vec!["blut".into(), "b".into()]),
        );
        let report = render_with(&err, true, false);
        let object = json(&report);
        assert_eq!(object["schema"], ERROR_SCHEMA);
        assert_eq!(object["code"], "moved");
        assert_eq!(object["message"], "`blut a` is now `blut b`");
        assert_eq!(object["hint"], "blut b --help");
        assert_eq!(object["remedy"]["argv"], serde_json::json!(["blut", "b"]));
        let text = report.stderr.unwrap();
        assert!(
            text.starts_with("blut: error: `blut a` is now `blut b`\n"),
            "{text}"
        );
        assert!(text.ends_with("hint: blut b --help\n"), "{text}");
        // Optional fields are absent, not null.
        let plain = json(&render_with(&anyhow::anyhow!("x"), true, false));
        assert_eq!(plain["code"], "failed");
        assert!(plain.get("hint").is_none() && plain.get("remedy").is_none());
        let wrapped = CliExit::wrap(exit::EXIT_NOT_ADMITTED, anyhow::anyhow!("held"));
        assert_eq!(
            json(&render_with(&wrapped, true, false))["code"],
            "not_admitted"
        );
    }

    #[test]
    fn no_second_object_after_the_commands_own_and_none_for_a_silent_exit() {
        let report = render_with(&anyhow::anyhow!("x"), true, true);
        assert_eq!(report.stdout, None);
        assert!(report.stderr.is_some());
        let silent = render_with(&CliExit::silent(exit::EXIT_FAILED), true, false);
        assert_eq!(
            silent,
            Report {
                stdout: None,
                stderr: None
            }
        );
    }

    #[test]
    fn a_clap_error_is_a_usage_error_with_a_help_hint() {
        let error = super::super::Cli::command()
            .try_get_matches_from(["blut", "jobs", "--no-such-flag"])
            .unwrap_err();
        let err = usage(&error);
        assert_eq!(super::super::exit_code_of(&err), exit::EXIT_USAGE);
        let object = json(&render_with(&err, true, false));
        assert_eq!(object["code"], "usage");
        assert_eq!(
            object["message"],
            "unexpected argument '--no-such-flag' found"
        );
        assert_eq!(object["hint"], "blut jobs --help");
        let text = render_with(&err, false, false).stderr.unwrap();
        assert!(
            text.starts_with("blut: error: unexpected argument"),
            "{text}"
        );
        assert!(text.contains("Usage: blut jobs"), "{text}");
        assert!(!text.contains("For more information"), "{text}");
        // A missing argument is named in the message, for callers of
        // `run_from` and in the JSON object.
        let error = super::super::Cli::command()
            .try_get_matches_from(["blut", "cancel"])
            .unwrap_err();
        let err = usage(&error);
        assert!(err.to_string().contains("<ID>"), "{err}");
        let object = json(&render_with(&err, true, false));
        assert_eq!(
            object["message"],
            "the following required arguments were not provided: <ID>"
        );
    }
}
