// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! POL-json: the read and run commands take `--json`, and what they print is
//! the one envelope (API.md, "The `--json` envelope").

use clap::{CommandFactory, Parser};

use super::Cli;
use super::json_out::{Envelope, LaunchEnded, RunResult};
use crate::jobs::JobState;

/// The read commands that print the envelope with `--json`.
const READ_COMMANDS: &[&str] = &[
    "jobs",
    "recipe show",
    "recipe partition list",
    "schedule list",
    "dataset ingest list",
    "plan history",
    "plan inspect",
    "cache show",
    "schedule policy show",
    "cookbook show",
    "study report",
];

/// The commands that run a job and, with `--json`, print its run result.
const RUN_COMMANDS: &[&str] = &[
    "run",
    "recipe run",
    "recipe declare",
    "plan run",
    "cookbook run",
];

fn find<'a>(cli: &'a clap::Command, path: &str) -> &'a clap::Command {
    path.split(' ').fold(cli, |cmd, name| {
        cmd.find_subcommand(name)
            .unwrap_or_else(|| panic!("no command `blut {path}` (at {name})"))
    })
}

#[test]
fn read_and_run_commands_take_a_visible_json_flag() {
    let mut cli = Cli::command();
    cli.build();
    for path in READ_COMMANDS.iter().chain(RUN_COMMANDS) {
        let cmd = find(&cli, path);
        let json = cmd
            .get_arguments()
            .find(|a| a.get_long() == Some("json"))
            .unwrap_or_else(|| panic!("`blut {path}` has no --json"));
        assert!(!json.is_hide_set(), "`blut {path} --json` is hidden");
    }
}

#[test]
fn jobs_takes_an_id() {
    let cli = Cli::try_parse_from(["blut", "jobs", "--id", "2026", "--json"]).expect("parse");
    match cli.command {
        Some(super::Command::Jobs { id, json }) => {
            assert_eq!(id.as_deref(), Some("2026"));
            assert!(json);
        }
        other => panic!("expected jobs, got {other:?}"),
    }
}

#[test]
fn json_is_refused_where_no_one_job_runs() {
    // `recipe declare` without --run only renders the plan.
    assert!(Cli::try_parse_from(["blut", "recipe", "declare", "p.json", "--json"]).is_err());
    assert!(
        Cli::try_parse_from(["blut", "recipe", "declare", "p.json", "--run", "--json"]).is_ok()
    );
    // A dry run of `blut run` prints the PlanSpec.
    assert!(Cli::try_parse_from(["blut", "run", "--json", "--dry-run", "--", "true"]).is_err());
    assert!(Cli::try_parse_from(["blut", "cookbook", "show", "c.n", "--shell", "--json"]).is_err());
}

#[test]
fn the_envelope_puts_the_schema_first_and_keeps_the_payload_flat() {
    #[derive(serde::Serialize)]
    struct Body {
        b: u32,
        a: u32,
    }
    let text = serde_json::to_string(&Envelope::new("blut.x/v1", Body { b: 2, a: 1 })).unwrap();
    assert_eq!(text, r#"{"schema":"blut.x/v1","b":2,"a":1}"#);
}

#[test]
fn a_run_result_names_the_job_and_how_it_ended() {
    let done = RunResult::of(&Ok(Some("20261219-000000-000000001".into())));
    assert_eq!(
        done.line().unwrap(),
        r#"{"schema":"blut.run-result/v1","job_id":"20261219-000000-000000001","state":"done"}"#
    );

    // The job is found through the exit-code wrapper `plan run` adds.
    let ended = anyhow::Error::new(LaunchEnded {
        job_id: "j1".into(),
        state: JobState::Cancelled,
        source: crate::framework::PlanError::Cancelled,
    });
    assert_eq!(format!("{ended}"), "plan execution failed");
    let wrapped = super::exit::CliExit::wrap(super::exit::EXIT_INTERRUPTED, ended);
    let cancelled = RunResult::of(&Err(wrapped));
    assert_eq!(cancelled.job_id.as_deref(), Some("j1"));
    assert_eq!(cancelled.state, "cancelled");
    assert!(
        cancelled
            .error
            .as_deref()
            .is_some_and(|e| e.starts_with("plan execution failed")),
        "{cancelled:?}"
    );

    // Refused before a job existed.
    let refused = RunResult::of(&Err(anyhow::anyhow!("admission refused")));
    assert_eq!(
        refused.line().unwrap(),
        r#"{"schema":"blut.run-result/v1","state":"not_started","error":"admission refused"}"#
    );
}

#[test]
fn a_job_row_has_no_training_fields_when_the_job_reports_none() {
    let summary = crate::jobs::JobSummary {
        id: "j-shell".into(),
        state: JobState::Done,
        pid: None,
        output_name: None,
        last_loss: None,
        last_step: None,
        final_loss: None,
    };
    let row = serde_json::to_value(super::runs::JobRow::with(&summary, None, None)).unwrap();
    let mut keys: Vec<&str> = row
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, ["id", "state"], "{row}");

    let trained = crate::jobs::JobSummary {
        last_loss: Some(0.5),
        last_step: Some(10),
        final_loss: Some(0.25),
        ..summary
    };
    let row = serde_json::to_value(super::runs::JobRow::with(
        &trained,
        Some(42),
        Some("train".into()),
    ))
    .unwrap();
    assert_eq!(row["final_loss"], 0.25);
    assert_eq!(row["last_step"], 10);
    assert_eq!((&row["pid"], &row["recipe"]), (&42.into(), &"train".into()));
}
