// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut run`: run a host command, or a command DAG file, as a plan
//! (general runner, #137).
//!
//! - `blut run FILE.toml [--dry-run]` lowers the file
//!   ([`dag_file::lower_file`]) and launches it as `plan run` launches a
//!   PlanSpec: through the same typecheck, the same launcher, with
//!   `planspec.json` and `launch.json` in the job directory. A failed node
//!   stops only the nodes that depend on it unless `--fail-fast` is given.
//! - `blut run -- PROGRAM [ARGS...]` runs one command node in the current
//!   directory, fail-fast, and exits with the command's own exit code when it
//!   fails.
//!
//! Exit codes: 0 ok; 1 a node failed (the single-command form: the command's
//! code); 2 a usage or spec error; 75 a node not admitted within `--wait`;
//! 130 cancelled.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};

use super::exit::{self, CliExit, EXIT_USAGE};
use super::launch_options::{LaunchFlags, LaunchOptions};
use crate::commands::dag_file;
use crate::commands::spec::CommandSpec;
use crate::commands::stage::{CommandStage, command_exit_code};
use crate::framework::PlanError;
use crate::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use crate::framework::stage::Stage;
use crate::jobs::JobState;

/// Exit code of a run stopped by `blut cancel` or Ctrl-C.
pub(crate) const EXIT_CANCELLED: i32 = 130;

/// The node id of the single-command form's one node.
const SINGLE_NODE_ID: &str = "run";

/// Arguments of `blut run`.
#[derive(clap::Args, Debug)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub launch: LaunchFlags,
    /// Print the PlanSpec instead of running it.
    #[arg(long)]
    pub dry_run: bool,
    /// A command DAG file (TOML) to run.
    #[arg(value_name = "FILE")]
    pub file: Option<PathBuf>,
    /// The command to run, given after `--`.
    #[arg(last = true, value_name = "COMMAND")]
    pub command: Vec<String>,
}

/// Run `blut run`.
pub(crate) async fn run(reg: &crate::framework::Registry, args: RunArgs) -> Result<()> {
    let RunArgs {
        launch: mut flags,
        dry_run,
        file,
        command,
    } = args;
    let single = match (&file, command.is_empty()) {
        (Some(_), false) => {
            return Err(CliExit::new(
                EXIT_USAGE,
                "give a DAG file or a command after `--`, not both",
            ));
        }
        (None, true) => {
            return Err(CliExit::new(
                EXIT_USAGE,
                "nothing to run: give a command DAG file (`blut run FILE.toml`) or a command \
                 (`blut run -- PROGRAM [ARGS...]`)",
            ));
        }
        (Some(_), true) => false,
        (None, false) => true,
    };
    let mut spec = match &file {
        Some(path) => dag_file::lower_file(path),
        None => single_command_plan(command),
    }
    .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;

    // A DAG file keeps going past a failed node unless --fail-fast; the
    // single-command form has one node, so nothing could keep going.
    if single {
        flags.keep_going = false;
        flags.fail_fast = true;
    } else if !flags.fail_fast {
        flags.keep_going = true;
    }
    let launch = LaunchOptions::from_flags(&flags).map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    if let Some(needs) = &launch.default_needs {
        dag_file::apply_default_needs(&mut spec, needs)
            .map_err(|e| CliExit::wrap(EXIT_USAGE, e))?;
    }

    // The gate `plan check`, `plan publish` and `plan run` use: what runs is
    // what typechecked.
    let text = serde_json::to_string(&spec).context("encode the PlanSpec")?;
    let accepted = super::plan_check::check(reg, &text).map_err(|e| CliExit::new(EXIT_USAGE, e))?;
    if dry_run {
        println!("{}", serde_json::to_string_pretty(&accepted.spec)?);
        return Ok(());
    }
    let node_ids = node_ids(&accepted.spec);
    let name = accepted.spec.name.clone();
    let launch = launch.with_resume_spec(accepted.spec.clone()).resolve()?;
    let result = super::recipe::launch_compiled_plan(
        reg,
        &name,
        accepted.plan,
        None,
        None,
        false,
        crate::config::launcher::LaunchTarget::Local,
        None,
        false,
        false,
        crate::tenant::Tenant::default(),
        None,
        launch,
    )
    .await;
    match result {
        Ok(job_id) => {
            println!("done {job_id}");
            Ok(())
        }
        Err(err) => {
            report_failed_nodes(&err, &node_ids);
            Err(run_exit(err, single))
        }
    }
}

/// The one-node plan of `blut run -- PROGRAM [ARGS...]`, run in the current
/// directory and named after the program.
fn single_command_plan(command: Vec<String>) -> Result<PlanSpec> {
    let cwd = std::env::current_dir().context("resolve the current directory")?;
    let name = command
        .first()
        .and_then(|program| Path::new(program).file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| SINGLE_NODE_ID.to_string());
    let spec = CommandSpec::from_argv(SINGLE_NODE_ID, command, cwd);
    spec.validate().map_err(|e| anyhow!("{e}"))?;
    Ok(PlanSpec {
        name,
        nodes: vec![SpecNode::new(
            CommandStage::NAME,
            serde_json::to_value(&spec).context("encode the command")?,
        )],
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    })
}

/// Each node's id, by plan index.
fn node_ids(spec: &PlanSpec) -> Vec<String> {
    spec.nodes
        .iter()
        .map(|node| {
            node.args
                .get("node_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?")
                .to_string()
        })
        .collect()
}

/// Name the failed nodes by id on stderr. A command DAG's plan index is the
/// node's executor index (see `dag_file`), so the ids line up.
fn report_failed_nodes(err: &anyhow::Error, node_ids: &[String]) {
    let id = |idx: usize| node_ids.get(idx).map_or("?", String::as_str);
    for cause in err.chain() {
        match cause.downcast_ref::<PlanError>() {
            Some(PlanError::NodesFailed { failed, not_run }) => {
                for (idx, _) in failed {
                    eprintln!("failed  node {idx} ({})", id(*idx));
                }
                if *not_run > 0 {
                    eprintln!("not run {not_run} node(s) that depend on a failed one");
                }
                return;
            }
            Some(PlanError::StageFailed { idx, .. }) => {
                eprintln!("failed  node {idx} ({})", id(*idx as usize));
                return;
            }
            _ => {}
        }
    }
}

/// The exit code of a failed `blut run` (see the module docs).
fn run_exit(err: anyhow::Error, single: bool) -> anyhow::Error {
    let err = exit::plan_exit(err);
    if exit::cli_exit_in(&err).is_some() {
        return err;
    }
    if cancelled(&err) {
        return CliExit::wrap(EXIT_CANCELLED, err);
    }
    if single
        && let Some(code) = command_exit_code(&err)
        && code > 0
    {
        return CliExit::wrap(code, err);
    }
    err
}

/// Whether `err` is a cancelled plan: the predicate that records the job as
/// cancelled.
fn cancelled(err: &anyhow::Error) -> bool {
    err.chain()
        .filter_map(|cause| cause.downcast_ref::<PlanError>())
        .any(|error| super::recipe::terminal_for_error(error).0 == JobState::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::StageError;

    fn stage_failed(source: StageError) -> anyhow::Error {
        anyhow::Error::from(PlanError::StageFailed {
            idx: 0,
            stage: "command".into(),
            source,
        })
        .context("plan execution failed")
    }

    #[test]
    fn exit_codes_follow_the_failure() {
        let exited = || {
            stage_failed(StageError::Backend(anyhow::Error::new(
                crate::commands::stage::CommandExited::new(7),
            )))
        };
        assert_eq!(exit::exit_code_of(&run_exit(exited(), true)), 7);
        assert_eq!(
            exit::exit_code_of(&run_exit(exited(), false)),
            1,
            "a DAG file exits 1 for a failed node"
        );
        let nodes_failed = anyhow::Error::from(PlanError::NodesFailed {
            failed: vec![(1, "command".into())],
            not_run: 2,
        });
        assert_eq!(exit::exit_code_of(&run_exit(nodes_failed, false)), 1);
        assert_eq!(
            exit::exit_code_of(&run_exit(stage_failed(StageError::Cancelled), true)),
            EXIT_CANCELLED
        );
        let cancelled = anyhow::Error::from(PlanError::Cancelled);
        assert_eq!(
            exit::exit_code_of(&run_exit(cancelled, false)),
            EXIT_CANCELLED
        );
        let held = anyhow::Error::from(PlanError::NotAdmitted {
            node_idx: 0,
            stage: "command".into(),
            waited: std::time::Duration::ZERO,
            holds: Vec::new(),
        });
        assert_eq!(exit::exit_code_of(&run_exit(held, true)), 75);
    }

    #[test]
    fn the_single_command_plan_runs_in_the_current_directory() {
        let spec = single_command_plan(vec!["/usr/bin/env".into(), "true".into()]).unwrap();
        assert_eq!(spec.name, "env");
        assert_eq!(spec.nodes.len(), 1);
        assert_eq!(spec.nodes[0].stage, "command");
        let command: CommandSpec = serde_json::from_value(spec.nodes[0].args.clone()).unwrap();
        assert_eq!(command.cwd, std::env::current_dir().unwrap());
        assert_eq!(command.node_id, SINGLE_NODE_ID);
        assert!(single_command_plan(vec![String::new()]).is_err());
    }
}
