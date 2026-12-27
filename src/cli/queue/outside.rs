// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue outside`: the slot wrappers' plumbing (hidden). `wait`,
//! `run` and `end` note one phase of an outside job (`heavy`, `oneoff`,
//! `priority-build`, which keep their own flock slots); `list` prints the
//! outside jobs. Nothing here schedules, pauses or cancels a job
//! (docs/HOST_SCHEDULING.md, "Outside jobs"). A local view and local
//! writes only: no export reads these records.

use std::path::PathBuf;

use anyhow::anyhow;

use crate::queue::outside::{self, Note, Phase};
use crate::queue::render;

/// `blut queue outside` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum OutsideCommand {
    /// Note that a wrapper waits for a slot.
    Wait(NoteArgs),
    /// Note that a wrapper holds a slot and its command runs.
    Run(NoteArgs),
    /// Note that a wrapper's job has ended.
    End(NoteArgs),
    /// List the outside jobs.
    List(ListArgs),
}

/// What a wrapper notes.
#[derive(clap::Args, Debug)]
pub(crate) struct NoteArgs {
    /// The wrapper's id of the job, the same on every phase.
    #[arg(long)]
    pub id: String,
    /// The wrapper's pool (`4tb`, `wd`, `oneoff`).
    #[arg(long, default_value = "")]
    pub pool: String,
    /// The wrapper's process id (it lives as long as the job).
    #[arg(long)]
    pub pid: u32,
    /// The folder the command runs in (wait).
    #[arg(long)]
    pub cwd: Option<PathBuf>,
    /// The session the job came from (wait); derived from the folder and
    /// the command when not given.
    #[arg(long)]
    pub session: Option<String>,
    /// The slot it holds (run), e.g. `oneoff-slot1`.
    #[arg(long)]
    pub slot: Option<String>,
    /// The exit code (end).
    #[arg(long = "exit", allow_hyphen_values = true)]
    pub exit_code: Option<i32>,
    /// The command (wait).
    #[arg(last = true)]
    pub command: Vec<String>,
}

/// Arguments of `blut queue outside list`.
#[derive(clap::Args, Debug)]
pub(crate) struct ListArgs {
    /// Print the list as JSON (schema `blut.outside-jobs/v1`).
    #[arg(long)]
    pub json: bool,
}

/// Run one `blut queue outside` subcommand.
pub(crate) fn run(cmd: OutsideCommand) -> anyhow::Result<()> {
    let (phase, args) = match cmd {
        OutsideCommand::Wait(args) => (Phase::Wait, args),
        OutsideCommand::Run(args) => (Phase::Run, args),
        OutsideCommand::End(args) => (Phase::End, args),
        OutsideCommand::List(args) => return list(&args),
    };
    let note = Note {
        id: args.id,
        pool: args.pool,
        pid: args.pid,
        command: args.command,
        cwd: args.cwd,
        session: args.session,
        slot: args.slot,
        exit_code: args.exit_code,
    };
    outside::note(phase, &note).map_err(|e| anyhow!("queue outside: {e}"))
}

fn list(args: &ListArgs) -> anyhow::Result<()> {
    let list = outside::list().map_err(|e| anyhow!("queue outside list: {e}"))?;
    if args.json {
        crate::cli::json_out::emit_tagged(&list)?;
    } else if list.jobs.is_empty() {
        println!("no outside jobs");
    } else {
        print!(
            "{}",
            render::outside_table(&list.jobs, list.generated_unix_ms).trim_start()
        );
    }
    Ok(())
}

/// The outside jobs as `queue status` and `queue view` print them below the
/// queue: empty when there are none, a one-line note when they cannot be
/// read (the queue is still shown).
pub(crate) fn section() -> String {
    match outside::list() {
        Ok(list) => render::outside_table(&list.jobs, list.generated_unix_ms),
        Err(e) => format!("\noutside jobs unreadable: {e}\n"),
    }
}
