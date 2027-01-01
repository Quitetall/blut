// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host` (0.4 scheduling track, docs/HOST_SCHEDULING.md): what this
//! machine offers the queue, its setup for the queue classes, and presence.
//! Each subcommand lives in its own file, owned by the
//! package that implements it; this file only dispatches.

pub(super) mod presence;
pub(super) mod setup;
mod show;

/// `blut host` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum HostCommand {
    /// Show what this host offers the queue: systemd, cgroups, slices, limits.
    Show(show::ShowArgs),
    /// Set up the user's systemd manager for the queue classes.
    Setup(setup::SetupArgs),
    /// Whether the owner is at the machine, and how much BLUT takes.
    #[command(after_help = crate::broker::presence::PRECEDENCE_HELP)]
    Presence {
        #[command(subcommand)]
        cmd: presence::PresenceCommand,
    },
}

/// Run one `blut host` subcommand.
pub(crate) async fn run(reg: &crate::framework::Catalog, cmd: HostCommand) -> anyhow::Result<()> {
    match cmd {
        HostCommand::Show(args) => show::run(reg, args).await,
        HostCommand::Setup(args) => setup::run(reg, args).await,
        HostCommand::Presence { cmd } => presence::run(reg, cmd).await,
    }
}
