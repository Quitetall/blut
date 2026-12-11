// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host presence show | set | clear`. Written by package
//! S2b-presence-state.

/// `blut host presence` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum PresenceCommand {
    /// Presence now, and why.
    Show(ShowArgs),
    /// Override presence for a while.
    Set(SetArgs),
    /// Drop the override.
    Clear,
}

/// Arguments of `blut host presence show`.
#[allow(dead_code)] // read by S2b-presence-state
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// Show each reading and rule behind the state.
    #[arg(long)]
    explain: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    /// Read the readings from this JSON file instead of the host.
    #[arg(long, value_name = "FILE")]
    readings: Option<std::path::PathBuf>,
}

/// Arguments of `blut host presence set`.
#[allow(dead_code)] // read by S2b-presence-state
#[derive(clap::Args, Debug)]
pub(crate) struct SetArgs {
    /// `present` or `away`.
    #[arg(value_parser = ["present", "away"])]
    state: String,
    /// For how long (the override always ends).
    #[arg(long = "for", value_name = "DURATION")]
    for_: String,
    /// Why, for the record.
    #[arg(long)]
    reason: Option<String>,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _cmd: PresenceCommand,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S2b-presence-state)")
}
