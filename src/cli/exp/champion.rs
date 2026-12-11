// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp champion …`. The verbs only: [`super::champion_set`] and
//! [`super::champion_show`] do the work.

use anyhow::Result;

use super::{champion_set, champion_show};
use crate::framework::Registry;

/// The verbs of `exp champion`.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ChampionCommand {
    /// Set the first champion.
    Set(champion_set::SetArgs),
    /// Score the champion on the suite as it is now.
    Rescore(champion_set::RescoreArgs),
    /// Train more seeds of the champion's config.
    Replicate(champion_set::ReplicateArgs),
    /// Show the champion and its history.
    Show(champion_show::ShowArgs),
}

pub(crate) async fn run(reg: &Registry, cmd: ChampionCommand) -> Result<()> {
    match cmd {
        ChampionCommand::Set(args) => champion_set::run_set(reg, args).await,
        ChampionCommand::Rescore(args) => champion_set::run_rescore(reg, args).await,
        ChampionCommand::Replicate(args) => champion_set::run_replicate(reg, args).await,
        ChampionCommand::Show(args) => champion_show::run(reg, args).await,
    }
}
