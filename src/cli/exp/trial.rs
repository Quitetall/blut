// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp trial …`, called by a trial's systemd unit and not by people. The
//! verbs only: [`super::trial_plan`] and [`super::trial_run`] do the work.

use anyhow::Result;

use super::{trial_plan, trial_run};
use crate::framework::Registry;

/// The verbs of `exp trial`.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum TrialCommand {
    /// Print the plans of a trial.
    Plan(trial_plan::TrialPlanArgs),
    /// Run a trial to its end.
    Run(trial_run::TrialRunArgs),
}

pub(crate) async fn run(reg: &Registry, cmd: TrialCommand) -> Result<()> {
    match cmd {
        TrialCommand::Plan(args) => trial_plan::run(reg, args).await,
        TrialCommand::Run(args) => trial_run::run(reg, args).await,
    }
}
