// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp trial run`: the trial driver, started by its systemd unit. Written
//! by package EX-driver.
//!
//! Exit 0 once a terminal outcome is recorded, when another driver holds the
//! trial, and when the trial waits (paused, cancelled, or for an approval).
//! Any error exits non-zero, so systemd starts the unit again.

use anyhow::Result;

use crate::exp::driver::{self, DriveOptions, Driven, HostPreflight};
use crate::framework::Registry;

/// Arguments of `exp trial run`.
#[derive(clap::Args, Debug)]
pub(crate) struct TrialRunArgs {
    /// The experiment.
    pub exp: String,
    /// The trial, `<exp>.<arm>.s<seed>`.
    pub trial: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Drive the trial in this process and start no other trial's driver
    /// when it ends.
    #[arg(long)]
    pub foreground: bool,
}

pub(crate) async fn run(reg: &Registry, args: TrialRunArgs) -> Result<()> {
    let mut opts = DriveOptions::new(&args.exp, &args.trial);
    opts.tenant = args.tenant;
    opts.detached = !args.foreground;
    match driver::drive(reg, &opts, &HostPreflight).await? {
        Driven::Busy => eprintln!("trial {}: another driver runs it", args.trial),
        Driven::Waiting(why) => eprintln!("trial {}: {why}", args.trial),
        Driven::Refused(refusal) => eprintln!("trial {}: refused, {refusal:?}", args.trial),
        Driven::Ended(outcome) => eprintln!("trial {}: {outcome:?}", args.trial),
    }
    Ok(())
}
