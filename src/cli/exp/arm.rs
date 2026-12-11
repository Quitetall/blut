// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp arm …`. The verbs are here; what `sweep` and `import` do is in
//! [`super::arm_sweep`]. Written by package EX-arms.

use anyhow::{Result, bail};

use super::arm_sweep;
use crate::framework::Registry;

/// The verbs of `exp arm`.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ArmCommand {
    /// Make an arm.
    New(NewArgs),
    /// List the arms of an experiment.
    List(ListArgs),
    /// Show one arm.
    Show(ShowArgs),
    /// Show what an arm changes.
    Diff(DiffArgs),
    /// Check an arm before it is submitted.
    Check(CheckArgs),
    /// Close an arm for good.
    Kill(KillArgs),
    /// Set an arm aside.
    Park(ParkArgs),
    /// Open a closed arm again.
    Revive(ReviveArgs),
    /// Make the arm again from the current champion.
    Rebase(RebaseArgs),
    /// Make arms with an HPO sampler.
    Sweep(arm_sweep::SweepArgs),
    /// Make an arm from a trial of an HPO job.
    Import(arm_sweep::ImportArgs),
}

pub(crate) async fn run(reg: &Registry, cmd: ArmCommand) -> Result<()> {
    match cmd {
        ArmCommand::New(args) => run_new(reg, args).await,
        ArmCommand::List(args) => run_list(reg, args).await,
        ArmCommand::Show(args) => run_show(reg, args).await,
        ArmCommand::Diff(args) => run_diff(reg, args).await,
        ArmCommand::Check(args) => run_check(reg, args).await,
        ArmCommand::Kill(args) => run_kill(reg, args).await,
        ArmCommand::Park(args) => run_park(reg, args).await,
        ArmCommand::Revive(args) => run_revive(reg, args).await,
        ArmCommand::Rebase(args) => run_rebase(reg, args).await,
        ArmCommand::Sweep(args) => arm_sweep::run_sweep(reg, args).await,
        ArmCommand::Import(args) => arm_sweep::run_import(reg, args).await,
    }
}

/// Arguments of `exp arm new`.
#[derive(clap::Args, Debug)]
pub(crate) struct NewArgs {}

pub(crate) async fn run_new(_reg: &Registry, _args: NewArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm list`.
#[derive(clap::Args, Debug)]
pub(crate) struct ListArgs {}

pub(crate) async fn run_list(_reg: &Registry, _args: ListArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {}

pub(crate) async fn run_show(_reg: &Registry, _args: ShowArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm diff`.
#[derive(clap::Args, Debug)]
pub(crate) struct DiffArgs {}

pub(crate) async fn run_diff(_reg: &Registry, _args: DiffArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm check`.
#[derive(clap::Args, Debug)]
pub(crate) struct CheckArgs {}

pub(crate) async fn run_check(_reg: &Registry, _args: CheckArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm kill`.
#[derive(clap::Args, Debug)]
pub(crate) struct KillArgs {}

pub(crate) async fn run_kill(_reg: &Registry, _args: KillArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm park`.
#[derive(clap::Args, Debug)]
pub(crate) struct ParkArgs {}

pub(crate) async fn run_park(_reg: &Registry, _args: ParkArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm revive`.
#[derive(clap::Args, Debug)]
pub(crate) struct ReviveArgs {}

pub(crate) async fn run_revive(_reg: &Registry, _args: ReviveArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}

/// Arguments of `exp arm rebase`.
#[derive(clap::Args, Debug)]
pub(crate) struct RebaseArgs {}

pub(crate) async fn run_rebase(_reg: &Registry, _args: RebaseArgs) -> Result<()> {
    bail!("not implemented (EX-arms)")
}
