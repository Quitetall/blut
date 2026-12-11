// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The verbs that use or move a model alias. Written by package
//! EX-champion-ops.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp use`.
#[derive(clap::Args, Debug)]
pub(crate) struct UseArgs {}

pub(crate) async fn run_use(_reg: &Registry, _args: UseArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}

/// Arguments of `exp promote`.
#[derive(clap::Args, Debug)]
pub(crate) struct PromoteArgs {}

pub(crate) async fn run_promote(_reg: &Registry, _args: PromoteArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}

/// Arguments of `exp reject`.
#[derive(clap::Args, Debug)]
pub(crate) struct RejectArgs {}

pub(crate) async fn run_reject(_reg: &Registry, _args: RejectArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}

/// Arguments of `exp rollback`.
#[derive(clap::Args, Debug)]
pub(crate) struct RollbackArgs {}

pub(crate) async fn run_rollback(_reg: &Registry, _args: RollbackArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}

/// Arguments of `exp reconcile`.
#[derive(clap::Args, Debug)]
pub(crate) struct ReconcileArgs {}

pub(crate) async fn run_reconcile(_reg: &Registry, _args: ReconcileArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}

/// Arguments of `exp card`.
#[derive(clap::Args, Debug)]
pub(crate) struct CardArgs {}

pub(crate) async fn run_card(_reg: &Registry, _args: CardArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}
