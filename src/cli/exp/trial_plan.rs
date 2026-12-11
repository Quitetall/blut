// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp trial plan`: prints the plans of a trial. Written by package
//! EX-trial.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp trial plan`.
#[derive(clap::Args, Debug)]
pub(crate) struct TrialPlanArgs {}

pub(crate) async fn run(_reg: &Registry, _args: TrialPlanArgs) -> Result<()> {
    bail!("not implemented (EX-trial)")
}
