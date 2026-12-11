// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp trial run`: the trial driver, started by its systemd unit. Written
//! by package EX-driver.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp trial run`.
#[derive(clap::Args, Debug)]
pub(crate) struct TrialRunArgs {}

pub(crate) async fn run(_reg: &Registry, _args: TrialRunArgs) -> Result<()> {
    bail!("not implemented (EX-driver)")
}
