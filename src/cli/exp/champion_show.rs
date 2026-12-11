// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp champion show`. Written by package EX-champion-ops.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp champion show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {}

pub(crate) async fn run(_reg: &Registry, _args: ShowArgs) -> Result<()> {
    bail!("not implemented (EX-champion-ops)")
}
