// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp arm sweep` and `import`: arms from the HPO samplers. Written by
//! package EX-sweep.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp arm sweep`.
#[derive(clap::Args, Debug)]
pub(crate) struct SweepArgs {}

pub(crate) async fn run_sweep(_reg: &Registry, _args: SweepArgs) -> Result<()> {
    bail!("not implemented (EX-sweep)")
}

/// Arguments of `exp arm import`.
#[derive(clap::Args, Debug)]
pub(crate) struct ImportArgs {}

pub(crate) async fn run_import(_reg: &Registry, _args: ImportArgs) -> Result<()> {
    bail!("not implemented (EX-sweep)")
}
