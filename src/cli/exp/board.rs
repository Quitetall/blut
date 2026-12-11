// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp board`, `list` and `curves`. Written by package EX-view.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp board`.
#[derive(clap::Args, Debug)]
pub(crate) struct BoardArgs {}

pub(crate) async fn run_board(_reg: &Registry, _args: BoardArgs) -> Result<()> {
    bail!("not implemented (EX-view)")
}

/// Arguments of `exp list`.
#[derive(clap::Args, Debug)]
pub(crate) struct ListArgs {}

pub(crate) async fn run_list(_reg: &Registry, _args: ListArgs) -> Result<()> {
    bail!("not implemented (EX-view)")
}

/// Arguments of `exp curves`.
#[derive(clap::Args, Debug)]
pub(crate) struct CurvesArgs {}

pub(crate) async fn run_curves(_reg: &Registry, _args: CurvesArgs) -> Result<()> {
    bail!("not implemented (EX-view)")
}
