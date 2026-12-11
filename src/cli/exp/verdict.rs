// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp verdict` and `score`. Written by package EX-score.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp verdict`.
#[derive(clap::Args, Debug)]
pub(crate) struct VerdictArgs {}

pub(crate) async fn run_verdict(_reg: &Registry, _args: VerdictArgs) -> Result<()> {
    bail!("not implemented (EX-score)")
}

/// Arguments of `exp score`.
#[derive(clap::Args, Debug)]
pub(crate) struct ScoreArgs {}

pub(crate) async fn run_score(_reg: &Registry, _args: ScoreArgs) -> Result<()> {
    bail!("not implemented (EX-score)")
}
