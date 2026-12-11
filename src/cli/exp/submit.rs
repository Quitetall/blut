// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp submit`, and what can be done with queued trials. Written by
//! package EX-submit.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp submit`.
#[derive(clap::Args, Debug)]
pub(crate) struct SubmitArgs {}

pub(crate) async fn run_submit(_reg: &Registry, _args: SubmitArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp approve`.
#[derive(clap::Args, Debug)]
pub(crate) struct ApproveArgs {}

pub(crate) async fn run_approve(_reg: &Registry, _args: ApproveArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp cancel`.
#[derive(clap::Args, Debug)]
pub(crate) struct CancelArgs {}

pub(crate) async fn run_cancel(_reg: &Registry, _args: CancelArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp pause`.
#[derive(clap::Args, Debug)]
pub(crate) struct PauseArgs {}

pub(crate) async fn run_pause(_reg: &Registry, _args: PauseArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp unpause`.
#[derive(clap::Args, Debug)]
pub(crate) struct UnpauseArgs {}

pub(crate) async fn run_unpause(_reg: &Registry, _args: UnpauseArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp resume`.
#[derive(clap::Args, Debug)]
pub(crate) struct ResumeArgs {}

pub(crate) async fn run_resume(_reg: &Registry, _args: ResumeArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}
