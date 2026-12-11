// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp champion set`, `rescore` and `replicate`. Written by package
//! EX-submit.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp champion set`.
#[derive(clap::Args, Debug)]
pub(crate) struct SetArgs {}

pub(crate) async fn run_set(_reg: &Registry, _args: SetArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp champion rescore`.
#[derive(clap::Args, Debug)]
pub(crate) struct RescoreArgs {}

pub(crate) async fn run_rescore(_reg: &Registry, _args: RescoreArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}

/// Arguments of `exp champion replicate`.
#[derive(clap::Args, Debug)]
pub(crate) struct ReplicateArgs {}

pub(crate) async fn run_replicate(_reg: &Registry, _args: ReplicateArgs) -> Result<()> {
    bail!("not implemented (EX-submit)")
}
