// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp init`. Written by package EX-spec.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp init`.
#[derive(clap::Args, Debug)]
pub(crate) struct InitArgs {}

pub(crate) async fn run(_reg: &Registry, _args: InitArgs) -> Result<()> {
    bail!("not implemented (EX-spec)")
}
