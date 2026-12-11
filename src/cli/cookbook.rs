// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cookbook …`: install, list, show, check and run cookbooks. Written by
//! package CF-catalog.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `blut cookbook`.
#[derive(clap::Args, Debug)]
pub(crate) struct CookbookArgs {}

pub(crate) async fn run(_reg: &Registry, _args: CookbookArgs) -> Result<()> {
    bail!("not implemented (CF-catalog)")
}
