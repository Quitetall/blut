// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp link`: records where a tracker mirrors a run. `blut-track` calls
//! it. Written by package EX-sinks-core.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp link`.
#[derive(clap::Args, Debug)]
pub(crate) struct LinkArgs {}

pub(crate) async fn run(_reg: &Registry, _args: LinkArgs) -> Result<()> {
    bail!("not implemented (EX-sinks-core)")
}
