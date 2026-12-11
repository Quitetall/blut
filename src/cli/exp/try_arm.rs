// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp try`: a script from file to verdict in one command. Written by
//! package CF-examples.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp try`.
#[derive(clap::Args, Debug)]
pub(crate) struct TryArgs {}

pub(crate) async fn run(_reg: &Registry, _args: TryArgs) -> Result<()> {
    bail!("not implemented (CF-examples)")
}
