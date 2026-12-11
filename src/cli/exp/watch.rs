// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp watch`: one line per live trial until a verdict lands. Written by
//! package SA-diagnose.

use anyhow::{Result, bail};

use crate::framework::Registry;

/// Arguments of `exp watch`.
#[derive(clap::Args, Debug)]
pub(crate) struct WatchArgs {}

pub(crate) async fn run(_reg: &Registry, _args: WatchArgs) -> Result<()> {
    bail!("not implemented (SA-diagnose)")
}

/// Watch `arms` of `exp`, or all of them when it is empty, until each has a
/// verdict. It only reads, so stopping it stops no trial.
#[allow(dead_code)] // read by EX-submit
pub(crate) async fn follow(_reg: &Registry, _exp: &str, _arms: &[String]) -> Result<()> {
    Ok(())
}
