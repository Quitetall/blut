// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue tick`: one presence tick now (read presence, freeze or thaw
//! the `--freezable` nodes). Written by package S2c-tick-freeze.

/// Arguments of `blut queue tick`.
#[allow(dead_code)] // read by S2c-tick-freeze
#[derive(clap::Args, Debug)]
pub(crate) struct TickArgs {
    /// Say what the tick would do, and do nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(_reg: &crate::framework::Registry, _args: TickArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S2c-tick-freeze)")
}
