// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host setup`: print, apply or undo the user-manager setup of the
//! queue classes. Written by package S1c-host-setup.

/// Arguments of `blut host setup`.
#[allow(dead_code)] // read by S1c-host-setup
#[derive(clap::Args, Debug)]
pub(crate) struct SetupArgs {
    /// Write the changes (default: print the plan).
    #[arg(long, conflicts_with = "undo")]
    apply: bool,
    /// Remove what an earlier `--apply` wrote.
    #[arg(long)]
    undo: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(_reg: &crate::framework::Registry, _args: SetupArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S1c-host-setup)")
}
