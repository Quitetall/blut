// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host show`. Written by package S1b-host-show (S1c-host-setup takes
//! it over in its wave).

/// Arguments of `blut host show`.
#[allow(dead_code)] // read by S1b-host-show
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(_reg: &crate::framework::Registry, _args: ShowArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S1b-host-show)")
}
