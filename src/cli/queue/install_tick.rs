// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue install-tick`: write the user timer that runs `blut queue
//! tick`; it never enables it. Written by package S2c-tick-freeze.

/// Arguments of `blut queue install-tick`.
#[allow(dead_code)] // read by S2c-tick-freeze
#[derive(clap::Args, Debug)]
pub(crate) struct InstallTickArgs {
    /// Write the unit files (default: print them).
    #[arg(long)]
    apply: bool,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: InstallTickArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S2c-tick-freeze)")
}
