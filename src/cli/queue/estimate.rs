// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue estimate`: when a queued job is likely to start and finish (general runner, #141).

/// Arguments of `blut queue estimate`.
#[derive(clap::Args, Debug)]
pub(crate) struct EstimateArgs {}

/// Run `blut queue estimate`. Not implemented yet.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: EstimateArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#141)")
}
