// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue history`: the run-duration history estimates are built from (general runner, #141).

/// Arguments of `blut queue history`.
#[derive(clap::Args, Debug)]
pub(crate) struct HistoryArgs {}

/// Run `blut queue history`. Not implemented yet.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: HistoryArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#141)")
}
