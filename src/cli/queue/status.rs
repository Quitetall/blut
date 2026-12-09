// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue status`: the host queue as a table (general runner, #145).

/// Arguments of `blut queue status`.
#[derive(clap::Args, Debug)]
pub(crate) struct StatusArgs {}

/// Run `blut queue status`. Not implemented yet.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: StatusArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#145)")
}
