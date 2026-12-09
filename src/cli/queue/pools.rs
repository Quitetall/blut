// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue pools`: the configured pools and their use (general runner, #138).

/// Arguments of `blut queue pools`.
#[derive(clap::Args, Debug)]
pub(crate) struct PoolsArgs {}

/// Run `blut queue pools`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: PoolsArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#138)")
}
