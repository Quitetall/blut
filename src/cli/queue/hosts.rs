// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue hosts`: the configured remote hosts and their reachability (general runner, #144).

/// Arguments of `blut queue hosts`.
#[derive(clap::Args, Debug)]
pub(crate) struct HostsArgs {}

/// Run `blut queue hosts`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: HostsArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#144)")
}
