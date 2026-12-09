// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut node-exec`: run one plan node sent from another host over SSH
//! (general runner, #144, P144-ssh). Internal; hidden permanently.

/// Arguments of `blut node-exec`.
#[derive(clap::Args, Debug)]
pub(crate) struct NodeExecArgs {
    /// Report this host's capabilities and exit.
    #[arg(long)]
    pub probe: bool,
}

/// Run `blut node-exec`. Not implemented yet.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: NodeExecArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#144)")
}
