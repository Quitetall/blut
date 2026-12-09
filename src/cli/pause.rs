// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut pause` and `blut unpause` (general runner, #142, P142-pause).

/// Arguments of `blut pause`.
#[derive(clap::Args, Debug)]
pub(crate) struct PauseArgs {
    /// The job to pause.
    pub job: String,
    /// Pause only this node.
    #[arg(long)]
    pub node: Option<u32>,
    /// Why, shown in queue views.
    #[arg(long)]
    pub reason: Option<String>,
}

/// Arguments of `blut unpause`.
#[derive(clap::Args, Debug)]
pub(crate) struct UnpauseArgs {
    /// The job to resume.
    pub job: String,
    /// Resume only this node.
    #[arg(long)]
    pub node: Option<u32>,
}

/// Run `blut pause`. Not implemented yet.
pub(crate) fn pause(_args: PauseArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}

/// Run `blut unpause`. Not implemented yet.
pub(crate) fn unpause(_args: UnpauseArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}
