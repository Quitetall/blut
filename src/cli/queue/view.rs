// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue view`: a live view of the host queue (general runner, #145).

/// Arguments of `blut queue view`.
#[derive(clap::Args, Debug)]
pub(crate) struct ViewArgs {}

/// Run `blut queue view`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: ViewArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#145)")
}
