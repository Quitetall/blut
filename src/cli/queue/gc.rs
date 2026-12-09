// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue gc`: remove stale leases and tickets from the host ledger (general runner, #138).

/// Arguments of `blut queue gc`.
#[derive(clap::Args, Debug)]
pub(crate) struct GcArgs {}

/// Run `blut queue gc`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: GcArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#138)")
}
