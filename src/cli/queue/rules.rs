// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue rules`: the ambient admission rules and their current readings (general runner, #139).

/// Arguments of `blut queue rules`.
#[derive(clap::Args, Debug)]
pub(crate) struct RulesArgs {}

/// Run `blut queue rules`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: RulesArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#139)")
}
