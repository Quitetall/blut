// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut run`: run a host command, or a command DAG file, as a plan
//! (general runner, #137, P137).

use super::launch_options::LaunchFlags;

/// Arguments of `blut run`.
#[derive(clap::Args, Debug)]
pub(crate) struct RunArgs {
    #[command(flatten)]
    pub launch: LaunchFlags,
    /// Print the plan instead of running it.
    #[arg(long)]
    pub dry_run: bool,
    /// The command (after `--`) or the DAG file to run.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub target: Vec<String>,
}

/// Run `blut run`. Not implemented yet.
pub(crate) async fn run(_reg: &crate::framework::Registry, _args: RunArgs) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#137)")
}
