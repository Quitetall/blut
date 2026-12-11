// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue prune-jobs`: remove the directories of jobs past their
//! `--retain`. Written by package S5-retention.

/// Arguments of `blut queue prune-jobs`.
#[allow(dead_code)] // read by S5-retention
#[derive(clap::Args, Debug)]
pub(crate) struct PruneJobsArgs {
    /// Say what would be removed, and remove nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: PruneJobsArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S5-retention)")
}
