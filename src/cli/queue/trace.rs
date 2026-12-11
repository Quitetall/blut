// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue trace export`: the queue's events as one trace. Written by
//! package S3-sim.

/// `blut queue trace` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum TraceCommand {
    /// Export the queue's events and the jobs' status logs as a trace.
    Export(ExportArgs),
}

/// Arguments of `blut queue trace export`.
#[allow(dead_code)] // read by S3-sim
#[derive(clap::Args, Debug)]
pub(crate) struct ExportArgs {
    /// From this time.
    #[arg(long, value_name = "TIME")]
    since: Option<String>,
    /// Until this time.
    #[arg(long, value_name = "TIME")]
    until: Option<String>,
    /// Write here (default: stdout).
    #[arg(long, value_name = "FILE")]
    out: Option<std::path::PathBuf>,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _cmd: TraceCommand,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S3-sim)")
}
