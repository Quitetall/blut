// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue simulate`: replay a queue trace under another policy and
//! compare. Written by package S3-sim.

/// Arguments of `blut queue simulate`.
#[allow(dead_code)] // read by S3-sim
#[derive(clap::Args, Debug)]
pub(crate) struct SimulateArgs {
    /// The trace to replay (`blut queue trace export`).
    #[arg(long, value_name = "FILE")]
    trace: Option<std::path::PathBuf>,
    /// The policy to replay under.
    #[arg(long, value_name = "POLICY", conflicts_with = "config")]
    policy: Option<String>,
    /// A broker.toml to replay under.
    #[arg(long, value_name = "FILE")]
    config: Option<std::path::PathBuf>,
    /// Policies to compare, comma-separated.
    #[arg(long, value_name = "LIST")]
    compare: Option<String>,
    /// Which estimates the replay uses: causal, oracle or none.
    #[arg(long, value_name = "SOURCE", value_parser = ["causal", "oracle", "none"])]
    estimates: Option<String>,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: SimulateArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented in this build (S3-sim)")
}
