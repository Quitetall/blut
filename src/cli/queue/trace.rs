// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue trace export`: what this host's jobs directory and ledger
//! recorded, as one trace (`broker::trace`, schema `blut.trace/v1`) for
//! `blut queue simulate`. Read-only.

use std::path::PathBuf;

use anyhow::{Context, anyhow};
use blut_types::admission::ResourceNeeds;

use crate::broker::trace::{ExportOptions, export};

/// `blut queue trace` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum TraceCommand {
    /// Export the queue's events and the jobs' status logs as a trace.
    Export(ExportArgs),
}

/// Arguments of `blut queue trace export`.
#[derive(clap::Args, Debug)]
pub(crate) struct ExportArgs {
    /// Only jobs that arrived from this time: unix milliseconds or an
    /// RFC 3339 time.
    #[arg(long, value_name = "TIME")]
    since: Option<String>,
    /// Only jobs that arrived before this time (default: now).
    #[arg(long, value_name = "TIME")]
    until: Option<String>,
    /// Record this capacity (`cpu=8,ram=32G,...`) instead of
    /// `[queue.capacity]` and the host's probe.
    #[arg(long, value_name = "SPEC")]
    capacity: Option<String>,
    /// Write here (default: stdout).
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,
}

pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    cmd: TraceCommand,
) -> anyhow::Result<()> {
    let TraceCommand::Export(args) = cmd;
    let opts = ExportOptions {
        since_ms: args.since.as_deref().map(parse_time).transpose()?,
        until_ms: args.until.as_deref().map(parse_time).transpose()?,
        capacity: args
            .capacity
            .as_deref()
            .map(|spec| {
                spec.parse::<ResourceNeeds>()
                    .map_err(|e| anyhow!("--capacity {spec}: {e}"))
            })
            .transpose()?,
    };
    let cfg = crate::config::broker::load().map_err(|e| anyhow!("queue trace export: {e}"))?;
    let jobs_dir = crate::paths::jobs_dir().map_err(|e| anyhow!("queue trace export: {e}"))?;
    let admission_dir =
        crate::paths::admission_state_dir().map_err(|e| anyhow!("queue trace export: {e}"))?;
    let trace = export(&cfg, &jobs_dir, &admission_dir, &opts, now_unix_ms())
        .context("queue trace export")?;
    let body = trace
        .to_jsonl()
        .map_err(|e| anyhow!("queue trace export: {e}"))?;
    match &args.out {
        Some(out) => std::fs::write(out, body)
            .with_context(|| format!("queue trace export: write {}", out.display()))?,
        None => print!("{body}"),
    }
    Ok(())
}

/// Unix milliseconds, or an RFC 3339 time.
fn parse_time(text: &str) -> anyhow::Result<u64> {
    if let Ok(ms) = text.trim().parse::<u64>() {
        return Ok(ms);
    }
    let ts: jiff::Timestamp = text
        .trim()
        .parse()
        .map_err(|e| anyhow!("time `{text}`: expected unix milliseconds or RFC 3339 ({e})"))?;
    u64::try_from(ts.as_millisecond()).map_err(|_| anyhow!("time `{text}` is before 1970"))
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_unix_ms_or_rfc3339() {
        assert_eq!(parse_time("1796126400000").unwrap(), 1_796_126_400_000);
        assert_eq!(
            parse_time("2026-12-01T12:00:00Z").unwrap(),
            1_796_126_400_000
        );
        assert!(parse_time("yesterday").is_err());
    }
}
