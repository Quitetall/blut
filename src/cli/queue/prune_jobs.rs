// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue prune-jobs`: remove the directories of jobs past their
//! `--retain` ([`crate::job_retention`], docs/HOST_SCHEDULING.md,
//! S5-retention). The contrib timer `blut-prune-jobs.timer` runs it every
//! 6 h.

use anyhow::bail;

use crate::job_retention::{self, PruneOptions};

/// Arguments of `blut queue prune-jobs`.
#[derive(clap::Args, Debug)]
pub(crate) struct PruneJobsArgs {
    /// Say what would be removed, and remove nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// Run `blut queue prune-jobs`: one `prune` line per removed directory as it
/// goes (text), then the kept directories worth naming and a summary, or the
/// whole report (`--json`, schema `blut.queue-prune-jobs/v1`). Fails after
/// printing when a directory could not be removed.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    args: PruneJobsArgs,
) -> anyhow::Result<()> {
    let opts = PruneOptions::new(args.dry_run);
    let json = args.json;
    let report = job_retention::prune(&opts, &mut |pruned| {
        if !json {
            println!("{}", job_retention::render_pruned(pruned, opts.dry_run));
        }
    })?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", job_retention::render_summary(&report));
    }
    let failures = report.failures();
    if failures > 0 {
        bail!(
            "queue prune-jobs: {failures} job dir(s) could not be removed; \
             the next run finishes them"
        );
    }
    Ok(())
}
