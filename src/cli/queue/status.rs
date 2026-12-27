// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue status`: the host queue as a table (general runner, #145).
//!
//! One row per job and per node: state, what holds it, elapsed time,
//! duration estimate and resources, read from the job directories and the
//! host ledger by [`crate::queue::snapshot_with`], then the outside jobs of
//! the slot wrappers ([`crate::queue::outside`]), which are not in the
//! snapshot or its JSON. Read-only.

use anyhow::anyhow;

use crate::queue::{SnapshotOptions, render};

/// Arguments of `blut queue status`.
#[derive(clap::Args, Debug)]
pub(crate) struct StatusArgs {
    /// Print the snapshot as JSON (schema `blut.queue/v1`).
    #[arg(long)]
    pub json: bool,
    /// Also show the most recently submitted finished jobs.
    #[arg(long)]
    pub all: bool,
    /// Only this job, live or finished: its id or a unique prefix of one.
    #[arg(long, value_name = "ID")]
    pub job: Option<String>,
}

impl StatusArgs {
    fn options(&self) -> SnapshotOptions {
        let opts = SnapshotOptions::new().with_all(self.all);
        match &self.job {
            Some(job) => opts.with_job(job.clone()),
            None => opts,
        }
    }
}

/// Run `blut queue status`.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: StatusArgs) -> anyhow::Result<()> {
    let snap =
        crate::queue::snapshot_with(args.options()).map_err(|e| anyhow!("queue status: {e}"))?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&snap)?);
    } else {
        print!("{}", render::table(&snap));
        // The slot wrappers' jobs, a local view's only: not in the snapshot
        // (`queue outside list --json` prints them as JSON).
        if args.job.is_none() {
            print!("{}", super::outside::section());
        }
    }
    Ok(())
}
