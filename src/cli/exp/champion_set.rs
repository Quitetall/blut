// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp champion set`, `rescore` and `replicate`. Written by package
//! EX-submit.
//!
//! The work is in [`crate::exp::submit`]; this file reads flags and prints.
//! Each verb queues trials and starts them as `exp submit` does: detached,
//! followed on a terminal, unless `--foreground` or `--no-wait`.

use std::io::IsTerminal as _;

use anyhow::Result;

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::submit::{self, Start};
use crate::framework::Catalog;

/// How a champion verb starts its trials.
#[derive(clap::Args, Debug, Clone, Copy)]
struct StartFlags {
    /// Drive the trials in this process and start no unit.
    #[arg(long, conflicts_with = "no_wait")]
    foreground: bool,
    /// Start the drivers and return without following them.
    #[arg(long)]
    no_wait: bool,
    /// Print the queued trials as JSON and return without following them.
    #[arg(long)]
    json: bool,
}

impl StartFlags {
    fn start(self) -> Start {
        if self.foreground {
            Start::Foreground
        } else {
            Start::Detached
        }
    }

    /// Print what was queued, then follow the trials when they run
    /// detached, on a terminal. With `--json`, print the queued trials as
    /// one object and follow nothing.
    async fn finish(self, reg: &Catalog, exp: &str, queued: &[String]) -> Result<()> {
        if self.json {
            return crate::cli::json_out::emit(
                "blut.exp-champion-queued/v1",
                serde_json::json!({ "experiment": exp, "queued": queued }),
            );
        }
        if !queued.is_empty() {
            println!("queued: {}", queued.join(" "));
        }
        if !self.foreground
            && !self.no_wait
            && !queued.is_empty()
            && std::io::stdout().is_terminal()
        {
            crate::cli::exp::watch::follow(reg, exp, &[]).await?;
        }
        Ok(())
    }
}

/// Arguments of `exp champion set`. Boxed, so the frozen enum stays small.
#[derive(clap::Args, Debug)]
pub(crate) struct SetArgs {
    #[command(flatten)]
    flags: Box<SetFlags>,
}

/// The flags of `exp champion set`.
#[derive(clap::Args, Debug)]
struct SetFlags {
    /// The experiment.
    exp: String,
    /// The checkpoint: `model://<name>@<alias>`, a hash, or `job:<id>`.
    #[arg(required_unless_present = "train", conflicts_with = "train")]
    reference: Option<String>,
    /// Train the first champion from the target's defaults (arm champion-0).
    #[arg(long)]
    train: bool,
    /// Why.
    #[arg(long, required = true)]
    reason: String,
    /// With --train: seeds of champion-0 (the first sets the champion).
    #[arg(long, value_name = "N", requires = "train")]
    seeds: Option<u32>,
    /// With --train: skip champion-0's preflight.
    #[arg(long, requires = "train")]
    no_preflight: bool,
    #[command(flatten)]
    start: StartFlags,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    tenant: Option<String>,
}

pub(crate) async fn run_set(reg: &Catalog, args: SetArgs) -> Result<()> {
    let f = *args.flags;
    if f.reason.trim().is_empty() {
        return Err(CliExit::new(EXIT_USAGE, "--reason must say why"));
    }
    let tenant = f.tenant.as_deref();
    let queued = match (&f.reference, f.train) {
        (_, true) => {
            Box::pin(submit::champion_train(
                reg,
                &f.exp,
                tenant,
                f.seeds,
                f.no_preflight,
                f.start.start(),
            ))
            .await?
        }
        (Some(reference), false) => {
            Box::pin(submit::champion_set(
                reg,
                &f.exp,
                tenant,
                reference,
                &f.reason,
                f.start.start(),
            ))
            .await?
        }
        (None, false) => {
            return Err(CliExit::new(
                EXIT_USAGE,
                "name the checkpoint (model://…, a hash or job:<id>), or pass --train",
            ));
        }
    };
    f.start.finish(reg, &f.exp, &queued).await
}

/// Arguments of `exp champion rescore`.
#[derive(clap::Args, Debug)]
pub(crate) struct RescoreArgs {
    /// The experiment.
    exp: String,
    #[command(flatten)]
    start: StartFlags,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    tenant: Option<String>,
}

pub(crate) async fn run_rescore(reg: &Catalog, args: RescoreArgs) -> Result<()> {
    let queued = Box::pin(submit::champion_rescore(
        reg,
        &args.exp,
        args.tenant.as_deref(),
        args.start.start(),
    ))
    .await?;
    args.start.finish(reg, &args.exp, &queued).await
}

/// Arguments of `exp champion replicate`.
#[derive(clap::Args, Debug)]
pub(crate) struct ReplicateArgs {
    /// The experiment.
    exp: String,
    /// How many more seeds of the champion's config to train.
    #[arg(long, value_name = "N", required = true)]
    seeds: u32,
    #[command(flatten)]
    start: StartFlags,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    tenant: Option<String>,
}

pub(crate) async fn run_replicate(reg: &Catalog, args: ReplicateArgs) -> Result<()> {
    let queued = Box::pin(submit::champion_replicate(
        reg,
        &args.exp,
        args.tenant.as_deref(),
        args.seeds,
        args.start.start(),
    ))
    .await?;
    args.start.finish(reg, &args.exp, &queued).await
}
