// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp submit`, and what can be done with queued trials: `approve`,
//! `cancel`, `pause`, `unpause` and `resume`. Written by package EX-submit.
//!
//! The work is in [`crate::exp::submit`]; this file reads flags and prints.
//! Exit codes (D7): 0 done, 1 a trial was refused, 2 a usage or spec error
//! (nothing was written).

use std::io::IsTerminal as _;

use anyhow::Result;

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::submit::{self, Start, SubmitRequest};
use crate::framework::Catalog;

/// Arguments of `exp submit`. Boxed, so the frozen `ExpCommand` stays small.
#[derive(clap::Args, Debug)]
pub(crate) struct SubmitArgs {
    #[command(flatten)]
    flags: Box<SubmitFlags>,
}

/// The flags of `exp submit`.
#[derive(clap::Args, Debug)]
struct SubmitFlags {
    /// The experiment.
    exp: String,
    /// The arms to queue.
    #[arg(required = true)]
    arms: Vec<String>,
    /// Seeds on each side; under a config-level policy the champion's
    /// missing seeds are trained too. Default: the arm's, else every listed
    /// seed when one side trains within an hour, else one.
    #[arg(long, value_name = "N")]
    seeds: Option<u32>,
    /// Drive the trials in this process, one at a time, and start no unit.
    #[arg(long)]
    foreground: bool,
    /// Queue trials that finished already again (needs --reason).
    #[arg(long)]
    rerun: bool,
    /// Why they run again.
    #[arg(long)]
    reason: Option<String>,
    /// Queue an arm whose preflight failed; recorded as skipped by you.
    #[arg(long)]
    no_preflight: bool,
    /// Do not follow the trials after starting them.
    #[arg(long, conflicts_with = "follow")]
    no_follow: bool,
    /// Follow the trials although stdout is not a terminal.
    #[arg(long)]
    follow: bool,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    tenant: Option<String>,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run_submit(reg: &Catalog, args: SubmitArgs) -> Result<()> {
    let f = *args.flags;
    let start = start_of(f.foreground);
    let req = SubmitRequest::new(&f.exp, f.arms.clone())
        .with_tenant(f.tenant.clone())
        .with_seeds(f.seeds)
        .with_rerun(f.rerun, f.reason.clone())
        .with_no_preflight(f.no_preflight)
        .with_start(start);
    let report = Box::pin(submit::submit(reg, &req)).await?;
    if f.json {
        crate::cli::json_out::emit("blut.exp-submit/v1", &report)?;
    } else {
        print_list("queued", &report.queued);
        print_list("waiting for an approval", &report.awaiting_approval);
        print_list("done already", &report.skipped_done);
        print_list("queued or running already", &report.skipped_live);
        for (trial, reason) in &report.refused {
            println!("refused: {trial}: {}", submit::refusal_text(reason));
        }
    }
    let follow = f.follow || (!f.no_follow && std::io::stdout().is_terminal());
    if start == Start::Detached && follow && !report.queued.is_empty() {
        // Ctrl-C stops watching, never a trial.
        super::watch::follow(reg, &f.exp, &f.arms).await?;
    }
    if !report.refused.is_empty() {
        return Err(CliExit::new(
            1,
            format!(
                "{} trial(s) of {} were refused",
                report.refused.len(),
                f.exp
            ),
        ));
    }
    Ok(())
}

fn print_list(what: &str, trials: &[String]) {
    if !trials.is_empty() {
        println!("{what}: {}", trials.join(" "));
    }
}

fn start_of(foreground: bool) -> Start {
    if foreground {
        Start::Foreground
    } else {
        Start::Detached
    }
}

/// Arguments of `exp approve`.
#[derive(clap::Args, Debug)]
pub(crate) struct ApproveArgs {
    /// The experiment.
    pub exp: String,
    /// The trials, `<exp>.<arm>.s<seed>`.
    pub trials: Vec<String>,
    /// Every trial that waits for an approval.
    #[arg(long, conflicts_with = "trials")]
    pub all: bool,
    /// Drive them in this process instead of starting units.
    #[arg(long)]
    pub foreground: bool,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_approve(reg: &Catalog, args: ApproveArgs) -> Result<()> {
    let approved = Box::pin(submit::approve(
        reg,
        &args.exp,
        args.tenant.as_deref(),
        &args.trials,
        args.all,
        start_of(args.foreground),
    ))
    .await?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-approve-result/v1",
            serde_json::json!({ "experiment": args.exp, "approved": approved }),
        );
    }
    print_list("approved", &approved);
    Ok(())
}

/// Arguments of `exp cancel`.
#[derive(clap::Args, Debug)]
pub(crate) struct CancelArgs {
    /// The experiment.
    pub exp: String,
    /// Only this arm.
    pub arm: Option<String>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_cancel(_reg: &Catalog, args: CancelArgs) -> Result<()> {
    let stopped = Box::pin(submit::cancel(
        &args.exp,
        args.tenant.as_deref(),
        args.arm.as_deref(),
    ))
    .await?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-cancel-result/v1",
            serde_json::json!({
                "experiment": args.exp,
                "arm": args.arm,
                "stopped": stopped,
            }),
        );
    }
    println!(
        "cancelled {}{}; {} trial(s) stopped",
        args.exp,
        args.arm.map(|a| format!(" arm {a}")).unwrap_or_default(),
        stopped.len()
    );
    Ok(())
}

/// Arguments of `exp pause`.
#[derive(clap::Args, Debug)]
pub(crate) struct PauseArgs {
    /// The experiment.
    pub exp: String,
    /// Only this arm.
    pub arm: Option<String>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_pause(_reg: &Catalog, args: PauseArgs) -> Result<()> {
    let jobs = submit::pause(&args.exp, args.tenant.as_deref(), args.arm.as_deref())?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-pause-result/v1",
            serde_json::json!({ "experiment": args.exp, "arm": args.arm, "paused_jobs": jobs }),
        );
    }
    println!("paused {}; {} running job(s) paused", args.exp, jobs.len());
    Ok(())
}

/// Arguments of `exp unpause`.
#[derive(clap::Args, Debug)]
pub(crate) struct UnpauseArgs {
    /// The experiment.
    pub exp: String,
    /// Only this arm.
    pub arm: Option<String>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_unpause(_reg: &Catalog, args: UnpauseArgs) -> Result<()> {
    let jobs = submit::unpause(&args.exp, args.tenant.as_deref(), args.arm.as_deref())?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-unpause-result/v1",
            serde_json::json!({ "experiment": args.exp, "arm": args.arm, "jobs": jobs }),
        );
    }
    println!(
        "unpaused {0}; {1} job(s) go on. `blut exp resume {0}` starts trials whose driver \
         stopped",
        args.exp,
        jobs.len()
    );
    Ok(())
}

/// Arguments of `exp resume`.
#[derive(clap::Args, Debug)]
pub(crate) struct ResumeArgs {
    /// The experiment.
    pub exp: Option<String>,
    /// Every experiment.
    #[arg(long, conflicts_with = "exp")]
    pub all: bool,
    /// Drive the trials in this process instead of starting units.
    #[arg(long)]
    pub foreground: bool,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_resume(reg: &Catalog, args: ResumeArgs) -> Result<()> {
    if args.exp.is_none() && !args.all {
        return Err(CliExit::new(
            EXIT_USAGE,
            "name the experiment, or pass --all",
        ));
    }
    let started = Box::pin(submit::resume(
        reg,
        args.exp.as_deref(),
        args.tenant.as_deref(),
        start_of(args.foreground),
    ))
    .await?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.exp-resume-result/v1",
            serde_json::json!({ "experiment": args.exp, "started": started }),
        );
    }
    if started.is_empty() {
        println!("no trial needed a driver");
    } else {
        print_list("started", &started);
    }
    Ok(())
}
