// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp watch`: one line per live trial until a verdict lands. Written by
//! package SA-diagnose.
//!
//! The lines come from [`crate::exp::diagnose::Watch`]; this file only draws
//! them. On a terminal the live lines are redrawn in place every `--interval`;
//! otherwise they are printed every [`PLAIN_EVERY`]. Finished seeds, findings
//! and verdicts are printed once. It only reads, so stopping it (Ctrl-C) stops
//! no trial.

use std::io::{IsTerminal as _, Write as _};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::diagnose::{Looked, Watch};
use crate::exp::view::{Sources, ViewOptions};
use crate::framework::Registry;
use crate::tenant::Tenant;

/// How often the live lines are printed when stdout is not a terminal.
pub(crate) const PLAIN_EVERY: Duration = Duration::from_secs(30);

/// The shortest `--interval`: a look reads the ledger, the queue and logs.
const MIN_INTERVAL: Duration = Duration::from_millis(200);

/// Move the cursor up one line and clear it.
const UP_AND_CLEAR: &str = "\x1b[1A\x1b[2K";

/// Arguments of `exp watch`.
#[derive(clap::Args, Debug)]
pub(crate) struct WatchArgs {
    /// The experiment.
    pub exp: String,
    /// The arms to watch; every arm with a trial to come when none is named.
    pub arms: Vec<String>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Time between two looks, e.g. `2s` or `500ms`; at least 200ms.
    #[arg(long, default_value = "2s", value_parser = crate::human_duration::parse)]
    pub interval: Duration,
}

pub(crate) async fn run(_reg: &Registry, args: WatchArgs) -> Result<()> {
    let opts = match args.tenant.as_deref() {
        None => ViewOptions::new(),
        Some(t) if Tenant::parse(t).is_some() => ViewOptions::new().for_tenant(t),
        Some(t) => return Err(CliExit::new(EXIT_USAGE, format!("invalid --tenant '{t}'"))),
    };
    follow_with(
        &args.exp,
        &args.arms,
        &opts,
        args.interval.max(MIN_INTERVAL),
    )
    .await
}

/// Watch `arms` of `exp`, or all of them when it is empty, until each has a
/// verdict. It only reads, so stopping it stops no trial.
#[allow(dead_code)] // read by EX-submit
pub(crate) async fn follow(_reg: &Registry, exp: &str, arms: &[String]) -> Result<()> {
    follow_with(exp, arms, &ViewOptions::new(), Duration::from_secs(2)).await
}

async fn follow_with(
    exp: &str,
    arms: &[String],
    opts: &ViewOptions,
    every: Duration,
) -> Result<()> {
    let src = Sources::from_env().map_err(|e| anyhow!("{e}"))?;
    let tty = std::io::stdout().is_terminal();
    let mut watch = Watch::new(exp, arms.to_vec());
    let mut drawn = 0usize;
    let mut printed_at: Option<Instant> = None;
    loop {
        let looked = {
            let src = src.clone();
            let opts = opts.clone();
            let now = now_unix_ms();
            let mut w = watch;
            let (w, looked) = tokio::task::spawn_blocking(move || {
                let looked = w.look(&src, &opts, now);
                (w, looked)
            })
            .await
            .map_err(|e| anyhow!("exp watch: {e}"))?;
            watch = w;
            looked.map_err(|e| anyhow!("exp watch: {e}"))?
        };
        let frame = match looked {
            Looked::Frame(frame) => frame,
            Looked::NoExperiment => {
                return Err(CliExit::new(
                    EXIT_USAGE,
                    format!("no experiment '{exp}'. Run `blut exp list` to see the experiments."),
                ));
            }
            Looked::NoArm(arm) => {
                return Err(CliExit::new(
                    EXIT_USAGE,
                    format!("no arm '{arm}' in experiment '{exp}'. Run `blut exp board {exp}`."),
                ));
            }
        };
        let mut out = std::io::stdout().lock();
        if tty {
            for _ in 0..drawn {
                write!(out, "{UP_AND_CLEAR}")?;
            }
            drawn = 0;
        }
        for line in &frame.once {
            writeln!(out, "{line}")?;
        }
        let due = tty || printed_at.is_none_or(|at| at.elapsed() >= PLAIN_EVERY);
        if due && frame.exit.is_none() {
            for line in &frame.live {
                writeln!(out, "{line}")?;
            }
            if tty {
                drawn = frame.live.len();
            } else if !frame.live.is_empty() {
                printed_at = Some(Instant::now());
            }
        }
        out.flush()?;
        drop(out);
        match frame.exit {
            Some(0) => return Ok(()),
            Some(code) => {
                return Err(CliExit::new(
                    code,
                    format!("a trial of {exp} failed; the findings above say why"),
                ));
            }
            None => {}
        }
        tokio::select! {
            _ = tokio::time::sleep(every) => {}
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
    }
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}
