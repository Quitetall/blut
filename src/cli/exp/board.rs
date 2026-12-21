// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp board`, `list` and `curves`. Written by package EX-view.
//!
//! Each prints what [`crate::exp::view`] reads, through
//! [`crate::exp::render`], or with `--json` the view itself. Read-only.

use std::time::Duration;

use anyhow::{Result, anyhow};

use crate::cli::CliExit;
use crate::cli::exit::EXIT_USAGE;
use crate::exp::render;
use crate::exp::view::{self, Sources, ViewOptions};
use crate::framework::Catalog;
use crate::tenant::Tenant;

/// The shortest `--interval`: a redraw reads the ledger and the queue.
const MIN_INTERVAL: Duration = Duration::from_millis(200);

/// Clear the screen and move the cursor home.
const CLEAR: &str = "\x1b[2J\x1b[H";

/// How `exp board` prints.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BoardFormat {
    /// Aligned columns.
    #[default]
    Text,
    /// Markdown, for a report or a pull request.
    Md,
}

/// Arguments of `exp board`.
#[derive(clap::Args, Debug)]
pub(crate) struct BoardArgs {
    /// The experiment.
    pub exp: String,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the board as JSON (schema `blut.exp-board/v1`).
    #[arg(long, conflicts_with_all = ["format", "follow"])]
    pub json: bool,
    /// `text` or `md`.
    #[arg(long, value_enum, default_value_t = BoardFormat::Text)]
    pub format: BoardFormat,
    /// Redraw until interrupted (Ctrl-C).
    #[arg(long)]
    pub follow: bool,
    /// Time between two redraws with --follow, e.g. `2s` or `500ms`.
    #[arg(long, default_value = "2s", value_parser = parse_interval)]
    pub interval: Duration,
    /// Also show the trials of each arm's earlier revisions.
    #[arg(long)]
    pub all_revisions: bool,
}

fn parse_interval(text: &str) -> Result<Duration, String> {
    let every = crate::human_duration::parse(text)?;
    if every < MIN_INTERVAL {
        return Err(format!(
            "--interval {text} is too short; use at least {}ms",
            MIN_INTERVAL.as_millis()
        ));
    }
    Ok(every)
}

/// The options of a command run on this machine: never an export.
fn options(tenant: Option<&str>) -> Result<ViewOptions> {
    let opts = ViewOptions::new();
    match tenant {
        None => Ok(opts),
        Some(t) => match Tenant::parse(t) {
            Some(_) => Ok(opts.for_tenant(t)),
            None => Err(CliExit::new(EXIT_USAGE, format!("invalid --tenant '{t}'"))),
        },
    }
}

fn sources() -> Result<Sources> {
    Sources::from_env().map_err(|e| anyhow!("{e}"))
}

fn no_such(what: &str) -> anyhow::Error {
    CliExit::new(
        EXIT_USAGE,
        format!("no {what}. Run `blut exp list` to see the experiments."),
    )
}

pub(crate) async fn run_board(_reg: &Catalog, args: BoardArgs) -> Result<()> {
    use std::io::Write as _;
    let src = sources()?;
    let opts = options(args.tenant.as_deref())?.with_all_revisions(args.all_revisions);
    loop {
        let board = view::board(&src, &args.exp, &opts)
            .map_err(|e| anyhow!("exp board: {e}"))?
            .ok_or_else(|| no_such(&format!("experiment '{}'", args.exp)))?;
        if args.json {
            return crate::cli::json_out::emit_tagged(&board);
        }
        if !args.follow {
            match args.format {
                BoardFormat::Text => print!("{}", render::table(&board)),
                BoardFormat::Md => print!("{}", render::markdown(&board)),
            }
            return Ok(());
        }
        let frame = match args.format {
            BoardFormat::Text => render::frame(&board, Some(args.interval)),
            BoardFormat::Md => render::markdown(&board),
        };
        let mut out = std::io::stdout().lock();
        write!(out, "{CLEAR}{frame}")?;
        out.flush()?;
        drop(out);
        tokio::select! {
            _ = tokio::time::sleep(args.interval) => {}
            _ = tokio::signal::ctrl_c() => return Ok(()),
        }
    }
}

/// Arguments of `exp list`.
#[derive(clap::Args, Debug)]
pub(crate) struct ListArgs {
    /// Only the experiments of this tenant.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the list as JSON (schema `blut.exp-list/v1`).
    #[arg(long)]
    pub json: bool,
}

pub(crate) async fn run_list(_reg: &Catalog, args: ListArgs) -> Result<()> {
    let opts = options(args.tenant.as_deref())?;
    let list = view::list(&sources()?, &opts).map_err(|e| anyhow!("exp list: {e}"))?;
    if args.json {
        crate::cli::json_out::emit_tagged(&list)
    } else {
        print!("{}", render::list_table(&list));
        Ok(())
    }
}

/// Arguments of `exp curves`.
#[derive(clap::Args, Debug)]
pub(crate) struct CurvesArgs {
    /// The experiment.
    pub exp: String,
    /// The arm, shown beside the champion's arm.
    pub arm: String,
    /// Only this metric; else the experiment's display curves, else every
    /// metric the train node reports.
    #[arg(long, value_name = "M")]
    pub metric: Option<String>,
    /// The experiment's tenant, when its name is in several.
    #[arg(long)]
    pub tenant: Option<String>,
    /// Print the curves as JSON (schema `blut.exp-curves/v1`).
    #[arg(long)]
    pub json: bool,
    /// Also show the trials of the arms' earlier revisions.
    #[arg(long)]
    pub all_revisions: bool,
}

pub(crate) async fn run_curves(_reg: &Catalog, args: CurvesArgs) -> Result<()> {
    let opts = options(args.tenant.as_deref())?.with_all_revisions(args.all_revisions);
    let curves = view::curves(
        &sources()?,
        &args.exp,
        &args.arm,
        args.metric.as_deref(),
        &opts,
    )
    .map_err(|e| anyhow!("exp curves: {e}"))?
    .ok_or_else(|| no_such(&format!("arm '{}' in experiment '{}'", args.arm, args.exp)))?;
    if args.json {
        crate::cli::json_out::emit_tagged(&curves)
    } else {
        print!("{}", render::curves_table(&curves));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interval_has_a_floor() {
        assert_eq!(parse_interval("2s"), Ok(Duration::from_secs(2)));
        assert!(parse_interval("10ms").unwrap_err().contains("too short"));
    }

    #[test]
    fn a_tenant_that_cannot_be_parsed_is_a_usage_error() {
        let err = options(Some("a/b/c")).unwrap_err();
        assert_eq!(crate::cli::exit_code_of(&err), EXIT_USAGE);
        assert_eq!(
            options(Some("clinical")).unwrap().for_tenant.as_deref(),
            Some("clinical")
        );
    }
}
