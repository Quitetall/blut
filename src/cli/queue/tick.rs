// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue tick`: one presence tick now (read presence, freeze or thaw
//! the `--freezable` nodes; docs/HOST_SCHEDULING.md, S2c-tick-freeze). The
//! backstop timer (`blut queue install-tick`) runs it. Hidden: it is
//! the timer's plumbing.
//!
//! It is the only tick that honours the test seams (`$BLUT_LOGINCTL`,
//! `$BLUT_PROC_PRESSURE`, `$BLUT_CGROUP_ROOT`): a state it reads through one
//! is written with `source = "seam"`, which no process without the same
//! seams believes. The tick itself runs on a blocking thread.

use anyhow::Context as _;

use crate::broker::presence_tick::{self, TickOptions, TickReport};
use crate::broker::rules::LiveReadings;

/// Arguments of `blut queue tick`.
#[derive(clap::Args, Debug)]
pub(crate) struct TickArgs {
    /// Say what the tick would do, and do nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON (`blut.queue-tick/v1`).
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(_reg: &crate::framework::Catalog, args: TickArgs) -> anyhow::Result<()> {
    let cfg = crate::config::broker::load()?;
    let dry_run = args.dry_run;
    let report = tokio::task::spawn_blocking(move || {
        let _seams = crate::broker::probe::allow_seams();
        let readings = LiveReadings::shared();
        let seams = if readings.seams().is_some() {
            crate::broker::presence::current_seams()
        } else {
            Default::default()
        };
        presence_tick::tick(&cfg, &readings, &TickOptions { dry_run, seams })
    })
    .await
    .context("presence tick")??;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", text(&report));
    }
    Ok(())
}

fn text(r: &TickReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let prefix = if r.dry_run { "dry run: " } else { "" };
    if let Some(why) = &r.skipped {
        let _ = writeln!(out, "{prefix}tick skipped: {why}");
    }
    if let Some(state) = r.state {
        let _ = writeln!(
            out,
            "{prefix}presence {state} ({})",
            r.why.as_deref().unwrap_or("")
        );
        let _ = writeln!(
            out,
            "{prefix}want freeze: {}, want thaw: {}",
            r.want_freeze, r.want_thaw
        );
    }
    for a in &r.thawed {
        let _ = writeln!(out, "thawed {}/{} ({})", a.job_id, a.node_idx, a.reason);
    }
    for a in &r.frozen {
        let _ = writeln!(out, "froze {}/{} ({})", a.job_id, a.node_idx, a.reason);
    }
    if let Some(node) = &r.would_freeze {
        let _ = writeln!(out, "{prefix}would freeze {node}");
    }
    if let Some(why) = &r.no_victim {
        let _ = writeln!(out, "{prefix}no freeze: {why}");
    }
    if let Some(p) = &r.participation {
        let _ = writeln!(
            out,
            "{prefix}participation: profile {} on {}",
            p.profile,
            p.slice.as_deref().unwrap_or("no slice")
        );
        for change in &p.changes {
            let _ = writeln!(out, "{prefix}caps: {change}");
        }
        if let Some(cap) = p.pending_memory_max {
            let _ = writeln!(
                out,
                "{prefix}MemoryMax={cap} waits: the slice uses {}",
                p.memory_current
                    .map_or_else(|| "?".to_string(), |c| c.to_string())
            );
        }
        for f in &p.foreign {
            let _ = writeln!(out, "{prefix}not BLUT's, beats its cap: {f}");
        }
        if let Some(note) = p.cpuset.as_ref().and_then(|pin| pin.note.as_deref()) {
            let _ = writeln!(out, "{prefix}cpuset: {note}");
        }
        for e in &p.errors {
            let _ = writeln!(out, "error: {e}");
        }
    }
    for e in &r.errors {
        let _ = writeln!(out, "error: {e}");
    }
    out
}
