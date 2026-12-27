// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue view`: a live view of the host queue (general runner, #145).
//!
//! It prints the `blut queue status` table under a heading and above a
//! footer that names `blut pause` and `blut cancel`, with the slot
//! wrappers' outside jobs between them; the view itself changes nothing. With `--follow` it clears the terminal with a plain ANSI escape
//! and redraws every `--interval` until interrupted.

use std::time::Duration;

use anyhow::anyhow;

use crate::queue::{SnapshotOptions, render};

/// The shortest `--interval`: a redraw reads every live job's status log.
const MIN_INTERVAL: Duration = Duration::from_millis(200);

/// Clear the screen and move the cursor home.
const CLEAR: &str = "\x1b[2J\x1b[H";

/// Arguments of `blut queue view`.
#[derive(clap::Args, Debug)]
pub(crate) struct ViewArgs {
    /// Redraw until interrupted (Ctrl-C).
    #[arg(long)]
    pub follow: bool,
    /// Time between two redraws with --follow, e.g. `2s` or `500ms`.
    #[arg(long, default_value = "2s", value_parser = parse_interval)]
    pub interval: Duration,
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

/// Run `blut queue view`.
pub(crate) async fn run(_reg: &crate::framework::Catalog, args: ViewArgs) -> anyhow::Result<()> {
    use std::io::Write as _;
    loop {
        let snap = crate::queue::snapshot_with(SnapshotOptions::new())
            .map_err(|e| anyhow!("queue view: {e}"))?;
        let outside = super::outside::section();
        if !args.follow {
            print!("{}", render::frame_with(&snap, None, &outside));
            return Ok(());
        }
        let frame = render::frame_with(&snap, Some(args.interval), &outside);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interval_has_a_floor() {
        assert_eq!(parse_interval("2s"), Ok(Duration::from_secs(2)));
        assert_eq!(parse_interval("500ms"), Ok(Duration::from_millis(500)));
        assert!(parse_interval("10ms").unwrap_err().contains("too short"));
        assert!(parse_interval("soon").is_err());
    }
}
