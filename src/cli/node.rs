// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut node show | calibrate` (0.4 participation, P8,
//! docs/PARTICIPATION.md). Hidden until the release.
//!
//! - `show` prints this machine's node identity (`broker::node_identity`)
//!   and its calibrated speed, if any.
//! - `calibrate` runs the short, fixed CPU workload of `broker::calibrate`
//!   (a few seconds, one thread) and records the speed in
//!   `<admission_state_dir>/history/speeds.json`, where per-node estimates
//!   read it when this node has no history of a job.

use anyhow::anyhow;
use blut_types::history::NodeSpeed;
use serde::Serialize;

use crate::broker::{calibrate, history, node_identity};

/// Schema of `blut node show --json` and `blut node calibrate --json`.
pub(crate) const NODE_SCHEMA: &str = "blut.node/v1";

/// `blut node` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum NodeCommand {
    /// This machine's node identity and calibrated speed.
    Show(ShowArgs),
    /// Measure this node's relative CPU speed with a short fixed benchmark.
    Calibrate(CalibrateArgs),
}

/// Arguments of `blut node show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// Print JSON (schema `blut.node/v1`).
    #[arg(long)]
    json: bool,
}

/// Arguments of `blut node calibrate`.
#[derive(clap::Args, Debug)]
pub(crate) struct CalibrateArgs {
    /// Print JSON (schema `blut.node/v1`).
    #[arg(long)]
    json: bool,
    /// Runs of the workload; the fastest counts.
    #[arg(long, default_value_t = calibrate::DEFAULT_RUNS, value_parser = clap::value_parser!(u32).range(1..=50))]
    runs: u32,
}

/// The `blut.node/v1` payload.
#[derive(Debug, Serialize)]
struct NodeView {
    node: String,
    host: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<NodeSpeed>,
}

/// Run one `blut node` subcommand.
pub(crate) async fn run(_reg: &crate::framework::Catalog, cmd: NodeCommand) -> anyhow::Result<()> {
    let identity = node_identity::local().map_err(|e| anyhow!("node identity: {e}"))?;
    let (json, speed) = match cmd {
        NodeCommand::Show(args) => {
            let speed = history::read_speeds()
                .map_err(|e| anyhow!("node speeds: {e}"))?
                .remove(&identity.id);
            (args.json, speed)
        }
        NodeCommand::Calibrate(args) => {
            let id = identity.id.clone();
            let runs = args.runs;
            let speed =
                tokio::task::spawn_blocking(move || calibrate::calibrate_default(&id, runs))
                    .await?
                    .map_err(|e| anyhow!("calibrate: {e}"))?;
            history::record_speed(speed.clone()).map_err(|e| anyhow!("record speed: {e}"))?;
            (args.json, Some(speed))
        }
    };
    let view = NodeView {
        node: identity.id,
        host: crate::host_identity::hostname(),
        speed,
    };
    if json {
        super::json_out::emit(NODE_SCHEMA, &view)
    } else {
        print!("{}", text(&view));
        Ok(())
    }
}

fn text(view: &NodeView) -> String {
    let mut out = format!("node   {}\nhost   {}\n", view.node, view.host);
    match &view.speed {
        Some(s) => out.push_str(&format!(
            "speed  {:.2} (best of {} runs: {} ms, workload v{})\n",
            s.speed, s.runs, s.best_ms, s.version
        )),
        None => out.push_str("speed  not calibrated (run `blut node calibrate`)\n"),
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_names_the_node_and_its_speed() {
        let view = NodeView {
            node: "host-0011223344556677".into(),
            host: "box".into(),
            speed: Some(NodeSpeed::new("host-0011223344556677", 2.5, 400, 5, 1, 9)),
        };
        assert_eq!(
            text(&view),
            "node   host-0011223344556677\nhost   box\n\
             speed  2.50 (best of 5 runs: 400 ms, workload v1)\n"
        );
        let bare = NodeView {
            speed: None,
            ..view
        };
        assert!(text(&bare).ends_with("speed  not calibrated (run `blut node calibrate`)\n"));
    }
}
