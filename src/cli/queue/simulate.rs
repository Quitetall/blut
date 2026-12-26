// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue simulate`: replay a queue trace (`blut queue trace export`)
//! under one or more policies (`broker::sim`) and print what each schedule
//! costs. Read-only: it writes only its own scratch directory, and `--out`.

use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::{Context, anyhow, bail};
use blut_types::sched::QueuePolicyName;
use blut_types::trace::{SimReport, SimRun, Trace};

use crate::broker::sim::{self, Estimates, SimOptions};
use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::QueueConfig;

/// Arguments of `blut queue simulate`.
#[derive(clap::Args, Debug)]
pub(crate) struct SimulateArgs {
    /// The trace to replay (`blut queue trace export`).
    #[arg(long, value_name = "FILE")]
    trace: Option<PathBuf>,
    /// The policy to replay under (default: the trace's).
    #[arg(long, value_name = "POLICY", conflicts_with = "config")]
    policy: Option<String>,
    /// A broker.toml whose `[queue]` table to replay under.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Policies to compare, comma-separated: one run each.
    #[arg(long, value_name = "LIST", conflicts_with = "policy")]
    compare: Option<String>,
    /// Which estimates the replay uses: causal, oracle or none.
    #[arg(long, value_name = "SOURCE", value_parser = ["causal", "oracle", "none"])]
    estimates: Option<String>,
    /// Decide again every this many milliseconds while tickets wait, besides
    /// at every event (0: only at events).
    #[arg(long, value_name = "MS", default_value_t = 0)]
    poll_ms: u64,
    /// Print JSON (schema `blut.queue-sim/v1`).
    #[arg(long)]
    json: bool,
    /// Write here instead of stdout.
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Also write every node's simulated filing, admission and end here, one
    /// JSON object per line and run.
    #[arg(long, value_name = "FILE")]
    schedule: Option<PathBuf>,
}

pub(crate) async fn run(
    _reg: &crate::framework::Catalog,
    args: SimulateArgs,
) -> anyhow::Result<()> {
    let Some(path) = &args.trace else {
        bail!(
            "queue simulate: --trace FILE is required (write one with `blut queue trace export`)"
        );
    };
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("queue simulate: read {}", path.display()))?;
    let trace =
        Trace::from_jsonl(&text).map_err(|e| anyhow!("queue simulate: {}: {e}", path.display()))?;
    let base = match &args.config {
        Some(config) => load_queue(config)?,
        None => trace_queue(&trace)?,
    };
    let estimates: Estimates = args
        .estimates
        .as_deref()
        .unwrap_or("causal")
        .parse()
        .map_err(|e: String| anyhow!(e))?;
    let names: Vec<Option<QueuePolicyName>> = match (&args.compare, &args.policy) {
        (Some(list), _) => list
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.parse().map(Some).map_err(|e: String| anyhow!(e)))
            .collect::<anyhow::Result<_>>()?,
        (None, Some(name)) => vec![Some(name.parse().map_err(|e: String| anyhow!(e))?)],
        (None, None) => vec![None],
    };
    if names.is_empty() {
        bail!("queue simulate: --compare names no policy");
    }
    let mut report = SimReport::new(trace.header.host.clone(), estimates.as_str());
    let mut schedule = String::new();
    for name in names {
        let queue = match name {
            Some(name) => base.clone().with_policy(name),
            None => base.clone(),
        };
        let opts = SimOptions {
            queue,
            estimates,
            poll_ms: args.poll_ms,
        };
        let outcome = sim::simulate(&trace, &opts).context("queue simulate")?;
        if args.schedule.is_some() {
            for node in &outcome.schedule {
                let mut line = serde_json::to_value(node)?;
                line["policy"] = outcome.run.policy.clone().into();
                schedule.push_str(&line.to_string());
                schedule.push('\n');
            }
        }
        report.runs.push(outcome.run);
    }
    let body = if args.json {
        let mut s = serde_json::to_string_pretty(&report)?;
        s.push('\n');
        s
    } else {
        table(&report)
    };
    if let Some(path) = &args.schedule {
        std::fs::write(path, schedule)
            .with_context(|| format!("queue simulate: write {}", path.display()))?;
    }
    match &args.out {
        Some(out) => std::fs::write(out, body)
            .with_context(|| format!("queue simulate: write {}", out.display()))?,
        None => print!("{body}"),
    }
    Ok(())
}

/// The `[queue]` table of the broker.toml at `path`.
fn load_queue(path: &std::path::Path) -> anyhow::Result<QueueConfig> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("queue simulate: read {}", path.display()))?;
    let cfg: BrokerConfig = toml::from_str(&text)
        .map_err(|e| anyhow!("queue simulate: broker config {}: {e}", path.display()))?;
    Ok(cfg.queue)
}

/// The `[queue]` table the trace recorded (`null` is the empty table).
///
/// A recorded table without an `admission` key was exported by a blut that
/// had no `[queue.admission]` and gated cpu and ram on every host, billing
/// a node only the RAM it declared, so it replays with both gated and no
/// default footprint: what that host did.
fn trace_queue(trace: &Trace) -> anyhow::Result<QueueConfig> {
    if trace.header.policy.is_null() {
        return Ok(QueueConfig::new());
    }
    let mut policy = trace.header.policy.clone();
    if let Some(table) = policy.as_object_mut()
        && !table.contains_key("admission")
    {
        table.insert(
            "admission".into(),
            serde_json::json!({ "cpu": true, "ram": true, "default_ram": 0 }),
        );
    }
    serde_json::from_value(policy)
        .map_err(|e| anyhow!("queue simulate: the trace's [queue] table: {e}"))
}

fn hours(ms: u64) -> String {
    format!("{:.2}h", ms as f64 / 3_600_000.0)
}

fn secs(ms: u64) -> String {
    format!("{:.1}s", ms as f64 / 1000.0)
}

/// One block per run.
fn table(report: &SimReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "host {}, estimates {}, {} run(s)",
        report.host,
        report.estimates,
        report.runs.len()
    );
    for run in &report.runs {
        run_block(&mut out, run);
    }
    out
}

fn run_block(out: &mut String, run: &SimRun) {
    let _ = writeln!(
        out,
        "\npolicy {} (backfill {}): {} jobs, {} nodes, {} admitted, {} refused",
        run.policy, run.backfill, run.jobs, run.nodes, run.admitted, run.refused
    );
    let _ = writeln!(
        out,
        "  makespan {}, flow p50 {} p95 {} max {}",
        hours(run.makespan_ms),
        secs(run.flow.p50_ms),
        secs(run.flow.p95_ms),
        secs(run.flow.max_ms)
    );
    for group in &run.waits {
        let name = if group.name.is_empty() {
            "(no project)"
        } else {
            &group.name
        };
        let _ = writeln!(
            out,
            "  wait {} {name}: p50 {} p95 {} max {} ({} nodes)",
            group.by,
            secs(group.wait.p50_ms),
            secs(group.wait.p95_ms),
            secs(group.wait.max_ms),
            group.wait.count
        );
    }
    for dim in &run.resources {
        if dim.resource_hours == 0.0 && dim.stranded_hours == 0.0 {
            continue;
        }
        let _ = writeln!(
            out,
            "  {}: {:.2} unit-hours, utilisation {:.1}%, during backlog {:.1}%, stranded {:.2} unit-hours",
            dim.dim,
            dim.resource_hours,
            dim.utilisation * 100.0,
            dim.backlog_utilisation * 100.0,
            dim.stranded_hours
        );
    }
    for check in &run.starvation {
        let bound = check.bound_ms.map_or_else(|| "none".to_string(), secs);
        let _ = writeln!(
            out,
            "  starvation {}: max wait {} against bound {bound}{}",
            check.class,
            secs(check.max_wait_ms),
            if check.within { "" } else { " (over)" }
        );
    }
    let _ = writeln!(
        out,
        "  supersede: {} victims, {} saved, {} wasted; backfill: {} admissions, {} overruns",
        run.supersede.victims,
        secs(run.supersede.saved_ms),
        secs(run.supersede.wasted_ms),
        run.backfill_use.count,
        run.backfill_use.overruns
    );
    if let Some(error) = &run.admit_error {
        let _ = writeln!(
            out,
            "  against the record: admission error p50 {} p95 {} max {} over {} nodes, {} unmatched",
            secs(error.p50_ms),
            secs(error.p95_ms),
            secs(error.max_ms),
            error.count,
            run.admit_unmatched
        );
    }
    let _ = writeln!(
        out,
        "  fairness (Jain) {:.3}; {} events, {} decisions; digest {}",
        run.jain_fairness, run.ops.events, run.ops.decide_calls, run.digest
    );
}
