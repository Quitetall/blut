// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue estimate`: when a queued job is likely to start and finish (general runner, #141).
//!
//! It simulates every live job of the host queue
//! ([`crate::broker::estimate::estimate_queue`] over the live
//! [`AdmissionState`](crate::broker::estimate::AdmissionState) and the
//! duration history), then prints one row per job and one per open node.
//! `--job` filters what is printed, not what is simulated, so the times agree
//! with `blut queue status`. Read-only, except that the first per-node
//! estimate on a machine records its node identity.
//!
//! `--node local|ID` (participation, docs/PARTICIPATION.md P8)
//! estimates every duration for one node under one participation profile:
//! for this machine the `[presence]` profile in force, for another node
//! every profile, and `--profile NAME` names one. The node's own runs under
//! that profile count first, then its runs under `unknown` (from before
//! profiles were recorded), then under every profile, then every node's
//! scaled by calibrated speeds (`broker::history::estimate_detail`). The
//! output then names the node, its speed and the profile, and each node row
//! says where its estimate came from.
//!
//! `--place WORKLOAD` (participation, PT-PLACE) shows instead
//! which node of the cluster a job of WORKLOAD would be placed on and why
//! (`super::place`).

use anyhow::{anyhow, bail};
use blut_types::queue::Estimate;
use serde::Serialize;

use std::collections::BTreeMap;

use crate::broker::estimate::{
    AdmissionState, DiskHistory, ESTIMATE_SCHEMA, JobEstimate, NodeDiskHistory, NodeEstimate,
    QueueEstimate, estimate_queue,
};
use crate::broker::history::NodeContext;
use crate::queue::render::elapsed;

/// Arguments of `blut queue estimate`.
#[derive(clap::Args, Debug)]
pub(crate) struct EstimateArgs {
    /// Print JSON (schema `blut.queue-estimate/v1`).
    #[arg(long)]
    pub json: bool,
    /// Only this live job: its id or a unique prefix of one.
    #[arg(long, value_name = "ID")]
    pub job: Option<String>,
    /// Estimate durations for one node: `local` (this machine) or a node
    /// identity.
    #[arg(long, value_name = "NODE", conflicts_with = "place")]
    pub node: Option<String>,
    /// `--node`: estimate under this participation profile (`present`,
    /// `away`, a named profile, or `unknown`) instead of the one in force.
    #[arg(long, value_name = "PROFILE", requires = "node")]
    pub profile: Option<String>,
    /// Show which node of the cluster a job of WORKLOAD would run on, and
    /// why: earliest estimated finish under each node's profile.
    #[arg(long, value_name = "WORKLOAD", conflicts_with = "job")]
    pub place: Option<String>,
    /// `--place`: the cores it needs (default 1).
    #[arg(long, value_name = "CORES", requires = "place")]
    pub cpu: Option<f64>,
    /// `--place`: the RAM it needs, GiB (default 0).
    #[arg(long, value_name = "GIB", requires = "place")]
    pub ram_gib: Option<f64>,
    /// `--place`: the GPUs it needs (default 0).
    #[arg(long, value_name = "N", requires = "place")]
    pub gpus: Option<u32>,
    /// `--place`: its queue class (default batch).
    #[arg(long, value_name = "CLASS", requires = "place")]
    pub class: Option<blut_types::admission::QueueClass>,
    /// `--place`: the size of its input, bytes (default 0).
    #[arg(long, value_name = "BYTES", requires = "place")]
    pub input_bytes: Option<u64>,
    /// `--place`: a node that already holds its input (repeatable).
    #[arg(long, value_name = "NODE", requires = "place")]
    pub input_on: Vec<String>,
    /// `--place`: the cluster's nodes, as `blut cluster status --json`
    /// prints them (default: ask the cluster this machine joined).
    #[arg(long, value_name = "FILE", requires = "place")]
    pub nodes: Option<std::path::PathBuf>,
}

#[cfg(test)]
impl EstimateArgs {
    /// `--place` arguments with `cpu` and nothing else.
    pub(crate) fn for_place(cpu: Option<f64>) -> Self {
        Self {
            json: false,
            job: None,
            node: None,
            profile: None,
            place: Some("compile".into()),
            cpu,
            ram_gib: None,
            gpus: None,
            class: None,
            input_bytes: None,
            input_on: Vec::new(),
            nodes: None,
        }
    }
}

/// `blut queue estimate --json`.
#[derive(Debug, Serialize)]
struct EstimateView<'a> {
    schema: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    node: Option<&'a NodeHeader>,
    #[serde(flatten)]
    estimate: &'a QueueEstimate,
}

/// The node `--node` estimates for.
#[derive(Debug, Serialize, PartialEq)]
struct NodeHeader {
    /// Its identity.
    id: String,
    /// Whether it is this machine.
    local: bool,
    /// Its calibrated relative speed, when calibrated.
    #[serde(skip_serializing_if = "Option::is_none")]
    speed: Option<f64>,
    /// The participation profile its estimates are for: `--profile`, else
    /// the one in force, for this machine with `[presence]`. Without one,
    /// every profile's runs count.
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<String>,
}

/// Run `blut queue estimate`.
pub(crate) async fn run(
    _reg: &crate::framework::Catalog,
    args: EstimateArgs,
) -> anyhow::Result<()> {
    if let Some(workload) = &args.place {
        return super::place::run(&args, workload).await;
    }
    let now = now_unix_ms();
    let state = AdmissionState::read(now).map_err(|e| anyhow!("queue estimate: {e}"))?;
    let (mut estimate, header) = match &args.node {
        None => (estimate_queue(state, &DiskHistory::new(), now), None),
        Some(node) => {
            let ctx = NodeContext::read();
            let mut header = node_header(node, &ctx)?;
            if let Some(profile) = &args.profile {
                header.profile = Some(profile_arg(profile)?);
            }
            let repos: BTreeMap<String, Option<String>> = state
                .jobs()
                .iter()
                .map(|job| (job.job_id.clone(), job.repo.clone()))
                .collect();
            let mut history = NodeDiskHistory::new(header.id.clone(), ctx);
            if let Some(profile) = &header.profile {
                history = history.with_profile(profile.clone());
            }
            let mut estimate = estimate_queue(state, &history, now);
            history.annotate(&mut estimate, &repos);
            (estimate, Some(header))
        }
    };
    if let Some(query) = &args.job {
        estimate.jobs = select(std::mem::take(&mut estimate.jobs), query)?;
    }
    if args.json {
        let view = EstimateView {
            schema: ESTIMATE_SCHEMA,
            node: header.as_ref(),
            estimate: &estimate,
        };
        println!("{}", serde_json::to_string_pretty(&view)?);
    } else {
        if let Some(header) = &header {
            println!("{}", header_line(header));
        }
        print!("{}", table(&estimate));
    }
    Ok(())
}

/// The node `--node` names: `local` is this machine.
fn node_header(node: &str, ctx: &NodeContext) -> anyhow::Result<NodeHeader> {
    let node = node.trim();
    if node.is_empty() {
        bail!("--node needs `local` or a node identity");
    }
    let local_id = ctx.local_id.as_deref();
    let id = if node == "local" {
        local_id
            .ok_or_else(|| anyhow!("this machine's node identity is unreadable"))?
            .to_string()
    } else {
        node.to_string()
    };
    let local = local_id == Some(id.as_str());
    Ok(NodeHeader {
        speed: ctx.speeds.get(&id).copied(),
        profile: if local { local_profile() } else { None },
        local,
        id,
    })
}

/// A `--profile` name: lowercase letters, digits, `-` and `_`, as profile
/// names are.
fn profile_arg(profile: &str) -> anyhow::Result<String> {
    let profile = profile.trim();
    if !crate::config::broker::presence::valid_profile_name(profile) {
        bail!(
            "--profile {profile:?}: a profile name is lowercase letters, digits, `-` and `_` \
             (present, away, a named profile, or unknown)"
        );
    }
    Ok(profile.to_string())
}

/// The presence profile in force here, when `[presence]` is configured.
fn local_profile() -> Option<String> {
    let dir = crate::paths::locate_admission_state_dir().ok()?;
    let cfg = crate::config::broker::load().ok()?;
    crate::broker::presence::view(&dir, &cfg).map(|view| view.profile)
}

fn header_line(header: &NodeHeader) -> String {
    let mut text = format!("node {}", header.id);
    let mut facts = Vec::new();
    if header.local {
        facts.push("this machine".to_string());
    }
    if let Some(profile) = &header.profile {
        facts.push(format!("profile {profile}"));
    }
    facts.push(match header.speed {
        Some(speed) => format!("speed {speed:.2}"),
        None => "not calibrated".to_string(),
    });
    text.push_str(&format!(" ({})", facts.join(", ")));
    text
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// The job `query` names among the live ones: its id, or a prefix of
/// exactly one id, through its minutes at least (`jobs::is_job_id_prefix`).
fn select(jobs: Vec<JobEstimate>, query: &str) -> anyhow::Result<Vec<JobEstimate>> {
    let exact = jobs.iter().any(|j| j.job_id == query);
    let matches: Vec<JobEstimate> = jobs
        .into_iter()
        .filter(|j| {
            if exact {
                j.job_id == query
            } else {
                crate::jobs::is_job_id_prefix(query) && j.job_id.starts_with(query)
            }
        })
        .collect();
    match matches.len() {
        1 => Ok(matches),
        0 => bail!("no live job matches '{query}'. Run `blut queue status --all` to list."),
        n => {
            let ids: Vec<&str> = matches.iter().map(|j| j.job_id.as_str()).collect();
            bail!("'{query}' is ambiguous ({n} matches): {}", ids.join(", "))
        }
    }
}

/// A time relative to `now`: `now`, `in 5m07s`, or `5m07s ago`.
fn relative(at: u64, now: u64) -> String {
    match at.cmp(&now) {
        std::cmp::Ordering::Equal => "now".into(),
        std::cmp::Ordering::Greater => format!("in {}", elapsed(at - now)),
        std::cmp::Ordering::Less => format!("{} ago", elapsed(now - at)),
    }
}

/// The finish of a job or node: blocked, refused, unknown, or a time with
/// its 80th-percentile figure, marked when it is a lower bound.
fn finish_text(
    finish: Option<u64>,
    p80: Option<u64>,
    lower_bound: bool,
    blocked_by: Option<&str>,
    refused: bool,
    now: u64,
) -> String {
    if let Some(rule) = blocked_by {
        return format!("blocked by {rule}");
    }
    if refused {
        return "refused".into();
    }
    let Some(at) = finish else {
        return "-".into();
    };
    let mut text = format!("finish {}", relative(at, now));
    if let Some(p80) = p80.filter(|p80| *p80 > at) {
        text.push_str(&format!(" (p80 {})", elapsed(p80.saturating_sub(now))));
    }
    if lower_bound {
        text.push_str(" or later");
    }
    text
}

fn job_row(job: &JobEstimate, now: u64) -> [String; 4] {
    let finish = if job.finish_unix_ms.is_none() && job.blocked_by.is_none() {
        if job.nodes.iter().any(|n| n.refused.is_some()) {
            "refused".to_string()
        } else {
            "no estimate".to_string()
        }
    } else {
        finish_text(
            job.finish_unix_ms,
            job.finish_p80_unix_ms,
            job.is_lower_bound,
            job.blocked_by.as_deref(),
            false,
            now,
        )
    };
    [
        job.job_id.clone(),
        format!("class={}", job.class),
        "-".into(),
        finish,
    ]
}

fn node_row(node: &NodeEstimate, now: u64) -> [String; 4] {
    let estimate = match &node.estimate {
        Estimate::Blocked { .. } => format!("held ({} samples)", node.samples),
        other => other.to_string(),
    };
    let estimate = match node.basis {
        Some(basis) => format!("{estimate} [{basis}]"),
        None => estimate,
    };
    let start = match node.start_unix_ms {
        Some(at) if node.blocked_by.is_none() && at < now => "running".to_string(),
        Some(at) if node.blocked_by.is_none() => {
            let mut text = relative(at, now);
            if node.lower_bound {
                text.push_str(" or later");
            }
            text
        }
        _ => "-".into(),
    };
    [
        format!("  {} {}", node.idx, node.workload),
        estimate,
        start,
        finish_text(
            node.finish_unix_ms,
            node.finish_p80_unix_ms,
            node.lower_bound,
            node.blocked_by.as_deref(),
            node.refused.is_some(),
            now,
        ),
    ]
}

/// The text form: one row per job, then one per open node of that job.
fn table(estimate: &QueueEstimate) -> String {
    if estimate.jobs.is_empty() {
        return "no live jobs in the queue\n".into();
    }
    let now = estimate.now_unix_ms;
    let mut rows: Vec<[String; 4]> = Vec::new();
    for job in &estimate.jobs {
        rows.push(job_row(job, now));
        rows.extend(job.nodes.iter().map(|n| node_row(n, now)));
    }
    let header = ["JOB / NODE", "ESTIMATE", "START", "FINISH"].map(String::from);
    let mut widths = [0usize; 3];
    for row in std::iter::once(&header).chain(&rows) {
        for (width, cell) in widths.iter_mut().zip(row) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let mut out = String::new();
    for row in std::iter::once(&header).chain(&rows) {
        out.push_str(&format!(
            "{:<w0$}  {:<w1$}  {:<w2$}  {}\n",
            row[0],
            row[1],
            row[2],
            row[3],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::admission::QueueClass;

    const NOW: u64 = 1_000_000_000;

    fn job(id: &str) -> JobEstimate {
        JobEstimate::new(id, QueueClass::Batch)
    }

    #[test]
    fn estimate_rows_show_finishes_bounds_and_blocks() {
        let mut build =
            NodeEstimate::new(0, "cargo build", Estimate::known(5, 420_000, 431_000, None));
        build.start_unix_ms = Some(NOW - 60_000);
        build.finish_unix_ms = Some(NOW + 360_000);
        build.finish_p80_unix_ms = Some(NOW + 371_000);
        let mut test = NodeEstimate::new(1, "cargo test", Estimate::no_history(1, 3));
        test.start_unix_ms = Some(NOW + 360_000);
        test.finish_unix_ms = Some(NOW + 360_000);
        test.finish_p80_unix_ms = Some(NOW + 371_000);
        test.lower_bound = true;
        let mut a = job("a");
        a.finish_unix_ms = Some(NOW + 360_000);
        a.finish_p80_unix_ms = Some(NOW + 371_000);
        a.is_lower_bound = true;
        a.nodes = vec![build, test];
        let mut held = NodeEstimate::new(0, "ci suite", Estimate::blocked("load-high"));
        held.samples = 4;
        held.blocked_by = Some("load-high".into());
        let mut b = job("b");
        b.blocked_by = Some("load-high".into());
        b.nodes = vec![held];
        let mut est = QueueEstimate::new(NOW);
        est.jobs = vec![a, b];
        let text = table(&est);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 6, "{text}");
        assert!(lines[0].starts_with("JOB / NODE"), "{text}");
        assert!(
            lines[1].ends_with("finish in 6m00s (p80 6m11s) or later"),
            "{text}"
        );
        assert!(
            lines[2].contains("~7m (5 samples)") && lines[2].contains("running"),
            "{text}"
        );
        assert!(lines[3].contains("no history (1 of 3 samples)"), "{text}");
        assert!(lines[3].contains("in 6m00s or later"), "{text}");
        assert!(lines[4].ends_with("blocked by load-high"), "{text}");
        assert!(lines[5].contains("held (4 samples)"), "{text}");
        assert!(lines[5].ends_with("blocked by load-high"), "{text}");
        assert_eq!(
            table(&QueueEstimate::new(NOW)),
            "no live jobs in the queue\n"
        );
    }

    /// A job is its id, or a prefix through the minutes of exactly one id
    /// (R2.3: nothing shorter, which the launch judge reads as no job).
    #[test]
    fn a_job_is_selected_by_id_or_unique_prefix() {
        let jobs = || {
            vec![
                job("20261201-100000-000000001"),
                job("20261201-100000-000000002"),
                job("20261201-110000-000000003"),
            ]
        };
        assert_eq!(
            select(jobs(), "20261201-100000-000000001").unwrap()[0].job_id,
            "20261201-100000-000000001",
            "an exact id wins"
        );
        assert_eq!(
            select(jobs(), "20261201-1100").unwrap()[0].job_id,
            "20261201-110000-000000003"
        );
        let ambiguous = select(jobs(), "20261201-1000").unwrap_err().to_string();
        assert!(ambiguous.contains("ambiguous (2 matches)"), "{ambiguous}");
        let short = select(jobs(), "20261201-11").unwrap_err().to_string();
        assert!(short.contains("no live job matches"), "{short}");
        let missing = select(jobs(), "nope").unwrap_err().to_string();
        assert!(missing.contains("no live job matches 'nope'"), "{missing}");
    }

    #[test]
    fn a_node_estimate_names_the_node_and_each_rows_basis() {
        let ctx = NodeContext::new()
            .with_local("host-me", "box")
            .with_speed("host-me", 2.0);
        let local = node_header("local", &ctx).unwrap();
        assert_eq!((local.id.as_str(), local.local), ("host-me", true));
        assert_eq!(local.speed, Some(2.0));
        let other = node_header("peer-laptop", &ctx).unwrap();
        assert_eq!(
            other,
            NodeHeader {
                id: "peer-laptop".into(),
                local: false,
                speed: None,
                profile: None,
            }
        );
        assert_eq!(header_line(&other), "node peer-laptop (not calibrated)");
        let with_profile = NodeHeader {
            profile: Some("present".into()),
            ..local
        };
        assert_eq!(
            header_line(&with_profile),
            "node host-me (this machine, profile present, speed 2.00)"
        );
        assert!(node_header(" ", &ctx).is_err());
        assert!(node_header("local", &NodeContext::new()).is_err());

        let mut node = NodeEstimate::new(0, "make", Estimate::known(3, 120_000, 120_000, None));
        node.basis = Some(blut_types::history::EstimateBasis::Calibrated);
        assert_eq!(node_row(&node, NOW)[1], "~2m (3 samples) [calibrated]");
        let json = serde_json::to_value(&node).unwrap();
        assert_eq!(json["basis"], "calibrated");
        node.basis = None;
        assert!(serde_json::to_value(&node).unwrap().get("basis").is_none());
    }

    #[test]
    fn a_profile_argument_is_a_profile_name() {
        assert_eq!(profile_arg(" away ").unwrap(), "away");
        assert_eq!(profile_arg("unknown").unwrap(), "unknown");
        assert_eq!(profile_arg("game_2").unwrap(), "game_2");
        for bad in ["", "Away", "a b", "x/y"] {
            let err = profile_arg(bad).unwrap_err().to_string();
            assert!(err.contains("lowercase letters"), "{bad:?}: {err}");
        }
        let mut node = NodeEstimate::new(0, "make", Estimate::known(3, 60_000, 60_000, None));
        node.basis = Some(blut_types::history::EstimateBasis::UnknownProfile);
        assert_eq!(node_row(&node, NOW)[1], "~1m (3 samples) [unknown_profile]");
    }
}
