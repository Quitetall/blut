// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut pause` and `blut resume` (general runner, #142, P142-pause).
//!
//! Like `blut cancel`, a whole-job pause or resume reaches the job's nested
//! launches (one level down), and neither applies RBAC: they act on this user's own
//! jobs on this host.

/// Arguments of `blut pause`.
#[derive(clap::Args, Debug)]
pub(crate) struct PauseArgs {
    /// The job to pause.
    pub job: String,
    /// Pause only this node.
    #[arg(long)]
    pub node: Option<u32>,
    /// Why, shown in queue views.
    #[arg(long)]
    pub reason: Option<String>,
    /// Print what was paused as JSON.
    #[arg(long)]
    pub json: bool,
}

/// Arguments of `blut resume`.
#[derive(clap::Args, Debug)]
pub(crate) struct ResumeArgs {
    /// The job to resume.
    pub job: String,
    /// Resume only this node.
    #[arg(long)]
    pub node: Option<u32>,
    /// Print what was resumed as JSON.
    #[arg(long)]
    pub json: bool,
}

fn join<T: ToString>(items: &[T]) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Print what pausing `job` did.
fn print_pause(job: &str, report: &crate::pause::PauseReport) {
    if !report.paused.is_empty() {
        println!("paused {job}: node(s) {}", join(&report.paused));
    }
    if !report.already.is_empty() {
        println!("{job}: node(s) {} already paused", join(&report.already));
    }
    if !report.frozen.is_empty() {
        println!("froze {}", join(&report.frozen));
    }
    for node in &report.unfrozen_running {
        eprintln!(
            "warning: node {node} of {job} runs without a systemd unit to freeze; it keeps \
             running, and a process it starts waits until `blut resume {job}`"
        );
    }
}

/// Print what unpausing `job` did.
fn print_unpause(job: &str, report: &crate::pause::UnpauseReport) {
    println!("resumed {job}: node(s) {}", join(&report.nodes));
    if !report.thawed.is_empty() {
        println!("thawed {}", join(&report.thawed));
    }
}

/// Run `blut pause`: freeze the job's (or one node's) running units and hold
/// its waiting nodes. A whole-job pause also pauses each nested launch
/// under the job, one level down, with origin `cascade`; `--node` does not.
pub(crate) fn pause(args: PauseArgs) -> anyhow::Result<()> {
    let job = crate::jobs::resolve_job_id(&args.job)?;
    let report = crate::pause::pause_job_report(&job, args.node, args.reason.clone())?;
    if !args.json {
        print_pause(&job, &report);
    }
    let mut nested = Vec::new();
    if args.node.is_none() {
        for (child, result) in crate::pause::pause_children(&job, args.reason) {
            match result {
                Ok(report) => {
                    if !args.json {
                        println!("nested {child} of {job}:");
                        print_pause(&child, &report);
                    }
                    nested.push(serde_json::json!({ "job": child, "report": report }));
                }
                Err(e) => eprintln!("warning: could not pause {child}, nested under {job}: {e:#}"),
            }
        }
    }
    if args.json {
        super::json_out::emit(
            PAUSE_SCHEMA,
            serde_json::json!({ "job": job, "report": report, "nested": nested }),
        )?;
    }
    Ok(())
}

/// `blut pause --json`.
const PAUSE_SCHEMA: &str = "blut.pause-result/v1";
/// `blut resume --json`.
const RESUME_SCHEMA: &str = "blut.resume-result/v1";

/// Run `blut resume`: thaw the job's (or one node's) units, then let its
/// waiting nodes go. A whole-job resume also resumes the nested launches
/// its pause cascaded to; a nested job its own user paused stays paused.
/// `--node` does not cascade.
pub(crate) fn resume(args: ResumeArgs) -> anyhow::Result<()> {
    let job = crate::jobs::resolve_job_id(&args.job)?;
    let report = crate::pause::unpause_job_report(&job, args.node)?;
    if !args.json {
        print_unpause(&job, &report);
    }
    let mut nested = Vec::new();
    if args.node.is_none() {
        for (child, result) in crate::pause::unpause_children(&job) {
            match result {
                Ok(report) => {
                    if !report.nodes.is_empty() && !args.json {
                        println!("nested {child} of {job}:");
                        print_unpause(&child, &report);
                    }
                    let still = crate::pause::paused_nodes(&child).unwrap_or_default();
                    nested.push(serde_json::json!({
                        "job": child,
                        "report": report,
                        "still_paused": still,
                    }));
                    if !still.is_empty() && !args.json {
                        println!(
                            "nested {child} of {job}: node(s) {} stay paused (paused by its own \
                             user; `blut resume {child}` resumes them)",
                            join(&still)
                        );
                    }
                }
                Err(e) => {
                    eprintln!("warning: could not resume {child}, nested under {job}: {e:#}")
                }
            }
        }
    }
    if args.json {
        super::json_out::emit(
            RESUME_SCHEMA,
            serde_json::json!({ "job": job, "report": report, "nested": nested }),
        )?;
    }
    Ok(())
}
