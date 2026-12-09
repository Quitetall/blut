// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut pause` and `blut unpause` (general runner, #142, P142-pause).
//!
//! Like `blut cancel`, neither applies RBAC: they act on this user's own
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
}

/// Arguments of `blut unpause`.
#[derive(clap::Args, Debug)]
pub(crate) struct UnpauseArgs {
    /// The job to resume.
    pub job: String,
    /// Resume only this node.
    #[arg(long)]
    pub node: Option<u32>,
}

fn join<T: ToString>(items: &[T]) -> String {
    items
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Run `blut pause`: freeze the job's (or one node's) running units and hold
/// its waiting nodes.
pub(crate) fn pause(args: PauseArgs) -> anyhow::Result<()> {
    let job = crate::jobs::resolve_job_id(&args.job)?;
    let report = crate::pause::pause_job_report(&job, args.node, args.reason)?;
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
             running, and a process it starts waits until `blut unpause {job}`"
        );
    }
    Ok(())
}

/// Run `blut unpause`: thaw the job's (or one node's) units, then let its
/// waiting nodes go.
pub(crate) fn unpause(args: UnpauseArgs) -> anyhow::Result<()> {
    let job = crate::jobs::resolve_job_id(&args.job)?;
    let report = crate::pause::unpause_job_report(&job, args.node)?;
    println!("unpaused {job}: node(s) {}", join(&report.nodes));
    if !report.thawed.is_empty() {
        println!("thawed {}", join(&report.thawed));
    }
    Ok(())
}
