// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue`: the host queue (general runner, #138-#145). Each
//! subcommand lives in its own file, owned by the package that implements it;
//! this file only dispatches.

mod estimate;
mod gc;
mod history;
mod hosts;
mod install_tick;
mod outside;
mod place;
mod pools;
mod prune_jobs;
mod recover;
mod rules;
mod simulate;
mod status;
mod tick;
mod trace;
mod view;

/// `blut queue` subcommands. `tick`, `install-tick` and `prune-jobs` are the
/// timer's plumbing and `outside` the slot wrappers'; they stay hidden.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum QueueCommand {
    /// Show the queue as a table: each job and node, its state and holder.
    Status(status::StatusArgs),
    /// Watch the queue live.
    View(view::ViewArgs),
    /// Estimate when a queued job will start and finish.
    Estimate(estimate::EstimateArgs),
    /// Show the run durations that estimates are built from.
    History(history::HistoryArgs),
    /// Show the configured pools and how much of each is in use.
    Pools(pools::PoolsArgs),
    /// Remove stale leases and tickets from the queue's records.
    Gc(gc::GcArgs),
    /// Show the admission rules and what each reads now.
    Rules(rules::RulesArgs),
    /// Show the configured remote hosts and whether each is reachable.
    Hosts(hosts::HostsArgs),
    /// Restart queued and paused jobs after a reboot.
    Recover(recover::RecoverArgs),
    /// Install the login service that runs `queue recover`.
    InstallRecovery(recover::InstallRecoveryArgs),
    /// List or forget the memory each recipe step was measured to need.
    Footprint {
        #[command(subcommand)]
        cmd: super::FootprintCommand,
    },
    /// Run one presence and admission tick now.
    #[command(hide = true)]
    Tick(tick::TickArgs),
    /// Write the user timer that runs the tick.
    #[command(hide = true)]
    InstallTick(install_tick::InstallTickArgs),
    /// Replay a recorded queue trace under another policy.
    Simulate(simulate::SimulateArgs),
    /// Export the queue's history as a trace for `queue simulate`.
    Trace {
        #[command(subcommand)]
        cmd: trace::TraceCommand,
    },
    /// Remove job directories past their `--retain`.
    #[command(hide = true)]
    PruneJobs(prune_jobs::PruneJobsArgs),
    /// Note or list the jobs the slot wrappers run outside the queue.
    #[command(hide = true)]
    Outside {
        #[command(subcommand)]
        cmd: outside::OutsideCommand,
    },
}

/// Run one `blut queue` subcommand.
pub(crate) async fn run(reg: &crate::framework::Catalog, cmd: QueueCommand) -> anyhow::Result<()> {
    match cmd {
        QueueCommand::Status(args) => status::run(reg, args).await,
        QueueCommand::View(args) => view::run(reg, args).await,
        QueueCommand::Estimate(args) => estimate::run(reg, args).await,
        QueueCommand::History(args) => history::run(reg, args).await,
        QueueCommand::Pools(args) => pools::run(reg, args).await,
        QueueCommand::Gc(args) => gc::run(reg, args).await,
        QueueCommand::Rules(args) => rules::run(reg, args).await,
        QueueCommand::Hosts(args) => hosts::run(reg, args).await,
        QueueCommand::Recover(args) => recover::run(reg, args).await,
        QueueCommand::InstallRecovery(args) => recover::install(reg, args).await,
        QueueCommand::Footprint { cmd } => super::run_footprint_cmd(cmd),
        QueueCommand::Tick(args) => tick::run(reg, args).await,
        QueueCommand::InstallTick(args) => install_tick::run(reg, args).await,
        QueueCommand::Simulate(args) => simulate::run(reg, args).await,
        QueueCommand::Trace { cmd } => trace::run(reg, cmd).await,
        QueueCommand::PruneJobs(args) => prune_jobs::run(reg, args).await,
        QueueCommand::Outside { cmd } => outside::run(cmd),
    }
}
