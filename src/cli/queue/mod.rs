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

/// `blut queue` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum QueueCommand {
    /// The host queue as a table.
    Status(status::StatusArgs),
    /// A live view of the host queue.
    View(view::ViewArgs),
    /// When a queued job is likely to start and finish.
    Estimate(estimate::EstimateArgs),
    /// The run-duration history estimates are built from.
    History(history::HistoryArgs),
    /// The configured pools and their use.
    Pools(pools::PoolsArgs),
    /// Remove stale leases and tickets from the host ledger.
    Gc(gc::GcArgs),
    /// The ambient admission rules and their current readings.
    Rules(rules::RulesArgs),
    /// The configured remote hosts and their reachability.
    Hosts(hosts::HostsArgs),
    /// Resume queued and paused jobs after a reboot.
    Recover(recover::RecoverArgs),
    /// Install the user systemd oneshot that runs `queue recover` at login.
    InstallRecovery(recover::InstallRecoveryArgs),
    // 0.4 scheduling track, hidden until the release.
    /// One presence tick now.
    #[command(hide = true)]
    Tick(tick::TickArgs),
    /// Write the user timer that runs the presence tick (0.4).
    #[command(hide = true)]
    InstallTick(install_tick::InstallTickArgs),
    /// Replay a queue trace under another policy (0.4).
    #[command(hide = true)]
    Simulate(simulate::SimulateArgs),
    /// Queue traces (0.4).
    #[command(hide = true)]
    Trace {
        #[command(subcommand)]
        cmd: trace::TraceCommand,
    },
    /// Remove job directories past their `--retain` (0.4).
    #[command(hide = true)]
    PruneJobs(prune_jobs::PruneJobsArgs),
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
        QueueCommand::Tick(args) => tick::run(reg, args).await,
        QueueCommand::InstallTick(args) => install_tick::run(reg, args).await,
        QueueCommand::Simulate(args) => simulate::run(reg, args).await,
        QueueCommand::Trace { cmd } => trace::run(reg, cmd).await,
        QueueCommand::PruneJobs(args) => prune_jobs::run(reg, args).await,
    }
}
