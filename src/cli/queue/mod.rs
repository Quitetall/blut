// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue`: the host queue (general runner, #138-#145). Each
//! subcommand lives in its own file, owned by the package that implements it;
//! this file only dispatches.

mod estimate;
mod gc;
mod history;
mod hosts;
mod pools;
mod recover;
mod rules;
mod status;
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
}

/// Run one `blut queue` subcommand.
pub(crate) async fn run(reg: &crate::framework::Registry, cmd: QueueCommand) -> anyhow::Result<()> {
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
    }
}
