// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut exp …` (docs/EXPERIMENTS.md §5).
//!
//! `exp` means champion/challenger experiments, plus `exp ledger`, the
//! append-only record of runs that results cite. Each verb lives in a file of
//! the package that writes it.

use anyhow::Result;

use crate::framework::Catalog;

mod alias;
mod arm;
mod arm_sweep;
mod board;
mod champion;
mod champion_set;
mod champion_show;
mod init;
mod link;
mod submit;
mod trial;
mod trial_plan;
mod trial_run;
mod try_arm;
mod verdict;
pub(crate) mod watch;

/// The verbs of `blut exp`.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ExpCommand {
    /// Read and curate the run ledger: tiers, citations, arm comparisons.
    Ledger {
        #[command(subcommand)]
        cmd: super::LedgerCommand,
    },
    /// Declare an experiment.
    #[command(hide = true)]
    Init(init::InitArgs),
    /// Make and manage arms.
    #[command(hide = true)]
    Arm {
        #[command(subcommand)]
        cmd: arm::ArmCommand,
    },
    /// Queue the trials of arms.
    #[command(hide = true)]
    Submit(submit::SubmitArgs),
    /// Approve queued trials.
    #[command(hide = true)]
    Approve(submit::ApproveArgs),
    /// Cancel queued and running trials.
    #[command(hide = true)]
    Cancel(submit::CancelArgs),
    /// Start no new trials.
    #[command(hide = true)]
    Pause(submit::PauseArgs),
    /// Start trials again.
    #[command(hide = true)]
    Unpause(submit::UnpauseArgs),
    /// Drive trials that lost their driver.
    #[command(hide = true)]
    Resume(submit::ResumeArgs),
    /// Plan and run one trial.
    #[command(hide = true)]
    Trial {
        #[command(subcommand)]
        cmd: trial::TrialCommand,
    },
    /// Set and show the champion.
    #[command(hide = true)]
    Champion {
        #[command(subcommand)]
        cmd: champion::ChampionCommand,
    },
    /// Show how to use an arm's model, or the champion.
    #[command(hide = true)]
    Use(alias::UseArgs),
    /// Make an arm the champion.
    #[command(hide = true)]
    Promote(alias::PromoteArgs),
    /// Reject an arm after its verdict.
    #[command(hide = true)]
    Reject(alias::RejectArgs),
    /// Go back to the previous champion.
    #[command(hide = true)]
    Rollback(alias::RollbackArgs),
    /// Record champion moves made outside `blut exp`.
    #[command(hide = true)]
    Reconcile(alias::ReconcileArgs),
    /// Print the model card of an arm or the champion.
    #[command(hide = true)]
    Card(alias::CardArgs),
    /// Print or recompute an arm's verdict.
    ///
    /// The experiment-level comparison: an arm against the champion on the
    /// experiment's benchmark suite, decided under its metric policy. To look
    /// at two runs by job id, use `blut compare`; for a recipe's two newest
    /// runs, `blut compare --by recipe`.
    #[command(hide = true)]
    Verdict(verdict::VerdictArgs),
    /// Record the scorecard of an eval job.
    #[command(hide = true)]
    Score(verdict::ScoreArgs),
    /// Show an experiment: its champion, its arms and their verdicts.
    #[command(hide = true)]
    Board(board::BoardArgs),
    /// List experiments.
    #[command(hide = true)]
    List(board::ListArgs),
    /// Print the training curves of an arm beside the champion's.
    #[command(hide = true)]
    Curves(board::CurvesArgs),
    /// Record where a tracker mirrors a run.
    #[command(hide = true)]
    Link(link::LinkArgs),
    /// Follow live trials.
    #[command(hide = true)]
    Watch(watch::WatchArgs),
    /// Take a script from file to verdict in one command.
    #[command(hide = true)]
    Try(try_arm::TryArgs),
}

/// The `blut exp arm` verbs whose flags parse only when they run, each as a
/// command named after its verb, for tests that walk every command.
#[cfg(test)]
pub(crate) fn deferred_arm_commands() -> Vec<clap::Command> {
    let mut commands = arm::deferred_commands();
    commands.extend(arm_sweep::deferred_commands());
    commands
}

/// Run one `blut exp` command.
pub(crate) async fn run(reg: &Catalog, cmd: ExpCommand) -> Result<()> {
    match cmd {
        ExpCommand::Ledger { cmd } => super::run_ledger_cmd(cmd),
        ExpCommand::Init(args) => init::run(reg, args).await,
        ExpCommand::Arm { cmd } => arm::run(reg, cmd).await,
        ExpCommand::Submit(args) => submit::run_submit(reg, args).await,
        ExpCommand::Approve(args) => submit::run_approve(reg, args).await,
        ExpCommand::Cancel(args) => submit::run_cancel(reg, args).await,
        ExpCommand::Pause(args) => submit::run_pause(reg, args).await,
        ExpCommand::Unpause(args) => submit::run_unpause(reg, args).await,
        ExpCommand::Resume(args) => submit::run_resume(reg, args).await,
        ExpCommand::Trial { cmd } => trial::run(reg, cmd).await,
        ExpCommand::Champion { cmd } => champion::run(reg, cmd).await,
        ExpCommand::Use(args) => alias::run_use(reg, args).await,
        ExpCommand::Promote(args) => alias::run_promote(reg, args).await,
        ExpCommand::Reject(args) => alias::run_reject(reg, args).await,
        ExpCommand::Rollback(args) => alias::run_rollback(reg, args).await,
        ExpCommand::Reconcile(args) => alias::run_reconcile(reg, args).await,
        ExpCommand::Card(args) => alias::run_card(reg, args).await,
        ExpCommand::Verdict(args) => verdict::run_verdict(reg, args).await,
        ExpCommand::Score(args) => verdict::run_score(reg, args).await,
        ExpCommand::Board(args) => board::run_board(reg, args).await,
        ExpCommand::List(args) => board::run_list(reg, args).await,
        ExpCommand::Curves(args) => board::run_curves(reg, args).await,
        ExpCommand::Link(args) => link::run(reg, args).await,
        ExpCommand::Watch(args) => watch::run(reg, args).await,
        ExpCommand::Try(args) => try_arm::run(reg, args).await,
    }
}
