// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue recover` and `blut queue install-recovery`: resume queued and
//! paused jobs after a reboot, and install the user systemd oneshot that does
//! it when the user manager starts (general runner, #142; see
//! [`crate::broker::recover`]).

use anyhow::{Context, anyhow, bail};

use crate::broker::recover::{self, SystemdRun};

/// Arguments of `blut queue recover`.
#[derive(clap::Args, Debug)]
pub(crate) struct RecoverArgs {
    /// Print what would be done without failing or relaunching anything.
    #[arg(long)]
    dry_run: bool,
    /// Print the decisions as JSON.
    #[arg(long)]
    json: bool,
}

/// Arguments of `blut queue install-recovery`.
#[derive(clap::Args, Debug)]
pub(crate) struct InstallRecoveryArgs {
    /// Print the unit written as JSON.
    #[arg(long)]
    json: bool,
}

/// Run `blut queue recover`: decide what to do with every job a reboot
/// interrupted and, unless `--dry-run`, do it. Fails when a job could not be
/// failed or relaunched, after trying every job.
pub(crate) async fn run(reg: &crate::framework::Catalog, args: RecoverArgs) -> anyhow::Result<()> {
    let env = recover::relaunch_environment(|name| std::env::var_os(name))?;
    let plans = recover::plan_recovery(reg, &env).map_err(|e| anyhow!("queue recover: {e:#}"))?;
    if args.json {
        let boot = crate::host_identity::boot_id();
        let report = recover::report_json(&plans, boot.as_deref(), args.dry_run);
        crate::cli::json_out::emit_tagged(&report)?;
    } else {
        print!("{}", recover::report_text(&plans, args.dry_run));
    }
    if args.dry_run {
        return Ok(());
    }
    let applied = recover::apply(&plans, &SystemdRun);
    let failures: Vec<String> = applied
        .iter()
        .filter_map(|a| {
            a.result
                .as_ref()
                .err()
                .map(|e| format!("{}: {e}", a.job_id))
        })
        .collect();
    if !failures.is_empty() {
        bail!("queue recover: {}", failures.join("; "));
    }
    Ok(())
}

/// Run `blut queue install-recovery`: write the user unit, and say how to
/// enable it. It never enables the unit and never runs `loginctl`.
pub(crate) async fn install(
    _reg: &crate::framework::Catalog,
    args: InstallRecoveryArgs,
) -> anyhow::Result<()> {
    let binary = std::env::current_exe().context("resolve this binary's path")?;
    let env = recover::state_environment(|name| std::env::var_os(name))?;
    let path = recover::install_recovery_unit(&binary, &env)
        .map_err(|e| anyhow!("queue install-recovery: {e:#}"))?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.queue-install-recovery-result/v1",
            serde_json::json!({ "unit": recover::RECOVERY_UNIT, "path": path, "enabled": false }),
        );
    }
    println!("wrote {}", path.display());
    println!(
        "enable it:  systemctl --user daemon-reload && systemctl --user enable {}",
        recover::RECOVERY_UNIT
    );
    println!(
        "it runs when your user manager starts (at login). To run it at boot, before you \
         log in, lingering must be on: loginctl enable-linger $USER"
    );
    Ok(())
}
