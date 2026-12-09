// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut queue recover` and `blut queue install-recovery`: resume queued and
//! paused jobs after a reboot, and install the user systemd oneshot that does
//! it at login (general runner, #142).

/// Arguments of `blut queue recover`.
#[derive(clap::Args, Debug)]
pub(crate) struct RecoverArgs {}

/// Arguments of `blut queue install-recovery`.
#[derive(clap::Args, Debug)]
pub(crate) struct InstallRecoveryArgs {}

/// Run `blut queue recover`. Not implemented yet.
pub(crate) async fn run(
    _reg: &crate::framework::Registry,
    _args: RecoverArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}

/// Run `blut queue install-recovery`. Not implemented yet.
pub(crate) async fn install(
    _reg: &crate::framework::Registry,
    _args: InstallRecoveryArgs,
) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}
