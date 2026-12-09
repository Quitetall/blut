// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pausing and resuming jobs and nodes (#142, P142-pause). Pause records live
//! under `paths::admission_state_dir()`; a paused node's processes are frozen
//! through its systemd unit, and a node that has not started waits in
//! `wait_until_unpaused` before its process is placed. Inert until
//! P142-pause.

use crate::error::Result;
use crate::jobs::NodeScope;

/// The nodes of `_job_id` that are paused.
pub fn paused_nodes(_job_id: &str) -> Result<Vec<u32>> {
    Ok(vec![])
}

/// Whether node `_node` of `_job_id` is paused.
pub fn is_paused(_job_id: &str, _node: u32) -> bool {
    false
}

/// Wait while the node in `_scope` of job `_job_id` is paused. Returns at
/// once when nothing is paused (always, until P142-pause).
pub async fn wait_until_unpaused(_job_id: Option<&str>, _scope: Option<&NodeScope>) -> Result<()> {
    Ok(())
}

/// Pause job `_job_id`, or one node of it, with an optional reason.
pub fn pause_job(_job_id: &str, _node: Option<u32>, _reason: Option<String>) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}

/// Resume job `_job_id`, or one node of it.
pub fn unpause_job(_job_id: &str, _node: Option<u32>) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (#142)")
}
