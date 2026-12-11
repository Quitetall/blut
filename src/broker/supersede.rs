// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Supersede (0.4 scheduling track, docs/HOST_SCHEDULING.md,
//! `[queue.supersede]`): a ticket filed with a later generation of a
//! supersede key withdraws the waiting tickets, and cancels the running
//! jobs, of earlier generations. Written by package S3-supersede; in this
//! build nothing is marked, withdrawn or cancelled.

use std::path::Path;

use blut_types::queue::QueueEntry;
use blut_types::sched::{SupersedeTag, TicketMeta};

use super::queue_policy::Waiting;
use crate::config::broker::policy::SupersedeConfig;
use crate::error::Result;

/// Mark the earlier generations of `meta`'s key superseded by `job` (sync,
/// called under `ledger.lock`): write the markers and the events. Returns the
/// running jobs to cancel. Writes nothing and returns none in this build.
pub(crate) fn mark(
    _dir: &Path,
    _meta: &TicketMeta,
    _job: &str,
    _cfg: &SupersedeConfig,
) -> Result<Vec<String>> {
    Ok(Vec::new())
}

/// Why `t` is superseded, when it is: its ticket is then withdrawn. `None`
/// in this build.
pub(crate) fn check(_dir: &Path, _t: &Waiting) -> Option<String> {
    None
}

/// The jobs among `entries` that `tag` supersedes (pure). None in this
/// build.
#[allow(dead_code)] // read by S3-supersede
pub(crate) fn victims(
    _entries: &[QueueEntry],
    _tag: &SupersedeTag,
    _cfg: &SupersedeConfig,
) -> Vec<String> {
    Vec::new()
}

/// Cancel `victims`, recording `CancelOrigin::Supersede { by_job }` first.
/// A no-op in this build.
pub(crate) async fn cancel_victims(_victims: Vec<String>, _by_job: String) {}
