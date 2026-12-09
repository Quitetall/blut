// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The host queue view (#145, P145-reader): one [`QueueSnapshot`] of every
//! job the host ledger knows, read by `blut queue status`, the TUI and the
//! blut-web sidecar. Empty until the ledger and reader packages fill it.

use blut_types::queue::QueueSnapshot;

use crate::error::Result;

/// The current queue snapshot of this host.
pub fn snapshot() -> Result<QueueSnapshot> {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    Ok(QueueSnapshot::empty(
        crate::host_identity::hostname(),
        now_ms,
    ))
}
