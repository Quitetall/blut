// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `--after JOB` (0.4 scheduling track, docs/HOST_SCHEDULING.md): a ticket
//! waits, holding its place, until the jobs it names have finished. Written
//! by package S3-after; in this build nothing waits.

use blut_types::admission::HoldReason;
use blut_types::sched::TicketMeta;

/// The `Dependency` holds of a ticket carrying `meta` at `now_ms`; `Err`
/// refuses it (a job it waits for failed). Never holds in this build.
pub(crate) fn holds(_meta: &TicketMeta, _now_ms: u64) -> Result<Vec<HoldReason>, String> {
    Ok(Vec::new())
}
