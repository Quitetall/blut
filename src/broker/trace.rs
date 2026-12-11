// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue traces (0.4 scheduling track, docs/HOST_SCHEDULING.md): export the
//! ledger's events and the jobs' status logs as one trace (`blut queue trace
//! export`, schema `blut_types::trace::TRACE_SCHEMA`). Written by package
//! S3-sim; nothing here yet.

/// Whether the ledger writes `file` and `withdraw` records to
/// `events.jsonl` (`blut_types::sched::EVENT_FILE`, `EVENT_WITHDRAW`). Off
/// until S3-sim turns it on together with the readers that expect them:
/// 0.3's tests and tools count the ledger's records.
pub(crate) const RECORD_FILE_EVENTS: bool = false;
