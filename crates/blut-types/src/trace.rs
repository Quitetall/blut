// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Queue traces and queue simulations (docs/HOST_SCHEDULING.md): the
//! records `blut queue trace export` writes and `blut queue simulate`
//! replays. Only the schema tags are fixed here; package S3-sim writes the
//! types.

/// Schema tag of an exported queue trace.
pub const TRACE_SCHEMA: &str = "blut.trace/v1";

/// Schema tag of a queue simulation report.
pub const SIM_SCHEMA: &str = "blut.queue-sim/v1";
