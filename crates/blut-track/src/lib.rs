// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut-track`: the tracker sidecar (EX-sinks-core).
//!
//! The engine records runs in its own files and never opens a socket (ADR
//! 0034, 0083). This sidecar reads those files and mirrors each run to the
//! trackers `track.toml` routes it to. A tracker is a mirror, never the
//! record: what BLUT decides is decided from its own ledgers.
//!
//! - [`source`] reads `run-ledger.jsonl`, `exp-ledger.jsonl` and each job's
//!   `track/{metrics,params}.jsonl`.
//! - [`tail`] is one poll: route, open, link, send, close.
//! - [`sinks`] holds the trackers and [`sinks::deliver`], the one custody
//!   check every request passes.
//! - [`state`] is `track-state.json`, the cursors.
//! - [`config`] is `track.toml`.

pub mod config;
pub mod sinks;
pub mod source;
pub mod state;
pub mod tail;

pub use config::TrackConfig;
pub use tail::{PollOptions, PollReport, Poller};
