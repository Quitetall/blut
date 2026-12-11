// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Presence (0.4 scheduling track, docs/HOST_SCHEDULING.md, `[presence]`):
//! whether the owner is at the machine, and the holds that keeps on the
//! classes that wait for them to leave. Written by package
//! S2b-presence-state; in this build nothing is held and there is no view.
//!
//! The contract:
//! - [`envelope_holds`] skips nested tickets (their parent holds the lease);
//! - [`view`] is read-only: it reads `presence.json` and
//!   `presence_override.json` only. No probes, no `loginctl`, no
//!   `readings.json` refresh, no lock waits, and nothing created. It returns
//!   `None` when `[presence]` is absent.

use std::path::Path;

use blut_types::admission::HoldReason;
use blut_types::sched::PresenceView;

use super::queue_policy::{LeaseView, Waiting};
use crate::config::broker::BrokerConfig;

/// The presence holds of `t` at `now_ms`, given the live `leases`. Empty in
/// this build.
pub(crate) fn envelope_holds(
    _dir: &Path,
    _cfg: &BrokerConfig,
    _t: &Waiting,
    _leases: &[LeaseView],
    _now_ms: u64,
) -> Vec<HoldReason> {
    Vec::new()
}

/// Presence as the queue views show it. `None` in this build.
pub(crate) fn view(_dir: &Path, _cfg: &BrokerConfig) -> Option<PresenceView> {
    None
}
