// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The presence tick (0.4 scheduling track, docs/HOST_SCHEDULING.md): the
//! periodic check that freezes `--freezable` nodes while the owner is
//! present under CPU pressure and thaws them when they leave. It runs from
//! launch processes and from a user timer (`blut queue tick`); there is no
//! daemon. Written by package S2c-tick-freeze; in this build there is no
//! ticker and recovery has nothing to do.

use std::path::Path;

use crate::config::broker::BrokerConfig;

/// Keeps the in-process ticker running while held; dropping it stops it.
#[derive(Debug)]
#[non_exhaustive]
pub(crate) struct TickerGuard;

/// Start the in-process ticker for this launch, when `[presence]` asks for
/// one. `None` in this build.
pub(crate) fn ticker_guard(_cfg: &BrokerConfig) -> Option<TickerGuard> {
    None
}

/// Drop the presence state a reboot made stale (`queue recover`). A no-op in
/// this build.
pub(crate) fn on_recover(_dir: &Path) {}
