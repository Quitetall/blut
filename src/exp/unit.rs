// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Starts a trial's driver as a transient systemd user unit. Written by
//! package EX-launch.

use blut_types::admission::QueueClass;

/// What [`spawn_driver`] did.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-submit, EX-driver
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpawnResult {
    /// The driver runs as this unit.
    Spawned {
        /// The unit's name.
        unit: String,
    },
    /// The trial already has a driver. Nothing was started.
    AlreadyLive {
        /// The unit's name.
        unit: String,
    },
}

/// Start the driver of `trial_id`, in the slice of `class`. systemd starts it
/// again up to `attempts` times when it could record nothing.
#[allow(dead_code)] // read by EX-submit, EX-driver
pub(crate) fn spawn_driver(
    _exp: &str,
    _trial_id: &str,
    _attempts: u32,
    _class: QueueClass,
) -> anyhow::Result<SpawnResult> {
    anyhow::bail!("not implemented (EX-launch)")
}
