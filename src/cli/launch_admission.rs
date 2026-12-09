// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch-wide admission every local launch takes before it writes
//! anything for its job: the tenant's RAM reservation, then the scheduler
//! lock. Shared by `recipe run`, `plan run`, `plan resume` and `hpo run`;
//! each caller formats the errors in its own words.
//!
//! When the host ledger is active (general runner, #138) the scheduler lock is
//! not taken: GPU exclusivity then comes from each node's ledger lease.

use crate::broker::Footprint;
use crate::broker::tenant_quota::{TenantAdmission, TenantQuotaReservation};
use crate::scheduler_lock::{self, ExclusiveLock, LockKind};

use super::launch_options::LaunchOptions;

/// One launch's admission request.
pub(super) struct LaunchLockRequest<'a> {
    /// Whether the job's stages run on this machine (not a cloud launch).
    pub(super) runs_here: bool,
    pub(super) tenant_admission: &'a TenantAdmission,
    pub(super) footprint: &'a Footprint,
    /// The GPU the job is pinned to, for a per-device lock.
    pub(super) device_index: Option<usize>,
    /// Who holds the lock (`blut-recipe:<job>`, ...).
    pub(super) holder: String,
    pub(super) launch: &'a LaunchOptions,
}

/// What a launch holds while it runs. Dropping it releases both.
pub(super) struct LaunchGuards {
    pub(super) reservation: Option<TenantQuotaReservation>,
    pub(super) lock: Option<ExclusiveLock>,
}

/// Why a launch was not admitted. The text is the underlying error's.
#[derive(Debug)]
pub(super) enum LaunchLockError {
    /// The tenant's RAM reservation was refused.
    Admission(String),
    /// The scheduler lock is held.
    Lock(String),
}

/// Reserve the tenant's share, then take the scheduler lock (per device when
/// the job is pinned to one). A launch that does not run here takes neither.
pub(super) fn reserve_and_lock(
    req: LaunchLockRequest<'_>,
) -> Result<LaunchGuards, LaunchLockError> {
    if !req.runs_here {
        return Ok(LaunchGuards {
            reservation: None,
            lock: None,
        });
    }
    let reservation = req
        .tenant_admission
        .reserve(req.footprint, crate::broker::admission::DEFAULT_FLOOR_GIB)
        .map_err(|reason| LaunchLockError::Admission(reason.to_string()))?;
    let lock = if req.launch.gpu_via_ledger {
        None
    } else {
        Some(
            match req.device_index {
                Some(dev) => {
                    scheduler_lock::acquire_exclusive_device(dev, req.holder, LockKind::Training)
                }
                None => scheduler_lock::acquire_exclusive(req.holder, LockKind::Training),
            }
            .map_err(|error| LaunchLockError::Lock(error.to_string()))?,
        )
    };
    Ok(LaunchGuards {
        reservation: Some(reservation),
        lock,
    })
}
