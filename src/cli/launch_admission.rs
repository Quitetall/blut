// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch-wide admission every local launch takes before it writes
//! anything for its job: the tenant's RAM reservation, then the scheduler
//! lock. Shared by `recipe run`, `plan run`, `plan resume` and `hpo run`;
//! each caller formats the errors in its own words.
//!
//! When the host ledger is active (general runner, #138) the scheduler lock is
//! not taken: GPU exclusivity then comes from each node's ledger lease.
//!
//! With the ledger active, a launch also starts the 0.4 scheduling hooks
//! (docs/HOST_SCHEDULING.md): a supersede tag marks the earlier generations
//! under `ledger.lock` and cancels the running ones, and `[presence]` may
//! start the in-process presence ticker. Both are inert in this build.
//! The cancel runs on a thread of its own, and the launch waits for it
//! before it ends ([`SupersedeCancel`]).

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
    /// The job the launch runs.
    pub(super) job_id: &'a str,
    pub(super) launch: &'a LaunchOptions,
}

/// What a launch holds while it runs. Dropping it releases them.
pub(super) struct LaunchGuards {
    pub(super) reservation: Option<TenantQuotaReservation>,
    pub(super) lock: Option<ExclusiveLock>,
    /// The in-process presence ticker, while `[presence]` runs one.
    pub(super) ticker: Option<crate::broker::presence_tick::TickerGuard>,
    /// The cancel of the jobs this launch supersedes. Dropping it waits for
    /// that cancel to finish.
    pub(super) supersede: Option<SupersedeCancel>,
}

/// How long a launch waits, per victim, for the cancel of the jobs it
/// supersedes when it ends: `jobs::cancel_job` gives a victim's driver 10 s
/// after SIGTERM and 5 s after SIGKILL, its trainer group 10 s, and its
/// units 30 s to stop.
const SUPERSEDE_WAIT_PER_VICTIM: std::time::Duration = std::time::Duration::from_secs(60);

/// The cancel of the jobs a launch supersedes, on a `blut-supersede` thread
/// with a runtime of its own. Dropping it waits until that cancel has
/// finished, for at most [`SUPERSEDE_WAIT_PER_VICTIM`] per victim.
///
/// The cancel used to be a task on the launch's own runtime. A launch whose
/// job ended first (a quick job, or one that failed) took that task down
/// with its runtime: the running victim's driver had its SIGTERM, but the
/// units its stages left were never stopped, and the later victims were
/// never cancelled or told why.
pub(super) struct SupersedeCancel {
    /// Disconnects when the thread ends, however it ends.
    finished: std::sync::mpsc::Receiver<()>,
    victims: usize,
}

impl SupersedeCancel {
    /// Cancel `victims` on a new thread. `None`, logged, when the thread
    /// cannot start: the markers alone then withdraw the waiting victims.
    fn start(victims: Vec<String>, by_job: String) -> Option<Self> {
        let count = victims.len();
        let (done, finished) = std::sync::mpsc::channel::<()>();
        let spawned = std::thread::Builder::new()
            .name("blut-supersede".to_string())
            .spawn(move || {
                let _done = done;
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => {
                        runtime.block_on(crate::broker::supersede::cancel_victims(victims, by_job))
                    }
                    Err(e) => tracing::warn!(
                        "supersede: no runtime to cancel {victims:?} (superseded by {by_job}): {e}"
                    ),
                }
            });
        match spawned {
            Ok(_) => Some(Self {
                finished,
                victims: count,
            }),
            Err(e) => {
                tracing::warn!("supersede: cannot start the cancel thread: {e}");
                None
            }
        }
    }
}

impl Drop for SupersedeCancel {
    fn drop(&mut self) {
        let victims = u32::try_from(self.victims).unwrap_or(u32::MAX);
        let bound = SUPERSEDE_WAIT_PER_VICTIM.saturating_mul(victims);
        if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = self.finished.recv_timeout(bound) {
            tracing::warn!(
                "supersede: the cancel of {} job(s) is still running after {bound:?}; \
                 the launch ends without it",
                self.victims
            );
        }
    }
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
            ticker: None,
            supersede: None,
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
    let (ticker, supersede) = if req.launch.gpu_via_ledger {
        sched_hooks(req.job_id, req.launch)
    } else {
        (None, None)
    };
    Ok(LaunchGuards {
        reservation: Some(reservation),
        lock,
        ticker,
        supersede,
    })
}

/// The 0.4 scheduling hooks of a launch on the ledger: mark what its
/// supersede tag replaces (sync, under `ledger.lock`), cancel the victims
/// outside the lock on a thread of their own ([`SupersedeCancel`], which the
/// launch waits for when it ends), and start the presence ticker. Never
/// blocks on the runtime. Failures are logged: they never refuse the launch.
fn sched_hooks(
    job_id: &str,
    launch: &LaunchOptions,
) -> (
    Option<crate::broker::presence_tick::TickerGuard>,
    Option<SupersedeCancel>,
) {
    let cfg = match crate::config::broker::load() {
        Ok(cfg) => cfg,
        Err(e) => {
            tracing::warn!("scheduling hooks of {job_id}: {e}");
            return (None, None);
        }
    };
    let mut supersede = None;
    if launch.ticket_meta.supersede.is_some() {
        let marked = crate::broker::ledger::with_ledger_lock(|dir| {
            crate::broker::supersede::mark(dir, &launch.ticket_meta, job_id, cfg.queue.supersede())
        });
        match marked {
            Ok(victims) if !victims.is_empty() => {
                supersede = SupersedeCancel::start(victims, job_id.to_string());
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("supersede marks of {job_id}: {e}"),
        }
    }
    (crate::broker::presence_tick::ticker_guard(&cfg), supersede)
}
