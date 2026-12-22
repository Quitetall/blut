// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Compatibility with a pre-ledger blut: legacy `heavy` slot files and
//! the box-wide GPU lock (`scheduler.lock`).

use super::entry::{Entry, io_error, lock_file_of, lock_held, read_entries, try_lock_file};
use super::{BOX_HOLDER, LEASES, PRE_LEDGER, is_previous_boot};
use crate::error::Result;
use crate::fslock;
use crate::scheduler_lock::{self, ExclusiveLock, LockKind};
use blut_types::admission::{HoldKind, HoldReason};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

// ── Legacy `heavy` slots ───────────────────────────────────────────────────

/// A pool that mirrors legacy `heavy` slot files.
pub(super) struct LegacyPool {
    pub(super) name: String,
    dir: PathBuf,
    prefix: String,
    slots: u32,
}

impl LegacyPool {
    pub(super) fn of(
        name: &str,
        pool: &crate::config::broker::pools::PoolConfig,
    ) -> std::result::Result<Option<Self>, String> {
        Ok(pool.legacy_dir()?.map(|dir| LegacyPool {
            name: name.to_string(),
            dir,
            prefix: pool.legacy_prefix_for(name),
            slots: pool.slots,
        }))
    }

    fn slot(&self, i: u32) -> PathBuf {
        self.dir.join(format!("{}{i}", self.prefix))
    }

    /// Slot indices recorded by live leases.
    fn ours(&self, leases: &[(PathBuf, Entry)]) -> BTreeSet<u32> {
        leases
            .iter()
            .filter_map(|(_, e)| e.legacy_slots.get(&self.name))
            .flatten()
            .copied()
            .collect()
    }

    /// Slot files held by someone other than a live ledger lease.
    pub(super) fn held_outside(&self, leases: &[(PathBuf, Entry)]) -> u32 {
        let ours = self.ours(leases);
        (1..=self.slots)
            .filter(|i| !ours.contains(i) && lock_held(&self.slot(*i)))
            .count() as u32
    }

    /// Lock `n` free slot files (never ones live leases record). `None`
    /// when fewer than `n` are free; nothing stays locked then.
    pub(super) fn take(
        &self,
        n: u32,
        leases: &[(PathBuf, Entry)],
    ) -> Result<Option<Vec<(u32, fslock::Guard)>>> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        let ours = self.ours(leases);
        let mut taken = Vec::new();
        for i in (1..=self.slots).filter(|i| !ours.contains(i)) {
            if taken.len() as u32 == n {
                break;
            }
            if let Some(guard) = try_lock_file(&self.slot(i))? {
                taken.push((i, guard));
            }
        }
        Ok((taken.len() as u32 == n).then_some(taken))
    }
}

// ── The box-wide GPU lock ──────────────────────────────────────────────────

/// This process's share in the box-wide `scheduler.lock`. Every GPU lease of
/// the process holds one `Arc`; the lock is taken by the first and released
/// (or handed to another process) when the last one drops.
pub(super) struct BoxShare {
    /// The lock, when this process took it. `None` when another ledger
    /// process holds it for the host, or it was handed to this one.
    owned: Mutex<Option<ExclusiveLock>>,
}

static BOX_SHARE: Mutex<Weak<BoxShare>> = Mutex::new(Weak::new());

/// Join the host's shared hold of `scheduler.lock` (the caller holds
/// `ledger.lock`). `Err` with the hold when a pre-ledger blut has it.
pub(super) fn acquire_box_share() -> Result<std::result::Result<Arc<BoxShare>, HoldReason>> {
    let path = scheduler_lock::lock_path()?;
    let mut slot = BOX_SHARE.lock().unwrap_or_else(|p| p.into_inner());
    let share = slot.upgrade().unwrap_or_else(|| {
        let share = Arc::new(BoxShare {
            owned: Mutex::new(None),
        });
        *slot = Arc::downgrade(&share);
        share
    });
    let pre_ledger = || {
        HoldReason::new("capacity.gpu", HoldKind::Capacity)
            .with_resource("gpu")
            .with_reason(PRE_LEDGER)
    };
    match scheduler_lock::read_lock_at(&path) {
        Some(info) if scheduler_lock::holder_alive(&info) => {
            if info.holder == BOX_HOLDER {
                Ok(Ok(share))
            } else {
                Ok(Err(pre_ledger()))
            }
        }
        // Absent or stale: take it for the host.
        _ => match scheduler_lock::acquire_exclusive_at(&path, BOX_HOLDER, LockKind::Training) {
            Ok(lock) => {
                let mut owned = share.owned.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(old) = owned.replace(lock) {
                    // Its file is gone; never let its Drop touch the new one.
                    scheduler_lock::disarm(old);
                }
                drop(owned);
                Ok(Ok(share))
            }
            Err(e) => {
                tracing::debug!("host ledger: scheduler.lock: {e}");
                Ok(Err(pre_ledger()))
            }
        },
    }
}

/// Drop one GPU lease's share (the caller holds `ledger.lock`). The last
/// share of the process releases the lock when it names this process: to
/// another process that still holds a ledger GPU lease, else by removing it.
pub(super) fn release_box_share(share: Arc<BoxShare>, dir: &Path) {
    let slot = BOX_SHARE.lock().unwrap_or_else(|p| p.into_inner());
    if Arc::strong_count(&share) > 1 {
        return;
    }
    let owned = share.owned.lock().unwrap_or_else(|p| p.into_inner()).take();
    drop(share);
    drop(slot);
    let Ok(path) = scheduler_lock::lock_path() else {
        drop(owned);
        return;
    };
    let me = std::process::id();
    if !scheduler_lock::read_lock_at(&path).is_some_and(|info| info.pid == me) {
        if let Some(lock) = owned {
            scheduler_lock::disarm(lock);
        }
        return;
    }
    let boot = crate::host_identity::boot_id();
    let heir = read_entries(&dir.join(LEASES))
        .into_iter()
        .filter(|(path, e)| {
            e.pid != me
                && !e.gpu_devices.is_empty()
                && !is_previous_boot(e.boot_id.as_deref(), boot.as_deref())
                && lock_held(&lock_file_of(path))
        })
        .map(|(_, e)| e.pid)
        .next();
    let released = match (heir, owned) {
        (Some(pid), Some(lock)) => scheduler_lock::hand_off(lock, pid),
        (Some(pid), None) => scheduler_lock::hand_off_at(&path, me, pid).map(|_| ()),
        (None, Some(lock)) => {
            drop(lock);
            Ok(())
        }
        (None, None) => scheduler_lock::remove_if_holder_at(&path, me).map(|_| ()),
    };
    if let Err(e) = released {
        tracing::warn!("host ledger: release scheduler.lock: {e}");
    }
}
