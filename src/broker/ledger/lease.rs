// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A held lease: what it releases when it ends.

use super::entry::{Entry, append_event, lock_file_of, now_ms, stem};
use super::legacy::{BoxShare, release_box_share};
use super::lock::lock_ledger;
use crate::fslock;
use crate::scheduler_lock::ExclusiveLock;
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::sched::{LeaseParentRef, TicketMeta};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ── Leases ─────────────────────────────────────────────────────────────────

/// A lease as it ends: what fair share and backfill record on release. It
/// is built before the lease file is removed, from what the grant copied;
/// nothing is read from `broker.toml` or probed.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LeaseRelease {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) lease_id: String,
    pub(crate) class: QueueClass,
    pub(crate) needs: ResourceNeeds,
    pub(crate) meta: TicketMeta,
    pub(crate) admitted_ms: u64,
    pub(crate) released_ms: u64,
    pub(crate) p80_ms: Option<u64>,
    pub(crate) timeout_ms: Option<u64>,
    pub(crate) backfilled: bool,
    /// The `[queue]` capacity the admission was decided against.
    pub(crate) capacity: ResourceNeeds,
    pub(crate) parent: Option<LeaseParentRef>,
}

/// A test's view of each release, with whether the lease file still existed.
#[cfg(test)]
type ReleaseHook = Box<dyn FnMut(&LeaseRelease, bool)>;

#[cfg(test)]
thread_local! {
    /// A test's view of each release on its thread, with whether the lease
    /// file still existed when the hooks ran.
    pub(super) static RELEASE_HOOK: std::cell::RefCell<Option<ReleaseHook>> =
        std::cell::RefCell::new(None);
}

/// What an admitted node holds until it ends. Dropping it removes the lease
/// and releases its locks under `ledger.lock`.
pub(super) struct LeaseGuard {
    pub(super) dir: PathBuf,
    pub(super) json: PathBuf,
    pub(super) lock: Option<fslock::Guard>,
    pub(super) lease_id: String,
    pub(super) job_id: String,
    pub(super) node_idx: u32,
    pub(super) admitted_ms: u64,
    pub(super) devices: Vec<ExclusiveLock>,
    pub(super) share: Option<Arc<BoxShare>>,
    pub(super) legacy: Vec<fslock::Guard>,
    /// Whether the lease was written (and its admission recorded).
    pub(super) recorded: bool,
    pub(super) class: QueueClass,
    pub(super) needs: ResourceNeeds,
    pub(super) meta: TicketMeta,
    pub(super) p80_ms: Option<u64>,
    pub(super) timeout_ms: Option<u64>,
    pub(super) backfilled: bool,
    pub(super) parent: Option<LeaseParentRef>,
    /// The capacity the admission was decided against.
    pub(super) capacity: ResourceNeeds,
    /// The node's stage, whose logs hold its `usage.json`.
    pub(super) stage: String,
    /// The node's step, the RAM it was billed and the RAM it declared
    /// (P14), when it holds its own: its peak is recorded for the step on
    /// release.
    pub(super) step: Option<(String, u64, u64)>,
}

impl LeaseGuard {
    fn release(&self, released_ms: u64) -> LeaseRelease {
        LeaseRelease {
            job_id: self.job_id.clone(),
            node_idx: self.node_idx,
            lease_id: self.lease_id.clone(),
            class: self.class,
            needs: self.needs.clone(),
            meta: self.meta.clone(),
            admitted_ms: self.admitted_ms,
            released_ms,
            p80_ms: self.p80_ms,
            timeout_ms: self.timeout_ms,
            backfilled: self.backfilled,
            capacity: self.capacity.clone(),
            parent: self.parent.clone(),
        }
    }
}

impl LeaseGuard {
    /// Record the node's peak for its step, so its next run is billed what
    /// it used (P14, `mem_admit::record_step`): a successful run's peak as
    /// measured, an OOM kill or a failed run's higher peak as a bound the
    /// next run is billed above (never above its unit's cap), a kill under
    /// host pressure as nothing. Nothing for a node that wrote no
    /// `usage.json` (a library stage), measured nothing, or has no identity.
    fn learn_footprint(&self) {
        let Some((key, billed, declared)) = &self.step else {
            return;
        };
        let Ok(job_dir) = crate::paths::job_dir(&self.job_id) else {
            return;
        };
        let Some(usage) =
            crate::broker::mem_admit::last_usage(&job_dir, self.node_idx, &self.stage)
        else {
            return;
        };
        use crate::broker::mem_admit::Learned;
        match crate::broker::mem_admit::record_step(
            crate::config::footprint_store_path(),
            key,
            *billed,
            *declared,
            usage,
        ) {
            Ok(Learned::Peak(peak)) if peak > *billed => tracing::info!(
                "host ledger: {key} peaked at {} MiB, above the {} MiB it was billed; \
                 its next run is billed the peak",
                peak >> 20,
                billed >> 20
            ),
            Ok(Learned::Bound(bound)) => tracing::info!(
                "host ledger: {key} peaked at {} MiB without a clean measurement (it \
                 failed, or rode its cap); its next run is billed more than that",
                bound >> 20
            ),
            Ok(Learned::Oom(bound)) if usage.mem_max.is_some_and(|cap| bound >= cap) => {
                tracing::warn!(
                    "host ledger: {key} was killed at its unit's memory cap ({} MiB); it is \
                     billed that, and a bill cannot raise the cap: give its class a larger \
                     mem_max ([queue.class.<class>]) if it needs more",
                    bound >> 20
                )
            }
            Ok(Learned::Oom(bound)) => tracing::warn!(
                "host ledger: {key} was killed for memory at {} MiB; its next run is \
                 billed more",
                bound >> 20
            ),
            Ok(Learned::Pressure(peak)) => tracing::warn!(
                "host ledger: {key} was killed for memory at {} MiB, within what it was \
                 billed and below its unit's cap: the host ran short (the desktop grew), \
                 so its bill is not raised",
                peak >> 20
            ),
            Ok(_) => {}
            Err(e) => tracing::warn!("host ledger: record the footprint of {key}: {e}"),
        }
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let _ledger = lock_ledger(&self.dir)
            .inspect_err(|e| tracing::warn!("host ledger: release {}: {e}", self.lease_id))
            .ok();
        if self.recorded {
            // Before the lease file goes, under the ledger.lock held above.
            let rel = self.release(now_ms());
            crate::broker::fair_share::on_release(&self.dir, &rel);
            crate::broker::backfill::on_release(&self.dir, &rel);
            // Under the ledger lock too, so two releases do not lose each
            // other's update to the footprint store.
            self.learn_footprint();
            #[cfg(test)]
            RELEASE_HOOK.with(|hook| {
                if let Some(hook) = hook.borrow_mut().as_mut() {
                    hook(&rel, self.json.exists());
                }
            });
        }
        let _ = std::fs::remove_file(&self.json);
        if let Some(share) = self.share.take() {
            release_box_share(share, &self.dir);
        }
        self.devices.clear();
        self.legacy.clear();
        let _ = std::fs::remove_file(lock_file_of(&self.json));
        drop(self.lock.take());
        if self.recorded {
            let now = now_ms();
            append_event(
                &self.dir,
                serde_json::json!({
                    "at_ms": now,
                    "event": "release",
                    "job_id": self.job_id,
                    "node_idx": self.node_idx,
                    "lease_id": self.lease_id,
                    "held_ms": now.saturating_sub(self.admitted_ms),
                }),
            );
        }
    }
}

/// Record a filed (or adopted) ticket in `events.jsonl`, when
/// [`crate::broker::trace::RECORD_FILE_EVENTS`] asks for it. The caller holds
/// `ledger.lock`.
pub(super) fn record_file_event(dir: &Path, json: &Path, entry: &Entry, adopted: bool) {
    if !crate::broker::trace::RECORD_FILE_EVENTS {
        return;
    }
    append_event(
        dir,
        serde_json::json!({
            "at_ms": now_ms(),
            "event": blut_types::sched::EVENT_FILE,
            "job_id": entry.job_id,
            "node_idx": entry.node_idx,
            "stage": entry.stage,
            "class": entry.class,
            "ticket": stem(json),
            "adopted": adopted,
            "meta": entry.meta,
        }),
    );
}
