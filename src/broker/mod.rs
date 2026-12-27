// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! BLUT resource broker — SLICE-1 ("box never RAM-OOMs").
//!
//! Per ADR 0046 (the adversarial review's *corrected* smallest-first
//! shippable slice — containment-first), this module ships ONLY the
//! pieces that give the hard floor:
//!
//!   1. [`footprint`] — the calibrated footprint store plus a legacy
//!      LamQuant-specific scaling model. Generic launch admission uses typed
//!      stage resource declarations; it never interprets recipe JSON fields.
//!      The compatibility model remains available to `blut-lamquant` for its
//!      train-stage cgroup `MemoryMax` cap and measured calibration keys.
//!   2. [`probe`] — a cheap, best-effort `ResourceSnapshot` of free
//!      RAM (`/proc/meminfo` MemAvailable) + free VRAM (`nvidia-smi`).
//!      Independent of the TUI's `SystemSnapshot` so the broker has no
//!      coupling to the presentation layer.
//!   3. [`admission`] — a PURE `decide()` fn: fits → Ok, footprint >
//!      free RAM → Refuse, footprint > box capacity → Refuse. It is a
//!      single-job over-subscription guard placed BEFORE the lock.
//!
//! The general runner (docs/GENERAL_RUNNER.md) adds per-node host admission
//! ([`host_admission`]): the queue is a file ledger ([`ledger`]) polled by
//! the waiting blut process itself; there is no daemon.
//!
//! SLICE-2 adds the [`footprint::FootprintStore`] calibration store:
//! measured cgroup-attributed peak RAM (recorded at job exit by the
//! cookbook runner) MAX-merged per `(recipe,tier,batch,workers)` key. This is a
//! transitional cookbook compatibility surface, not a generic engine contract.
//!
//! DEFERRED to later slices (NOT built here): VRAM byte-ledger /
//! per-GPU iteration, OOM-detect+retry, auto-tune-up. The store carries
//! a `vram_mib` field but `resolve()` keeps the conservative VRAM
//! estimate (RAM is the over-refuse constraint).
//!
//! The HARD floor — "the box never goes down" — is the cgroup
//! `MemoryMax` containment applied on the train path (see
//! `blut-lamquant`'s `LamquantInvocation.contained` /
//! `cgroup_memmax`). Admission only reduces *job-level* OOM-kills and
//! only against blut-launched load. Containment is enforced in the cookbook's
//! runner.

pub mod admission;
pub(crate) mod after;
pub(crate) mod backfill;
pub mod calibrate;
pub(crate) mod cluster_place;
pub mod estimate;
pub(crate) mod fair_share;
pub mod footprint;
pub mod gpu;
pub mod history;
pub mod host_admission;
pub mod ledger;
pub(crate) mod mem_admit;
pub(crate) mod nested;
pub mod node_identity;
pub(crate) mod objective;
pub(crate) mod placement;
pub(crate) mod preempt;
pub(crate) mod presence;
pub(crate) mod presence_caps;
pub(crate) mod presence_tick;
pub(crate) mod presence_triggers;
pub mod probe;
pub mod queue_policy;
pub mod recover;
pub mod rules;
pub(crate) mod sched;
pub(crate) mod sim;
pub(crate) mod starvation;
pub(crate) mod supersede;
pub mod tenant_quota;
pub(crate) mod trace;

pub use admission::{AdmitDecision, decide, gate};
pub use footprint::{
    Footprint, FootprintEntry, FootprintKey, FootprintSource, FootprintStore, GIB, StoreHealth,
    UNCALIBRATED_WORKER_CAP, footprint_key,
};
pub use probe::ResourceSnapshot;
pub use queue_policy::HostConfigRefusal;

/// This host's participation as `blut host show` prints it: the presence
/// profile in force, its state and trigger, the caps it wants (CPU quota,
/// MemoryHigh / MemoryMax ...), what is applied, a pending `MemoryMax` and the
/// number of nodes frozen for presence. `None` while `[presence]` is off and
/// nothing is applied, or when the broker config does not load.
///
/// Read-only: it reads `broker.toml` and the admission state files, creates
/// nothing and runs no probe, so a viewer (the TUI status bar) can call it
/// on every refresh.
pub fn participation_view() -> Option<serde_json::Value> {
    let cfg = crate::config::broker::load().ok()?;
    let dir = crate::paths::locate_admission_state_dir().ok();
    presence_caps::host_view(dir.as_deref(), &cfg, presence::now_unix_ms())
}
