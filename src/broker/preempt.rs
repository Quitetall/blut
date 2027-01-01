// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! GPU release by checkpoint-and-exit (docs/PARTICIPATION.md P7, PT-GPU) and
//! its release modes (P12, PT-REL).
//!
//! A frozen trainer keeps its VRAM, so presence never freezes GPU work.
//! Instead a GPU node that declares itself `preemptible` (a command node's
//! `preemptible = true`, which needs `checkpoint = true`) gives its GPU back:
//!
//! 1. The presence tick sees that the profile in force lets the node's class
//!    hold fewer GPUs than its live leases hold ([`pick`]), and writes a
//!    request, `preempt/<job>/<node>.json` in the admission state directory,
//!    for the newest preemptible leases until the rest fit. The request
//!    names a release mode ([`ReleaseMode`]): `next-checkpoint`, `graceful`
//!    or `now` ([`plan`]). The tick is its only writer: it raises the mode of
//!    a release under way when a stronger one is asked or a drain runs past
//!    `drain_max_secs`, never lowers it, and removes a request whose drain
//!    has not begun to stop when the GPU is offered again.
//! 2. The executor, while the node's stage runs, watches that request
//!    (every [`POLL`]) and acts on its mode: it creates the node's drain file
//!    ([`Handoff`], `next-checkpoint`), signals the stage's release handle
//!    with SIGTERM and kills after the grace (`graceful`), or SIGKILLs it
//!    (`now`). A node that cannot drain gets `graceful` instead.
//! 3. The attempt ends as preempted (`StageError::Preempted`) when the stage
//!    reports a stop at a checkpoint after a request (a command that exits
//!    75), or fails in any way after a signal. The executor retries it
//!    without spending an attempt: the lease, and with it the GPU, is
//!    released and the node files a new ticket. The presence envelope holds
//!    that ticket while the profile still takes the GPU, and when the GPU is
//!    offered again the node runs from its checkpoint slot (`BLUT_RESUME=1`).
//!
//! A GPU node that does not declare it is refused by the ledger when a
//! switch between the profiles could take its class's GPUs ([`refusal`]):
//! it would otherwise keep the GPU through the switch or be killed without
//! a checkpoint.
//!
//! The command's status file (`BLUT_CHECKPOINT_STATUS`, CONTRACT.md §13) is
//! peer text: [`read_checkpoint_status`] reads at most 64 KiB of a regular
//! file, never through a symlink, and keeps only its numbers.

use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::admission::QueueClass;
use blut_types::sched::ReleaseMode;
use serde::{Deserialize, Serialize};

use super::queue_policy::Waiting;
use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::{PresenceConfig, PresenceProfile};

/// The request directory, in the admission state directory.
pub(crate) const PREEMPT_DIR: &str = "preempt";
/// `schema` of a request file.
pub(crate) const REQUEST_SCHEMA: &str = "blut.preempt-request/v1";
/// How often a preemptible node looks at its request.
pub(crate) const POLL: Duration = Duration::from_millis(250);
/// `events.jsonl` kind of every release step after the request
/// (`presence_preempt` is the request itself): `escalated` and `cancelled`
/// from the tick, `drain`, `drain_withdrawn`, `sigterm`, `sigkill` and
/// `stopped` from the node's launch process.
pub(crate) const EVENT_PRESENCE_RELEASE: &str = "presence_release";
/// The exit status of a command that stopped at a checkpoint because it was
/// asked to (CONTRACT.md §13): resume me.
pub(crate) const CHECKPOINTED_STATUS: i32 = 75;

/// `preempt/<job>/<node>.json`: the tick asks one node to give its GPU back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PreemptRequest {
    pub(crate) schema: String,
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    /// The lease the request was written for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lease_id: Option<String>,
    /// When the release began (unix ms).
    pub(crate) requested_unix_ms: u64,
    /// How long the node has between SIGTERM and the kill.
    pub(crate) grace_ms: u64,
    /// The profile in force when the request was written.
    pub(crate) profile: String,
    /// Why, for status lines and `blut queue` readers.
    pub(crate) reason: String,
    /// The mode the node acts on. A request written before release modes
    /// reads as `graceful`, which is what it meant.
    #[serde(default)]
    pub(crate) release: ReleaseMode,
    /// The mode that was asked, when the node cannot do it and `release` is
    /// its fallback (`next-checkpoint` on a node without `drain = true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) asked: Option<ReleaseMode>,
    /// Why the node got `release` instead of `asked`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) fallback: Option<String>,
    /// Where the mode came from: `request`, `trigger`, `profile` or
    /// `default`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub(crate) source: String,
    /// Since when `release` holds (unix ms): `requested_unix_ms`, or the
    /// last escalation.
    #[serde(default)]
    pub(crate) release_since_unix_ms: u64,
}

/// Whether `name` is safe as one path component.
fn safe_component(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\'])
}

/// Where the request of `job`/`node` lives under `dir`; `None` for a job id
/// that is not one path component.
pub(crate) fn request_path(dir: &Path, job: &str, node: u32) -> Option<PathBuf> {
    safe_component(job).then(|| dir.join(PREEMPT_DIR).join(job).join(format!("{node}.json")))
}

/// Write `req` atomically.
pub(crate) fn write_request(dir: &Path, req: &PreemptRequest) -> std::io::Result<()> {
    let path = request_path(dir, &req.job_id, req.node_idx)
        .ok_or_else(|| std::io::Error::other(format!("bad job id {:?}", req.job_id)))?;
    let body = serde_json::to_vec_pretty(req).map_err(std::io::Error::other)?;
    write_atomic(&path, &body)
}

/// Write `body` to `path` through a temp file beside it and a rename,
/// creating the directory.
fn write_atomic(path: &Path, body: &[u8]) -> std::io::Result<()> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other(format!("{} has no directory", path.display())))?;
    std::fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = parent.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

/// The request of `job`/`node`, when one is there and parses.
pub(crate) fn read_request(dir: &Path, job: &str, node: u32) -> Option<PreemptRequest> {
    let bytes = std::fs::read(request_path(dir, job, node)?).ok()?;
    serde_json::from_slice::<PreemptRequest>(&bytes)
        .ok()
        .filter(|r| r.schema == REQUEST_SCHEMA)
}

/// Whether a request written for `requested` is one for the lease `lease`:
/// the same lease, or either is not known.
pub(crate) fn same_lease(requested: Option<&str>, lease: Option<&str>) -> bool {
    match (requested, lease) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    }
}

/// The request of `job`/`node` written for the lease `lease_id`. A request
/// left for an earlier lease of the same node is not this one's.
pub(crate) fn request_for_lease(
    dir: &Path,
    job: &str,
    node: u32,
    lease_id: Option<&str>,
) -> Option<PreemptRequest> {
    read_request(dir, job, node).filter(|r| same_lease(r.lease_id.as_deref(), lease_id))
}

/// Remove the request of `job`/`node`, and the job's directory with its last
/// request.
pub(crate) fn remove_request(dir: &Path, job: &str, node: u32) {
    if let Some(path) = request_path(dir, job, node) {
        let _ = std::fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

/// Remove the request of `job`/`node` when it was written for `lease_id`.
pub(crate) fn remove_request_of_lease(dir: &Path, job: &str, node: u32, lease_id: Option<&str>) {
    if request_for_lease(dir, job, node, lease_id).is_some() {
        remove_request(dir, job, node);
    }
}

/// Every request under `dir`, as `(job, node)`.
pub(crate) fn list_requests(dir: &Path) -> Vec<(String, u32)> {
    let Ok(jobs) = std::fs::read_dir(dir.join(PREEMPT_DIR)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for job in jobs.flatten() {
        let Some(job_id) = job.file_name().to_str().map(String::from) else {
            continue;
        };
        let Ok(nodes) = std::fs::read_dir(job.path()) else {
            continue;
        };
        for node in nodes.flatten() {
            if let Some(idx) = node
                .file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(|n| n.parse::<u32>().ok())
            {
                out.push((job_id.clone(), idx));
            }
        }
    }
    out.sort();
    out
}

/// Append one release step to `events.jsonl` in `dir`, outside
/// `ledger.lock`: one line, best effort.
pub(crate) fn event(dir: &Path, kind: &str, now_ms: u64, mut body: serde_json::Value) {
    if let Some(map) = body.as_object_mut() {
        map.insert("at_ms".into(), serde_json::json!(now_ms));
        map.insert("event".into(), serde_json::json!(kind));
    }
    super::ledger::append_event(dir, body);
}

/// When the lease `lease_id` was admitted, from its file in `dir`.
pub(crate) fn lease_admitted_ms(dir: &Path, lease_id: &str) -> Option<u64> {
    if !safe_component(lease_id) {
        return None;
    }
    let bytes = std::fs::read(dir.join("leases").join(format!("{lease_id}.json"))).ok()?;
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()?
        .get("admitted_ms")?
        .as_u64()
}

// ── Which configurations take the GPU ───────────────────────────────────

/// `Some(limit)` as text, `None` as "no cap".
fn shown(limit: Option<u32>) -> String {
    limit.map_or_else(
        || "no GPU cap".to_string(),
        |n| format!("at most {n} GPU(s)"),
    )
}

/// Why a profile switch can take GPUs from `class` on a host with
/// `host_gpus` devices, or `None` when it cannot: presence is on and the two
/// profiles let the class hold different numbers of GPUs, so moving to the
/// lower one takes the difference back. A cap at or above the host's GPU
/// count caps nothing.
pub(crate) fn takes_gpu(cfg: &PresenceConfig, class: QueueClass, host_gpus: u32) -> Option<String> {
    if !cfg.is_enabled() || class == QueueClass::Interactive {
        return None;
    }
    let effective = |limit: Option<u32>| limit.filter(|&n| n < host_gpus);
    let present = effective(cfg.present.gpu_limit(class));
    let away = effective(cfg.away.gpu_limit(class));
    if present != away {
        return Some(format!(
            "[presence] lets {class} work hold {} while present and {} while away, so a \
             profile switch can take the GPU away",
            shown(present),
            shown(away)
        ));
    }
    // A trigger's profile (PT-GAME), or a mode's or a window's (P16), is in
    // force whatever the state.
    let (name, limit) = cfg
        .named
        .iter()
        .map(|(name, p)| (name, effective(p.gpu_limit(class))))
        .find(|(_, limit)| *limit != present)?;
    Some(format!(
        "[presence] lets {class} work hold {} under the {name} profile a trigger selects (or \
         the mode) and {} otherwise, so a switch to it can take the GPU away",
        shown(limit),
        shown(present)
    ))
}

/// Why the ledger refuses `t` on a host with `host_gpus` devices, or
/// `None`: a top-level GPU node that is not preemptible, in a class whose
/// GPUs a profile switch can take.
pub(crate) fn refusal(cfg: &BrokerConfig, t: &Waiting, host_gpus: u32) -> Option<String> {
    if t.nested || t.needs.gpu.count == 0 || t.meta.preemptible {
        return None;
    }
    let why = takes_gpu(&cfg.presence, t.class, host_gpus)?;
    Some(format!(
        "refused: this node needs a GPU and is not preemptible; {why}. Declare the node \
         `preemptible = true` (with `checkpoint = true`) so BLUT can checkpoint it, requeue it \
         and resume it when the GPU is offered again, or run it in a class the profiles do \
         not cap (docs/HOST_SCHEDULING.md, PT-GPU)"
    ))
}

// ── Victims ─────────────────────────────────────────────────────────────

/// A live local GPU lease, as [`pick`] and [`plan`] see it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuLease {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) lease_id: Option<String>,
    pub(crate) class: QueueClass,
    /// GPU devices it holds.
    pub(crate) gpu: u32,
    pub(crate) preemptible: bool,
    /// It can stop at its next checkpoint when asked (`drain = true`).
    pub(crate) drain: bool,
    /// When it was admitted (unix ms); 0 when unknown.
    pub(crate) admitted_ms: u64,
    /// The mode of the release under way, when it was asked to give its GPU
    /// back.
    pub(crate) release: Option<ReleaseMode>,
    /// When that release began (unix ms); 0 when none.
    pub(crate) requested_ms: u64,
}

/// What [`pick`] decided.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Pick {
    /// Indices into the leases: the nodes the profile takes the GPU from,
    /// those already releasing first.
    pub(crate) victims: Vec<usize>,
    /// Caps still exceeded after every preemptible lease was taken, as text.
    pub(crate) stuck: Vec<String>,
}

/// Take preemptible leases of `members` until at most `limit` GPUs stay
/// held: those already releasing first (the strongest release first), then
/// the newest. Leases taken here hold nothing.
fn fit(
    leases: &[GpuLease],
    members: &[usize],
    limit: u32,
    scope: &str,
    taken: &mut Vec<usize>,
    stuck: &mut Vec<String>,
) {
    let held = |taken: &Vec<usize>| -> u32 {
        members
            .iter()
            .filter(|&&i| !taken.contains(&i))
            .map(|&i| leases[i].gpu)
            .sum()
    };
    let mut order: Vec<usize> = members
        .iter()
        .copied()
        .filter(|&i| leases[i].preemptible)
        .collect();
    // A node already giving its GPU back goes first, so a tick never picks
    // a second node while the first is on its way out. Then newest first,
    // so the work that ran longest keeps its GPU; then by key, so ties
    // break the same way every tick.
    order.sort_by(|&a, &b| {
        let (la, lb) = (&leases[a], &leases[b]);
        (lb.release, lb.admitted_ms, &la.job_id, la.node_idx).cmp(&(
            la.release,
            la.admitted_ms,
            &lb.job_id,
            lb.node_idx,
        ))
    });
    let mut order = order.into_iter();
    while held(taken) > limit {
        match order.find(|i| !taken.contains(i)) {
            Some(i) => taken.push(i),
            None => {
                stuck.push(format!(
                    "{scope}: {} GPU(s) held, at most {limit} allowed, and no other node is \
                     preemptible",
                    held(taken)
                ));
                return;
            }
        }
    }
}

/// The leases the profile in force takes the GPU from: under the profile's
/// group GPU cap first, then under each class's own GPU cap.
pub(crate) fn pick(profile: &PresenceProfile, leases: &[GpuLease]) -> Pick {
    let mut taken = Vec::new();
    let mut stuck = Vec::new();
    let capped: Vec<usize> = (0..leases.len())
        .filter(|&i| leases[i].gpu > 0 && profile.caps_class(leases[i].class))
        .collect();
    if let Some(limit) = profile.caps.gpu {
        fit(
            leases,
            &capped,
            limit,
            "the profile",
            &mut taken,
            &mut stuck,
        );
    }
    for class in &profile.classes {
        let Some(limit) = profile.class_caps.get(class).and_then(|c| c.gpu) else {
            continue;
        };
        let members: Vec<usize> = capped
            .iter()
            .copied()
            .filter(|&i| leases[i].class == *class)
            .collect();
        fit(
            leases,
            &members,
            limit,
            &format!("{class} alone"),
            &mut taken,
            &mut stuck,
        );
    }
    Pick {
        victims: taken,
        stuck,
    }
}

/// Why a node without `drain = true` gets `graceful` for `next-checkpoint`.
pub(crate) const NO_DRAIN: &str =
    "the node does not declare drain = true, so it cannot stop at its next checkpoint";

/// The mode a node can do for `asked`: `next-checkpoint` falls back to
/// `graceful` on a node that cannot drain, with the reason.
pub(crate) fn can_do(asked: ReleaseMode, drain: bool) -> (ReleaseMode, Option<&'static str>) {
    if asked == ReleaseMode::NextCheckpoint && !drain {
        (ReleaseMode::Graceful, Some(NO_DRAIN))
    } else {
        (asked, None)
    }
}

/// One step of a [`plan`], on the lease at index `lease`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ReleaseAction {
    /// Ask the node to give its GPU back with `release` (`asked`, or its
    /// fallback).
    Request {
        lease: usize,
        release: ReleaseMode,
        asked: ReleaseMode,
        fallback: Option<&'static str>,
    },
    /// Raise the release under way from `from` to `to`.
    Escalate {
        lease: usize,
        from: ReleaseMode,
        to: ReleaseMode,
        why: String,
    },
    /// The profile no longer takes the GPU and the node only drains:
    /// withdraw the request, and the node runs on.
    Cancel { lease: usize },
}

/// What one tick does to the GPU leases under `profile`, whose release mode
/// is `mode` (P12):
///
/// - a lease the profile takes and that is not releasing gets a request
///   with `mode`, or `graceful` when it cannot drain;
/// - a lease releasing with a milder mode than that is raised to it, and a
///   drain pending for `drain_max_ms` or more is raised to `graceful`. A
///   release is never lowered;
/// - a draining lease the profile no longer takes is cancelled. A signal
///   already sent cannot be undone, so a `graceful` or `now` release stays.
pub(crate) fn plan(
    profile: &PresenceProfile,
    mode: ReleaseMode,
    leases: &[GpuLease],
    now_ms: u64,
    drain_max_ms: u64,
) -> (Vec<ReleaseAction>, Vec<String>) {
    let pick = pick(profile, leases);
    let mut actions = Vec::new();
    for &i in &pick.victims {
        let lease = &leases[i];
        let (target, fallback) = can_do(mode, lease.drain);
        match lease.release {
            None => actions.push(ReleaseAction::Request {
                lease: i,
                release: target,
                asked: mode,
                fallback,
            }),
            Some(from) => {
                let pending_ms = now_ms.saturating_sub(lease.requested_ms);
                let overdue = from == ReleaseMode::NextCheckpoint && pending_ms >= drain_max_ms;
                let to = if overdue {
                    target.max(ReleaseMode::Graceful)
                } else {
                    target
                };
                if to > from {
                    let why = if target > from {
                        format!("{to} was asked while it released with {from}")
                    } else {
                        format!(
                            "its drain was pending for {}s, past drain_max_secs ({}s)",
                            pending_ms / 1000,
                            drain_max_ms / 1000
                        )
                    };
                    actions.push(ReleaseAction::Escalate {
                        lease: i,
                        from,
                        to,
                        why,
                    });
                }
            }
        }
    }
    for (i, lease) in leases.iter().enumerate() {
        if lease.release == Some(ReleaseMode::NextCheckpoint) && !pick.victims.contains(&i) {
            actions.push(ReleaseAction::Cancel { lease: i });
        }
    }
    (actions, pick.stuck)
}

// ── The running node's side ─────────────────────────────────────────────

/// Whether `err` is a preemption ([`StageError::Preempted`]): the node gave
/// its GPU back on request ([`crate::framework::executor`]'s release guard
/// judged it so).
///
/// [`StageError::Preempted`]: crate::framework::StageError::Preempted
pub(crate) fn is_preempted(err: &crate::framework::StageError) -> bool {
    matches!(err, crate::framework::StageError::Preempted { .. })
}

/// The directory under a job directory that holds each node's handoff
/// files.
pub(crate) const HANDOFF_DIR: &str = "gpu-handoff";
/// `schema` of the drain file.
pub(crate) const DRAIN_SCHEMA: &str = "blut.drain-request/v1";
/// `schema` of the command's checkpoint status file.
pub(crate) const STATUS_SCHEMA: &str = "blut.checkpoint-status/v1";
/// The most bytes of a checkpoint status file the engine reads.
pub(crate) const MAX_STATUS_BYTES: u64 = 64 * 1024;

/// Where one node's drain file and checkpoint status file live:
/// `<job dir>/gpu-handoff/<node>/`, which outlives the attempt, so the next
/// attempt and `blut host presence show` find the last status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Handoff {
    pub(crate) dir: PathBuf,
    /// `BLUT_DRAIN_FILE`.
    pub(crate) drain_file: PathBuf,
    /// `BLUT_CHECKPOINT_STATUS`.
    pub(crate) status_file: PathBuf,
}

impl Handoff {
    /// The handoff files of node `node` of the job in `job_dir`.
    pub(crate) fn of(job_dir: &Path, node: u32) -> Self {
        let dir = job_dir.join(HANDOFF_DIR).join(node.to_string());
        Self {
            drain_file: dir.join("drain.json"),
            status_file: dir.join("checkpoint-status.json"),
            dir,
        }
    }

    /// The handoff files of node `node` of `job` in the jobs directory, for
    /// a reader; `None` when the job id is not one path component or there
    /// is no jobs directory. Creates nothing.
    pub(crate) fn of_job(job: &str, node: u32) -> Option<Self> {
        if !safe_component(job) {
            return None;
        }
        let jobs = crate::paths::jobs_dir().ok()?;
        Some(Self::of(&jobs.join(job), node))
    }

    /// Before an attempt starts: the directory exists, no drain file is
    /// left from an earlier attempt, and on a fresh start (`resume` false)
    /// no status of the checkpoints it no longer resumes from.
    pub(crate) fn prepare(&self, resume: bool) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        remove_if_there(&self.drain_file)?;
        if !resume {
            remove_if_there(&self.status_file)?;
        }
        Ok(())
    }

    /// Create the drain file for `req`, atomically.
    pub(crate) fn drain(&self, req: &PreemptRequest) -> std::io::Result<()> {
        let body = serde_json::json!({
            "schema": DRAIN_SCHEMA,
            "requested_unix_ms": req.requested_unix_ms,
            "reason": req.reason,
            "profile": req.profile,
        });
        let bytes = serde_json::to_vec(&body).map_err(std::io::Error::other)?;
        write_atomic(&self.drain_file, &bytes)
    }

    /// Remove the drain file: the drain is cancelled, or the attempt is
    /// over.
    pub(crate) fn undrain(&self) -> std::io::Result<()> {
        remove_if_there(&self.drain_file)
    }
}

fn remove_if_there(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// A command's checkpoint status (CONTRACT.md §13), as the engine keeps it:
/// numbers only. A key that is missing, not a whole number from 0 to
/// 2^64 - 1, or unknown, is `None` or dropped.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct CheckpointStatus {
    pub(crate) schema: &'static str,
    pub(crate) step: Option<u64>,
    pub(crate) last_checkpoint_step: Option<u64>,
    pub(crate) last_checkpoint_unix_ms: Option<u64>,
    pub(crate) next_checkpoint_step: Option<u64>,
    pub(crate) next_checkpoint_eta_unix_ms: Option<u64>,
    pub(crate) updated_unix_ms: Option<u64>,
}

/// Read the checkpoint status file at `path`, which the command wrote and
/// which is therefore untrusted: a regular file, opened without following a
/// symlink and without blocking on a FIFO, of at most [`MAX_STATUS_BYTES`],
/// holding a JSON object whose `schema` is [`STATUS_SCHEMA`]. Only its
/// numbers are kept. The error says what was wrong, for logs.
pub(crate) fn read_checkpoint_status(path: &Path) -> Result<CheckpointStatus, String> {
    use std::io::Read as _;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .custom_flags((nix::fcntl::OFlag::O_NOFOLLOW | nix::fcntl::OFlag::O_NONBLOCK).bits());
    }
    #[cfg(not(unix))]
    if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err("a symlink".into());
    }
    let file = options.open(path).map_err(|e| match e.raw_os_error() {
        #[cfg(unix)]
        Some(code) if code == nix::errno::Errno::ELOOP as i32 => "a symlink".to_string(),
        _ => e.to_string(),
    })?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    if meta.len() > MAX_STATUS_BYTES {
        return Err(format!(
            "{} bytes, more than the {MAX_STATUS_BYTES} read",
            meta.len()
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_STATUS_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_STATUS_BYTES {
        return Err(format!("more than the {MAX_STATUS_BYTES} bytes read"));
    }
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|_| "not JSON".to_string())?;
    let object = value.as_object().ok_or("not a JSON object")?;
    if object.get("schema").and_then(serde_json::Value::as_str) != Some(STATUS_SCHEMA) {
        return Err(format!("its schema is not {STATUS_SCHEMA}"));
    }
    let number = |key: &str| object.get(key).and_then(serde_json::Value::as_u64);
    Ok(CheckpointStatus {
        schema: STATUS_SCHEMA,
        step: number("step"),
        last_checkpoint_step: number("last_checkpoint_step"),
        last_checkpoint_unix_ms: number("last_checkpoint_unix_ms"),
        next_checkpoint_step: number("next_checkpoint_step"),
        next_checkpoint_eta_unix_ms: number("next_checkpoint_eta_unix_ms"),
        updated_unix_ms: number("updated_unix_ms"),
    })
}

// ── What the views show ─────────────────────────────────────────────────

/// One local GPU job in `blut host presence show --json` (`gpu_jobs`): what
/// a control panel shows before the owner asks for the GPU. Every key is
/// always there; `null` when it is not known or does not apply.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct GpuJob {
    pub(crate) job: String,
    pub(crate) node: u32,
    pub(crate) gpus: u32,
    pub(crate) class: QueueClass,
    pub(crate) preemptible: bool,
    pub(crate) drain: bool,
    /// `running`, `draining`, `stopping`, `waiting_for_gpu` or `resuming`.
    pub(crate) state: &'static str,
    /// The mode of the release under way.
    pub(crate) release: Option<ReleaseMode>,
    pub(crate) release_requested_unix_ms: Option<u64>,
    /// The mode that was asked, when the node got a fallback.
    pub(crate) release_asked: Option<ReleaseMode>,
    /// Why the node got `release` instead of `release_asked`.
    pub(crate) release_fallback: Option<String>,
    /// When the release becomes stronger by itself: a drain becomes
    /// `graceful` at `drain_max_secs`, and `graceful` kills at the end of
    /// its grace. `null` for `now` and when nothing is releasing.
    pub(crate) release_deadline_unix_ms: Option<u64>,
    /// The command's last checkpoint status.
    pub(crate) checkpoint: Option<CheckpointStatus>,
    /// The work `now` would lose: seconds since the last checkpoint, or
    /// since the attempt started when that is later.
    pub(crate) lose_if_now_secs: Option<u64>,
    /// Seconds until the next scheduled checkpoint, as the command last
    /// estimated it.
    pub(crate) next_checkpoint_in_secs: Option<u64>,
}

/// The local top-level GPU jobs of `entries` (the ledger's queue entries),
/// with their releases from the requests in `dir` and their checkpoint
/// status from the jobs directory, at `now_ms`. Reads files only.
pub(crate) fn gpu_jobs(
    dir: &Path,
    entries: &[blut_types::queue::QueueEntry],
    host: &str,
    drain_max_ms: u64,
    now_ms: u64,
) -> Vec<GpuJob> {
    use blut_types::queue::QueueEntryState;
    let mut out = Vec::new();
    for e in entries {
        if e.parent.is_some()
            || e.needs.gpu.count == 0
            || e.host.as_deref().is_some_and(|h| h != host)
        {
            continue;
        }
        let meta = e.meta.clone().unwrap_or_default();
        let leased = e.state == QueueEntryState::Leased;
        let request = leased
            .then(|| request_for_lease(dir, &e.job_id, e.node_idx, e.lease_id.as_deref()))
            .flatten();
        let checkpoint = Handoff::of_job(&e.job_id, e.node_idx).and_then(|h| {
            read_checkpoint_status(&h.status_file)
                .inspect_err(|why| {
                    if h.status_file.exists() {
                        tracing::debug!("checkpoint status {}: {why}", h.status_file.display());
                    }
                })
                .ok()
        });
        let admitted = e
            .lease_id
            .as_deref()
            .and_then(|id| lease_admitted_ms(dir, id));
        // A status from before this attempt was admitted is the last
        // attempt's: the node resumes from it and has not reported since.
        let current = checkpoint
            .as_ref()
            .is_some_and(|c| admitted.is_none_or(|at| c.updated_unix_ms.is_some_and(|u| u >= at)));
        let state = match (&request, leased) {
            (_, false) => "waiting_for_gpu",
            (Some(r), true) if r.release == ReleaseMode::NextCheckpoint => "draining",
            (Some(_), true) => "stopping",
            (None, true) if checkpoint.is_some() && !current => "resuming",
            (None, true) => "running",
        };
        let lose_if_now_secs = match (&checkpoint, leased) {
            (Some(c), true) => {
                let since = match (c.last_checkpoint_unix_ms.filter(|_| current), admitted) {
                    (Some(at), Some(start)) => Some(at.max(start)),
                    (at, start) => at.or(start),
                };
                since.map(|at| now_ms.saturating_sub(at) / 1000)
            }
            _ => None,
        };
        let next_checkpoint_in_secs = checkpoint
            .as_ref()
            .filter(|_| leased && current)
            .and_then(|c| c.next_checkpoint_eta_unix_ms)
            .map(|eta| eta.saturating_sub(now_ms).div_ceil(1000));
        let release_deadline_unix_ms = request.as_ref().and_then(|r| match r.release {
            ReleaseMode::NextCheckpoint => Some(r.requested_unix_ms.saturating_add(drain_max_ms)),
            ReleaseMode::Graceful => Some(
                r.release_since_unix_ms
                    .max(r.requested_unix_ms)
                    .saturating_add(r.grace_ms),
            ),
            _ => None,
        });
        out.push(GpuJob {
            job: e.job_id.clone(),
            node: e.node_idx,
            gpus: e.needs.gpu.count,
            class: e.class,
            preemptible: meta.preemptible,
            drain: meta.drain,
            state,
            release: request.as_ref().map(|r| r.release),
            release_requested_unix_ms: request.as_ref().map(|r| r.requested_unix_ms),
            release_asked: request.as_ref().and_then(|r| r.asked),
            release_fallback: request.as_ref().and_then(|r| r.fallback.clone()),
            release_deadline_unix_ms,
            checkpoint,
            lose_if_now_secs,
            next_checkpoint_in_secs,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::broker::presence::PresenceConfig;

    fn cfg(text: &str) -> PresenceConfig {
        PresenceConfig::from_toml(text).unwrap()
    }

    fn lease(job: &str, class: QueueClass, gpu: u32, preemptible: bool, at: u64) -> GpuLease {
        GpuLease {
            job_id: job.into(),
            node_idx: 0,
            lease_id: Some(format!("l-{job}")),
            class,
            gpu,
            preemptible,
            drain: false,
            admitted_ms: at,
            release: None,
            requested_ms: 0,
        }
    }

    const PRESENT_NO_GPU: &str = "[profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n";

    #[test]
    fn a_switch_takes_the_gpu_only_when_the_profiles_differ() {
        let c = cfg(PRESENT_NO_GPU);
        let why = takes_gpu(&c, QueueClass::Batch, 1).expect("present 0, away uncapped");
        assert!(why.contains("at most 0 GPU(s) while present"), "{why}");
        assert!(why.contains("no GPU cap while away"), "{why}");
        assert_eq!(takes_gpu(&c, QueueClass::Ci, 1), None, "ci is not capped");
        assert_eq!(takes_gpu(&c, QueueClass::Interactive, 1), None);
        let same = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n\
             [profiles.away]\nclasses = [\"batch\"]\ngpu = 1\n");
        assert_eq!(takes_gpu(&same, QueueClass::Batch, 2), None);
        let sub = cfg("[profiles.present]\nclasses = [\"ci\", \"batch\"]\nbatch = { gpu = 0 }\n");
        assert!(takes_gpu(&sub, QueueClass::Batch, 1).is_some());
        assert_eq!(takes_gpu(&sub, QueueClass::Ci, 1), None);
        assert_eq!(
            takes_gpu(&PresenceConfig::default(), QueueClass::Batch, 1),
            None
        );
        // A cap at the host's GPU count takes nothing; below it, it does.
        let one = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n");
        assert_eq!(takes_gpu(&one, QueueClass::Batch, 1), None);
        assert!(takes_gpu(&one, QueueClass::Batch, 2).is_some());
        // A trigger's profile (PT-GAME) can take the GPU whatever the state.
        let game = cfg("[profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
             [[triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n");
        let why = takes_gpu(&game, QueueClass::Batch, 1).expect("game takes the GPU");
        assert!(
            why.contains("under the game profile a trigger selects"),
            "{why}"
        );
        assert_eq!(takes_gpu(&game, QueueClass::Ci, 1), None, "game caps batch");
        let same = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n\
             [profiles.away]\nclasses = [\"batch\"]\ngpu = 0\n\
             [profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
             [[triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n");
        assert_eq!(takes_gpu(&same, QueueClass::Batch, 1), None, "0 everywhere");
    }

    #[test]
    fn the_newest_preemptible_leases_give_their_gpu_back_until_the_rest_fit() {
        let c = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n");
        let leases = vec![
            lease("old", QueueClass::Batch, 1, true, 100),
            lease("new", QueueClass::Batch, 1, true, 300),
            lease("mid", QueueClass::Batch, 1, true, 200),
            lease("ci", QueueClass::Ci, 1, false, 400),
        ];
        let p = pick(&c.present, &leases);
        assert_eq!(p.victims, vec![1, 2], "newest first, ci is not capped");
        assert!(p.stuck.is_empty());
        // Under away nothing is capped.
        assert_eq!(pick(&c.away, &leases), Pick::default());
    }

    #[test]
    fn a_lease_already_releasing_is_taken_first_and_not_asked_again() {
        let c = cfg("[profiles.present]\nclasses = [\"batch\"]\ngpu = 1\n");
        let mut leases = vec![
            lease("old", QueueClass::Batch, 1, true, 100),
            lease("new", QueueClass::Batch, 1, true, 300),
        ];
        // The newest is asked first.
        assert_eq!(pick(&c.present, &leases).victims, vec![1]);
        // A release under way on the older one goes first: no second node
        // is asked while it is on its way out.
        leases[0].release = Some(ReleaseMode::Graceful);
        assert_eq!(pick(&c.present, &leases).victims, vec![0]);
        let (actions, _) = plan(&c.present, ReleaseMode::Graceful, &leases, 1_000, 60_000);
        assert!(actions.is_empty(), "nothing new to ask: {actions:?}");
    }

    #[test]
    fn a_lease_that_is_not_preemptible_is_reported_not_taken() {
        let c = cfg(PRESENT_NO_GPU);
        let leases = vec![
            lease("keep", QueueClass::Batch, 1, false, 1),
            lease("go", QueueClass::Batch, 1, true, 0),
        ];
        let p = pick(&c.present, &leases);
        assert_eq!(p.victims, vec![1]);
        assert_eq!(p.stuck.len(), 1, "{p:?}");
        assert!(p.stuck[0].contains("no other node is preemptible"), "{p:?}");
    }

    #[test]
    fn a_class_cap_takes_only_that_class() {
        let c = cfg("[profiles.present]\nclasses = [\"ci\", \"batch\"]\nbatch = { gpu = 0 }\n");
        let leases = vec![
            lease("b", QueueClass::Batch, 1, true, 1),
            lease("c", QueueClass::Ci, 1, true, 2),
        ];
        assert_eq!(pick(&c.present, &leases).victims, vec![0]);
    }

    fn waiting(class: QueueClass, needs: &str, preemptible: bool) -> Waiting {
        let mut w = Waiting::new("t", class, needs.parse().unwrap(), 0);
        w.meta = blut_types::sched::TicketMeta::new().with_preemptible(preemptible);
        w
    }

    /// [`refusal`] on a host with one GPU.
    fn refusal_1(broker: &BrokerConfig, t: &Waiting) -> Option<String> {
        refusal(broker, t, 1)
    }

    #[test]
    fn only_a_gpu_node_that_is_not_preemptible_is_refused() {
        let broker = BrokerConfig {
            presence: cfg(PRESENT_NO_GPU),
            ..BrokerConfig::default()
        };
        let refused = refusal_1(&broker, &waiting(QueueClass::Batch, "gpu=1", false))
            .expect("a GPU batch node that is not preemptible");
        assert!(refused.contains("not preemptible"), "{refused}");
        assert!(refused.contains("preemptible = true"), "{refused}");
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Batch, "gpu=1", true)),
            None
        );
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Batch, "cpu=1", false)),
            None
        );
        assert_eq!(
            refusal_1(&broker, &waiting(QueueClass::Ci, "gpu=1", false)),
            None
        );
        let mut nested = waiting(QueueClass::Batch, "gpu=1", false);
        nested.nested = true;
        assert_eq!(refusal_1(&broker, &nested), None);
    }

    #[test]
    fn requests_round_trip_and_belong_to_their_lease() {
        let dir = tempfile::tempdir().unwrap();
        let req = PreemptRequest {
            schema: REQUEST_SCHEMA.into(),
            job_id: "j1".into(),
            node_idx: 2,
            lease_id: Some("l".into()),
            requested_unix_ms: 5,
            grace_ms: 1000,
            profile: "present".into(),
            reason: "r".into(),
            release: ReleaseMode::NextCheckpoint,
            asked: None,
            fallback: None,
            source: "default".into(),
            release_since_unix_ms: 5,
        };
        write_request(dir.path(), &req).unwrap();
        assert_eq!(list_requests(dir.path()), vec![("j1".to_string(), 2)]);
        assert_eq!(read_request(dir.path(), "j1", 2), Some(req.clone()));
        assert_eq!(
            request_for_lease(dir.path(), "j1", 2, Some("l")),
            Some(req.clone())
        );
        assert_eq!(
            request_for_lease(dir.path(), "j1", 2, Some("other")),
            None,
            "a request left for an earlier lease is not this lease's"
        );
        remove_request_of_lease(dir.path(), "j1", 2, Some("other"));
        assert_eq!(list_requests(dir.path()).len(), 1);
        remove_request_of_lease(dir.path(), "j1", 2, Some("l"));
        assert!(list_requests(dir.path()).is_empty());
        assert_eq!(request_path(dir.path(), "../x", 0), None);
        // A request from before release modes means graceful.
        let old = r#"{"schema":"blut.preempt-request/v1","job_id":"j","node_idx":0,
            "requested_unix_ms":1,"grace_ms":2,"profile":"present","reason":"r"}"#;
        let old: PreemptRequest = serde_json::from_str(old).unwrap();
        assert_eq!(old.release, ReleaseMode::Graceful);
    }

    // ── Release modes (P12) ─────────────────────────────────────────────

    fn releasing(mut l: GpuLease, mode: ReleaseMode, at: u64) -> GpuLease {
        l.release = Some(mode);
        l.requested_ms = at;
        l
    }

    fn draining(job: &str, at: u64) -> GpuLease {
        let mut l = lease(job, QueueClass::Batch, 1, true, 1);
        l.drain = true;
        releasing(l, ReleaseMode::NextCheckpoint, at)
    }

    const MIN: u64 = 60_000;

    #[test]
    fn each_mode_is_asked_and_next_checkpoint_falls_back_without_drain() {
        let c = cfg(PRESENT_NO_GPU);
        let mut drains = lease("d", QueueClass::Batch, 1, true, 1);
        drains.drain = true;
        for mode in ReleaseMode::ALL {
            let (actions, stuck) = plan(&c.present, mode, &[drains.clone()], 0, MIN);
            assert!(stuck.is_empty());
            assert_eq!(
                actions,
                vec![ReleaseAction::Request {
                    lease: 0,
                    release: mode,
                    asked: mode,
                    fallback: None
                }]
            );
        }
        let plain = lease("p", QueueClass::Batch, 1, true, 1);
        let (actions, _) = plan(&c.present, ReleaseMode::NextCheckpoint, &[plain], 0, MIN);
        assert_eq!(
            actions,
            vec![ReleaseAction::Request {
                lease: 0,
                release: ReleaseMode::Graceful,
                asked: ReleaseMode::NextCheckpoint,
                fallback: Some(NO_DRAIN)
            }],
            "a node without drain = true gets graceful, and the plan says why"
        );
    }

    #[test]
    fn a_stronger_mode_escalates_and_a_weaker_one_never_downgrades() {
        let c = cfg(PRESENT_NO_GPU);
        let d = draining("d", 1_000);
        let (actions, _) = plan(
            &c.present,
            ReleaseMode::Now,
            std::slice::from_ref(&d),
            2_000,
            MIN,
        );
        assert!(
            matches!(
                &actions[..],
                [ReleaseAction::Escalate { lease: 0, from: ReleaseMode::NextCheckpoint, to: ReleaseMode::Now, why }]
                    if why.contains("now was asked")
            ),
            "{actions:?}"
        );
        let (actions, _) = plan(
            &c.present,
            ReleaseMode::Graceful,
            std::slice::from_ref(&d),
            2_000,
            MIN,
        );
        assert!(
            matches!(
                &actions[..],
                [ReleaseAction::Escalate {
                    to: ReleaseMode::Graceful,
                    ..
                }]
            ),
            "{actions:?}"
        );
        // The same mode, or a milder one, changes nothing.
        assert!(
            plan(&c.present, ReleaseMode::NextCheckpoint, &[d], 2_000, MIN)
                .0
                .is_empty()
        );
        let stopping = releasing(
            lease("g", QueueClass::Batch, 1, true, 1),
            ReleaseMode::Graceful,
            0,
        );
        for mild in [ReleaseMode::NextCheckpoint, ReleaseMode::Graceful] {
            assert!(
                plan(&c.present, mild, std::slice::from_ref(&stopping), 1, MIN)
                    .0
                    .is_empty(),
                "{mild} never lowers graceful"
            );
        }
        let (actions, _) = plan(&c.present, ReleaseMode::Now, &[stopping], 1, MIN);
        assert!(
            matches!(
                &actions[..],
                [ReleaseAction::Escalate {
                    from: ReleaseMode::Graceful,
                    to: ReleaseMode::Now,
                    ..
                }]
            ),
            "{actions:?}"
        );
    }

    #[test]
    fn a_drain_past_drain_max_becomes_graceful() {
        let c = cfg(PRESENT_NO_GPU);
        let d = draining("d", 1_000);
        assert!(
            plan(
                &c.present,
                ReleaseMode::NextCheckpoint,
                std::slice::from_ref(&d),
                1_000 + MIN - 1,
                MIN
            )
            .0
            .is_empty(),
            "not yet"
        );
        let (actions, _) = plan(
            &c.present,
            ReleaseMode::NextCheckpoint,
            std::slice::from_ref(&d),
            1_000 + MIN,
            MIN,
        );
        assert!(
            matches!(
                &actions[..],
                [ReleaseAction::Escalate { from: ReleaseMode::NextCheckpoint, to: ReleaseMode::Graceful, why, .. }]
                    if why.contains("drain_max_secs")
            ),
            "{actions:?}"
        );
        // A stronger mode asked at the same time wins over the timeout.
        let (actions, _) = plan(&c.present, ReleaseMode::Now, &[d], 1_000 + MIN, MIN);
        assert!(
            matches!(
                &actions[..],
                [ReleaseAction::Escalate {
                    to: ReleaseMode::Now,
                    ..
                }]
            ),
            "{actions:?}"
        );
    }

    #[test]
    fn giving_the_gpu_back_cancels_a_drain_but_not_a_signal() {
        let c = cfg(PRESENT_NO_GPU);
        let leases = vec![
            draining("d", 1),
            releasing(
                lease("g", QueueClass::Batch, 1, true, 2),
                ReleaseMode::Graceful,
                1,
            ),
            releasing(
                lease("n", QueueClass::Batch, 1, true, 3),
                ReleaseMode::Now,
                1,
            ),
        ];
        let (actions, _) = plan(&c.away, ReleaseMode::Now, &leases, 10, MIN);
        assert_eq!(actions, vec![ReleaseAction::Cancel { lease: 0 }]);
        // Still taken: nothing is cancelled.
        let (actions, _) = plan(&c.present, ReleaseMode::NextCheckpoint, &leases, 10, MIN);
        assert!(actions.is_empty(), "{actions:?}");
    }

    fn status_file(dir: &Path, body: &[u8]) -> PathBuf {
        let path = dir.join("checkpoint-status.json");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn a_checkpoint_status_keeps_only_its_numbers() {
        let dir = tempfile::tempdir().unwrap();
        let path = status_file(
            dir.path(),
            br#"{"schema":"blut.checkpoint-status/v1","step":120,"last_checkpoint_step":100,
                "last_checkpoint_unix_ms":1000,"next_checkpoint_step":"soon",
                "next_checkpoint_eta_unix_ms":-5,"updated_unix_ms":1.5,"evil":"\u001b[2J"}"#,
        );
        let got = read_checkpoint_status(&path).unwrap();
        assert_eq!(
            got,
            CheckpointStatus {
                schema: STATUS_SCHEMA,
                step: Some(120),
                last_checkpoint_step: Some(100),
                last_checkpoint_unix_ms: Some(1000),
                next_checkpoint_step: None,
                next_checkpoint_eta_unix_ms: None,
                updated_unix_ms: None,
            },
            "a string, a negative number and a fraction are dropped; unknown keys too"
        );
        let huge = status_file(
            dir.path(),
            br#"{"schema":"blut.checkpoint-status/v1","step":1e300,"last_checkpoint_step":184467440737095516160}"#,
        );
        let got = read_checkpoint_status(&huge).unwrap();
        assert_eq!((got.step, got.last_checkpoint_step), (None, None));
    }

    #[test]
    fn a_malicious_checkpoint_status_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        // Larger than the bound.
        let mut big = br#"{"schema":"blut.checkpoint-status/v1","pad":""#.to_vec();
        big.extend(std::iter::repeat_n(b'a', MAX_STATUS_BYTES as usize));
        big.extend(br#""}"#);
        let path = status_file(dir.path(), &big);
        let err = read_checkpoint_status(&path).unwrap_err();
        assert!(err.contains("bytes"), "{err}");
        for (body, want) in [
            (&b"[1,2]"[..], "not a JSON object"),
            (b"step=3", "not JSON"),
            (br#"{"step":3}"#, "schema"),
            (br#"{"schema":"other/v1","step":3}"#, "schema"),
        ] {
            let path = status_file(dir.path(), body);
            let err = read_checkpoint_status(&path).unwrap_err();
            assert!(err.contains(want), "{err}");
        }
        // A symlink is never followed, even to a good file.
        let good = dir.path().join("good.json");
        std::fs::write(&good, br#"{"schema":"blut.checkpoint-status/v1","step":1}"#).unwrap();
        assert!(read_checkpoint_status(&good).is_ok());
        #[cfg(unix)]
        {
            let link = dir.path().join("link.json");
            std::os::unix::fs::symlink(&good, &link).unwrap();
            let err = read_checkpoint_status(&link).unwrap_err();
            assert!(err.contains("symlink"), "{err}");
            // A FIFO neither blocks nor passes.
            let fifo = dir.path().join("fifo.json");
            nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).unwrap();
            let err = read_checkpoint_status(&fifo).unwrap_err();
            assert!(err.contains("regular file"), "{err}");
        }
        assert!(read_checkpoint_status(&dir.path().join("missing")).is_err());
    }

    #[test]
    fn the_handoff_files_start_clean_and_the_drain_file_says_who_asked() {
        let dir = tempfile::tempdir().unwrap();
        let h = Handoff::of(dir.path(), 3);
        assert!(h.drain_file.ends_with("gpu-handoff/3/drain.json"));
        h.prepare(false).unwrap();
        std::fs::write(&h.drain_file, "left over").unwrap();
        std::fs::write(&h.status_file, "{}").unwrap();
        h.prepare(true).unwrap();
        assert!(!h.drain_file.exists(), "no drain file at launch");
        assert!(h.status_file.exists(), "a resume keeps the last status");
        h.prepare(false).unwrap();
        assert!(!h.status_file.exists(), "a fresh start drops it");
        let req = PreemptRequest {
            schema: REQUEST_SCHEMA.into(),
            job_id: "j".into(),
            node_idx: 3,
            lease_id: None,
            requested_unix_ms: 42,
            grace_ms: 1,
            profile: "game".into(),
            reason: "the game profile takes the GPU".into(),
            release: ReleaseMode::NextCheckpoint,
            asked: None,
            fallback: None,
            source: String::new(),
            release_since_unix_ms: 42,
        };
        h.drain(&req).unwrap();
        let v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&h.drain_file).unwrap()).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "schema": DRAIN_SCHEMA,
                "requested_unix_ms": 42,
                "reason": "the game profile takes the GPU",
                "profile": "game",
            })
        );
        h.undrain().unwrap();
        h.undrain().unwrap();
        assert!(!h.drain_file.exists());
    }
}
