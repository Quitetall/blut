// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Supersede (0.4 scheduling track, docs/HOST_SCHEDULING.md,
//! `[queue.supersede]`): a launch filed with a later generation of a
//! supersede key replaces the live work of earlier generations of the same
//! key and the same ref.
//!
//! Three parts, split by the lock they run under:
//!
//! - [`mark`] (sync, under `ledger.lock`) finds the victims among the live
//!   tickets, leases and `launch.json` of live jobs. In `report` mode it
//!   writes a `supersede` event per victim and nothing else. In `enforce`
//!   mode it also writes `superseded/<job>.json` and returns the jobs to
//!   cancel.
//! - [`cancel_victims`] (async, outside the lock) records
//!   `CancelOrigin::Supersede` for each victim, then cancels it through
//!   [`crate::jobs::cancel_job`], which stops its driver and any unit its
//!   stages left behind.
//! - [`check`] (under `ledger.lock`, each poll) withdraws a waiting ticket
//!   whose job has a marker.
//!
//! A victim has an EQUAL key, an EQUAL `ref_name` and a SMALLER generation,
//! is in one of the configured classes, and its ref matches no `protect`
//! glob. Equal generations (reruns) never supersede each other. `protect`
//! matches `ref_name`, never the key. The engine never reads `GITHUB_*`:
//! keys, refs and generations come from the launch flags.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::queue::{QueueEntry, QueueEntryState};
use blut_types::sched::{CancelOrigin, LeaseParentRef, SupersedeTag, TicketMeta};
use serde::{Deserialize, Serialize};

use super::queue_policy::Waiting;
use crate::config::broker::policy::{SupersedeConfig, SupersedeMode};
use crate::error::{Result, TrainError};
use crate::jobs::JobState;

/// The markers of jobs a later generation replaced, under the admission
/// state directory.
const SUPERSEDED: &str = "superseded";
const TICKETS: &str = "tickets";
const LEASES: &str = "leases";
const MARKER_SCHEMA: &str = "blut.ledger.superseded/v1";
/// Markers older than this are removed by the next [`mark`]: by then the
/// job they name has long been withdrawn or cancelled.
const MARKER_TTL: Duration = Duration::from_secs(7 * 86_400);
/// How long a superseded driver has to stop before SIGKILL (`blut cancel`'s
/// default).
const CANCEL_GRACE: Duration = Duration::from_secs(10);

/// `superseded/<job>.json`: why `job_id` is superseded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Marker {
    schema: String,
    job_id: String,
    by_job: String,
    key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ref_name: Option<String>,
    generation: u64,
    by_generation: u64,
    at_ms: u64,
}

/// What [`mark`] reads of a ticket or lease file, leniently.
#[derive(Debug, Deserialize)]
struct LedgerFile {
    job_id: String,
    #[serde(default)]
    node_idx: u32,
    #[serde(default)]
    class: QueueClass,
    #[serde(default)]
    enqueued_ms: u64,
    #[serde(default)]
    boot_id: Option<String>,
    #[serde(default)]
    meta: TicketMeta,
    #[serde(default)]
    parent: Option<LeaseParentRef>,
}

/// What [`mark`] reads of a job's `launch.json`, leniently.
#[derive(Debug, Default, Deserialize)]
struct LaunchFile {
    #[serde(default)]
    class: Option<QueueClass>,
    #[serde(default)]
    boot_id: Option<String>,
    #[serde(default)]
    ticket: TicketMeta,
}

/// Mark the earlier generations of `meta`'s key superseded by `job` (sync,
/// called under `ledger.lock`). `report` writes one `supersede` event per
/// victim; `enforce` also writes each victim's marker and returns the jobs
/// to cancel (all of them, or only the waiting ones without
/// `cancel_running`). `off`, or no tag, does nothing.
pub(crate) fn mark(
    dir: &Path,
    meta: &TicketMeta,
    job: &str,
    cfg: &SupersedeConfig,
) -> Result<Vec<String>> {
    if cfg.mode == SupersedeMode::Off || meta.supersede.is_none() {
        return Ok(Vec::new());
    }
    let jobs_dir = crate::paths::jobs_dir()?;
    let boot = crate::host_identity::boot_id();
    mark_in(dir, &jobs_dir, boot.as_deref(), meta, job, cfg, now_ms())
}

/// [`mark`] with its inputs explicit.
fn mark_in(
    dir: &Path,
    jobs_dir: &Path,
    boot: Option<&str>,
    meta: &TicketMeta,
    job: &str,
    cfg: &SupersedeConfig,
    now: u64,
) -> Result<Vec<String>> {
    let Some(tag) = meta.supersede.as_ref() else {
        return Ok(Vec::new());
    };
    if cfg.mode == SupersedeMode::Off {
        return Ok(Vec::new());
    }
    let entries: Vec<QueueEntry> = live_entries(dir, jobs_dir, boot)
        .into_iter()
        .filter(|e| e.job_id != job)
        .collect();
    let mut by_job: BTreeMap<&str, (u64, bool)> = BTreeMap::new();
    for entry in matching(&entries, tag, cfg) {
        let generation = entry
            .meta
            .as_ref()
            .and_then(|m| m.supersede.as_ref())
            .map_or(0, |t| t.generation);
        let running = entry.state == QueueEntryState::Leased;
        let slot = by_job
            .entry(entry.job_id.as_str())
            .or_insert((generation, false));
        slot.0 = slot.0.max(generation);
        slot.1 |= running;
    }
    if by_job.is_empty() {
        return Ok(Vec::new());
    }
    let enforce = cfg.mode == SupersedeMode::Enforce;
    let markers = dir.join(SUPERSEDED);
    if enforce {
        std::fs::create_dir_all(&markers).map_err(|e| io_error(&markers, e))?;
        prune_markers(&markers);
    }
    let mut cancel = Vec::new();
    for (victim, (generation, running)) in by_job {
        let cancelled = enforce && (cfg.cancel_running || !running);
        if cancelled {
            if !safe_job_id(victim) {
                tracing::warn!("supersede: not a job id: {victim:?}");
                continue;
            }
            let marker = Marker {
                schema: MARKER_SCHEMA.to_string(),
                job_id: victim.to_string(),
                by_job: job.to_string(),
                key: tag.key.clone(),
                ref_name: tag.ref_name.clone(),
                generation,
                by_generation: tag.generation,
                at_ms: now,
            };
            write_json_atomic(&markers.join(format!("{victim}.json")), &marker)?;
            cancel.push(victim.to_string());
        }
        super::ledger::append_event(
            dir,
            serde_json::json!({
                "at_ms": now,
                "event": blut_types::sched::EVENT_SUPERSEDE,
                "mode": if enforce { "enforce" } else { "report" },
                "job_id": victim,
                "by_job": job,
                "key": tag.key,
                "ref_name": tag.ref_name,
                "generation": generation,
                "by_generation": tag.generation,
                "running": running,
                "cancelled": cancelled,
            }),
        );
    }
    Ok(cancel)
}

/// A waiting ticket's job that a later generation superseded ([`superseded`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Superseded {
    /// The job of the later generation.
    pub(crate) by_job: String,
    /// Why, for messages.
    pub(crate) why: String,
}

/// Why `t` is superseded ([`superseded`]'s message).
#[cfg(test)]
pub(crate) fn check(dir: &Path, t: &Waiting) -> Option<String> {
    superseded(dir, t).map(|s| s.why)
}

/// Whether `t` is superseded, when its job has a marker (its ticket is then
/// withdrawn), with the job that supersedes it and why. Only a ticket with a
/// supersede tag can have one.
pub(crate) fn superseded(dir: &Path, t: &Waiting) -> Option<Superseded> {
    t.meta.supersede.as_ref()?;
    let markers = dir.join(SUPERSEDED);
    if !markers.is_dir() {
        return None;
    }
    let ticket = dir.join(TICKETS).join(format!("{}.json", t.id));
    let file: LedgerFile = serde_json::from_slice(&std::fs::read(ticket).ok()?).ok()?;
    if !safe_job_id(&file.job_id) {
        return None;
    }
    let body = std::fs::read(markers.join(format!("{}.json", file.job_id))).ok()?;
    let marker: Marker = serde_json::from_slice(&body).ok()?;
    Some(Superseded {
        why: format!(
            "{} (generation {}) replaces {} (generation {}) of {}",
            marker.by_job, marker.by_generation, marker.job_id, marker.generation, marker.key
        ),
        by_job: marker.by_job,
    })
}

/// The jobs among `entries` that `tag` supersedes (pure), sorted and
/// without repeats: same key, same `ref_name`, a smaller generation, a
/// configured class, a ref no `protect` glob matches, and not nested under
/// a lease (a nested launch goes with its parent). None when `mode = "off"`.
#[allow(dead_code)] // read by S4-gha-live and S3-sim
pub(crate) fn victims(
    entries: &[QueueEntry],
    tag: &SupersedeTag,
    cfg: &SupersedeConfig,
) -> Vec<String> {
    if cfg.mode == SupersedeMode::Off {
        return Vec::new();
    }
    matching(entries, tag, cfg)
        .map(|e| e.job_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn matching<'a>(
    entries: &'a [QueueEntry],
    tag: &'a SupersedeTag,
    cfg: &'a SupersedeConfig,
) -> impl Iterator<Item = &'a QueueEntry> + 'a {
    entries.iter().filter(move |entry| {
        let Some(theirs) = entry.meta.as_ref().and_then(|m| m.supersede.as_ref()) else {
            return false;
        };
        entry.parent.is_none()
            && cfg.classes.contains(&entry.class)
            && theirs.key == tag.key
            && theirs.ref_name == tag.ref_name
            && theirs.generation < tag.generation
            && !protected(theirs.ref_name.as_deref(), cfg.protect())
    })
}

/// Whether `ref_name` matches a `protect` glob (`*` any run of characters,
/// `?` any one). A tag without a ref matches none.
fn protected(ref_name: Option<&str>, protect: &[String]) -> bool {
    ref_name.is_some_and(|r| protect.iter().any(|glob| wildcard_match(glob, r)))
}

fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    let (mut pi, mut ni) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ni));
            pi += 1;
        } else if let Some((sp, sn)) = star {
            pi = sp + 1;
            ni = sn + 1;
            star = Some((sp, sn + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

/// Cancel `victims`, recording `CancelOrigin::Supersede { by_job }` first.
/// Runs outside `ledger.lock`. Failures are logged.
pub(crate) async fn cancel_victims(victims: Vec<String>, by_job: String) {
    let origin = CancelOrigin::supersede(by_job.clone());
    for victim in victims {
        if let Err(e) = crate::cancel_origin::record(&victim, &origin) {
            tracing::warn!("record that {by_job} supersedes {victim}: {e}");
        }
        match crate::jobs::cancel_job(&victim, CANCEL_GRACE).await {
            Ok(()) => tracing::info!("{victim} cancelled: superseded by {by_job}"),
            Err(e) => tracing::warn!("cancel {victim}, superseded by {by_job}: {e}"),
        }
    }
}

// ── Scans ──────────────────────────────────────────────────────────────────

/// Every entry of a job that is not finished: its tickets (waiting), its
/// leases (leased) and, for a job with neither, its `launch.json` (leased
/// while the job runs or is paused, else waiting). Entries of an earlier
/// boot are left out.
fn live_entries(dir: &Path, jobs_dir: &Path, boot: Option<&str>) -> Vec<QueueEntry> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for (sub, state) in [
        (TICKETS, QueueEntryState::Waiting),
        (LEASES, QueueEntryState::Leased),
    ] {
        for file in read_ledger_files(&dir.join(sub)) {
            if super::ledger::is_previous_boot(file.boot_id.as_deref(), boot)
                || job_state(jobs_dir, &file.job_id).is_some_and(finished)
            {
                continue;
            }
            seen.insert(file.job_id.clone());
            let mut entry = QueueEntry::new(
                file.job_id,
                file.node_idx,
                file.class,
                ResourceNeeds::new(),
                file.enqueued_ms,
            );
            entry.state = state;
            entry.boot_id = file.boot_id;
            entry.meta = Some(file.meta);
            entry.parent = file.parent;
            out.push(entry);
        }
    }
    let Ok(read) = std::fs::read_dir(jobs_dir) else {
        return out;
    };
    for dirent in read.flatten() {
        let Ok(job_id) = dirent.file_name().into_string() else {
            continue;
        };
        if seen.contains(&job_id) || !safe_job_id(&job_id) {
            continue;
        }
        let Some(state) = job_state(jobs_dir, &job_id) else {
            continue;
        };
        if finished(state) {
            continue;
        }
        let Ok(body) = std::fs::read(dirent.path().join("launch.json")) else {
            continue;
        };
        let Ok(launch) = serde_json::from_slice::<LaunchFile>(&body) else {
            continue;
        };
        if launch.ticket.supersede.is_none()
            || super::ledger::is_previous_boot(launch.boot_id.as_deref(), boot)
        {
            continue;
        }
        let mut entry = QueueEntry::new(
            job_id,
            0,
            launch.class.unwrap_or_default(),
            ResourceNeeds::new(),
            0,
        );
        entry.state = if matches!(state, JobState::Running | JobState::Paused) {
            QueueEntryState::Leased
        } else {
            QueueEntryState::Waiting
        };
        entry.boot_id = launch.boot_id;
        entry.meta = Some(launch.ticket);
        out.push(entry);
    }
    out
}

fn read_ledger_files(dir: &Path) -> Vec<LedgerFile> {
    let Ok(read) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    read.flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "json")
                && !p
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        })
        .filter_map(|p| serde_json::from_slice(&std::fs::read(p).ok()?).ok())
        .collect()
}

/// The state `<jobs_dir>/<job>/state` records, if it reads.
fn job_state(jobs_dir: &Path, job_id: &str) -> Option<JobState> {
    if !safe_job_id(job_id) {
        return None;
    }
    let body = std::fs::read_to_string(jobs_dir.join(job_id).join("state")).ok()?;
    JobState::parse_label(&body)
}

fn finished(state: JobState) -> bool {
    matches!(
        state,
        JobState::Done | JobState::Failed | JobState::Cancelled
    )
}

/// A job id that is safe as one path component.
fn safe_job_id(job_id: &str) -> bool {
    !job_id.is_empty()
        && job_id != "."
        && job_id != ".."
        && job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// Remove markers older than [`MARKER_TTL`]. Best effort.
fn prune_markers(markers: &Path) {
    let Ok(read) = std::fs::read_dir(markers) else {
        return;
    };
    for dirent in read.flatten() {
        let old = dirent
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age > MARKER_TTL);
        if old {
            let _ = std::fs::remove_file(dirent.path());
        }
    }
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let body = serde_json::to_vec_pretty(value)
        .map_err(|e| TrainError::other(format!("encode {}: {e}", path.display())))?;
    let tmp: PathBuf = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, body).map_err(|e| io_error(&tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io_error(path, e)
    })
}

fn io_error(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::sched::supersede_key;

    fn cfg(mode: SupersedeMode, protect: &[&str]) -> SupersedeConfig {
        SupersedeConfig {
            mode,
            classes: vec![QueueClass::Ci],
            cancel_running: true,
            protect: Some(protect.iter().map(|s| s.to_string()).collect()),
        }
    }

    fn tag(key: &str, generation: u64, r: Option<&str>) -> SupersedeTag {
        let t = SupersedeTag::new(key, generation);
        match r {
            Some(r) => t.with_ref_name(r),
            None => t,
        }
    }

    fn entry(job: &str, class: QueueClass, t: Option<SupersedeTag>) -> QueueEntry {
        let mut e = QueueEntry::new(job, 0, class, ResourceNeeds::new(), 0);
        e.meta = Some(match t {
            Some(t) => TicketMeta::default().with_supersede(t),
            None => TicketMeta::default(),
        });
        e
    }

    #[test]
    fn victims_table() {
        let a = Some("refs/heads/a");
        let b = Some("refs/heads/b");
        let enforce = cfg(SupersedeMode::Enforce, &[]);
        // (name, entry, new tag, config, superseded)
        let cases: Vec<(&str, QueueEntry, SupersedeTag, SupersedeConfig, bool)> = vec![
            (
                "lower generation, same key and ref",
                entry("j", QueueClass::Ci, Some(tag("k", 1, a))),
                tag("k", 2, a),
                enforce.clone(),
                true,
            ),
            (
                "equal generation (a rerun)",
                entry("j", QueueClass::Ci, Some(tag("k", 2, a))),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "higher generation",
                entry("j", QueueClass::Ci, Some(tag("k", 3, a))),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "other key",
                entry("j", QueueClass::Ci, Some(tag("k2", 1, a))),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "same caller-made key, other ref",
                entry("j", QueueClass::Ci, Some(tag("k", 1, a))),
                tag("k", 2, b),
                enforce.clone(),
                false,
            ),
            (
                "ref on one side only",
                entry("j", QueueClass::Ci, Some(tag("k", 1, None))),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "neither has a ref",
                entry("j", QueueClass::Ci, Some(tag("k", 1, None))),
                tag("k", 2, None),
                enforce.clone(),
                true,
            ),
            (
                "class not configured",
                entry("j", QueueClass::Batch, Some(tag("k", 1, a))),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "no tag",
                entry("j", QueueClass::Ci, None),
                tag("k", 2, a),
                enforce.clone(),
                false,
            ),
            (
                "protected ref (glob)",
                entry("j", QueueClass::Ci, Some(tag("k", 1, a))),
                tag("k", 2, a),
                cfg(SupersedeMode::Enforce, &["refs/heads/*"]),
                false,
            ),
            (
                "protect matches the ref, never the key",
                entry("j", QueueClass::Ci, Some(tag("refs/heads/a", 1, Some("x")))),
                tag("refs/heads/a", 2, Some("x")),
                cfg(SupersedeMode::Enforce, &["refs/heads/a"]),
                true,
            ),
            (
                "report mode still names victims",
                entry("j", QueueClass::Ci, Some(tag("k", 1, a))),
                tag("k", 2, a),
                cfg(SupersedeMode::Report, &[]),
                true,
            ),
            (
                "off names none",
                entry("j", QueueClass::Ci, Some(tag("k", 1, a))),
                tag("k", 2, a),
                cfg(SupersedeMode::Off, &[]),
                false,
            ),
        ];
        for (name, e, t, c, want) in cases {
            let got = victims(std::slice::from_ref(&e), &t, &c);
            assert_eq!(!got.is_empty(), want, "{name}: {got:?}");
        }
    }

    #[test]
    fn a_nested_entry_is_never_a_victim() {
        let mut e = entry("j", QueueClass::Ci, Some(tag("k", 1, None)));
        e.parent = Some(LeaseParentRef::new("l", "p", 0));
        let c = cfg(SupersedeMode::Enforce, &[]);
        assert!(victims(&[e], &tag("k", 2, None), &c).is_empty());
    }

    #[test]
    fn victims_are_sorted_without_repeats() {
        let c = cfg(SupersedeMode::Enforce, &[]);
        let t = tag("k", 9, None);
        let entries = vec![
            entry("j2", QueueClass::Ci, Some(tag("k", 1, None))),
            entry("j1", QueueClass::Ci, Some(tag("k", 2, None))),
            entry("j2", QueueClass::Ci, Some(tag("k", 1, None))),
        ];
        assert_eq!(victims(&entries, &t, &c), ["j1", "j2"]);
    }

    /// The tag S4-gha-live builds for HPR's main branch is protected by
    /// `refs/heads/main`, and the same workflow on a PR branch is not.
    #[test]
    fn the_gha_tag_of_main_is_protected() {
        let main = Some("refs/heads/main");
        let key = supersede_key(
            "github.com/Quitetall/HeterogeneousPhysicsRuntime",
            "ci.yml",
            main,
        );
        let c = cfg(SupersedeMode::Enforce, &["refs/heads/main"]);
        let old = entry("j", QueueClass::Ci, Some(tag(&key, 1, main)));
        assert!(victims(&[old], &tag(&key, 2, main), &c).is_empty());

        let pr = Some("refs/pull/7/merge");
        let key = supersede_key(
            "github.com/Quitetall/HeterogeneousPhysicsRuntime",
            "ci.yml",
            pr,
        );
        let old = entry("j", QueueClass::Ci, Some(tag(&key, 1, pr)));
        assert_eq!(victims(&[old], &tag(&key, 2, pr), &c), ["j"]);
    }

    #[test]
    fn wildcards() {
        assert!(wildcard_match("refs/heads/main", "refs/heads/main"));
        assert!(!wildcard_match("refs/heads/main", "refs/heads/mainx"));
        assert!(wildcard_match(
            "refs/heads/release/*",
            "refs/heads/release/1.0"
        ));
        assert!(wildcard_match("refs/tags/v?", "refs/tags/v1"));
        assert!(!wildcard_match("refs/tags/v?", "refs/tags/v10"));
        assert!(!protected(None, &["*".to_string()]));
    }

    // ── mark and check on a scratch ledger ──────────────────────────────

    struct Scratch {
        _tmp: tempfile::TempDir,
        dir: PathBuf,
        jobs: PathBuf,
    }

    impl Scratch {
        fn new() -> Self {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path().join("admission");
            let jobs = tmp.path().join("jobs");
            for d in [&dir.join(TICKETS), &dir.join(LEASES), &jobs] {
                std::fs::create_dir_all(d).unwrap();
            }
            Self {
                _tmp: tmp,
                dir,
                jobs,
            }
        }

        fn job(&self, id: &str, state: &str) {
            std::fs::create_dir_all(self.jobs.join(id)).unwrap();
            std::fs::write(self.jobs.join(id).join("state"), state).unwrap();
        }

        /// A ticket or lease file of `job` carrying `t`; returns its stem.
        fn entry(&self, sub: &str, job: &str, t: &SupersedeTag, boot: &str) -> String {
            let stem = format!("0000000000001-{job}-0");
            let body = serde_json::json!({
                "schema": "blut.ledger.ticket/v1",
                "job_id": job,
                "node_idx": 0,
                "stage": "s",
                "class": "ci",
                "needs": {},
                "enqueued_ms": 1,
                "pid": 1,
                "boot_id": boot,
                "host": "h",
                "meta": TicketMeta::default().with_supersede(t.clone()),
            });
            std::fs::write(
                self.dir.join(sub).join(format!("{stem}.json")),
                serde_json::to_vec(&body).unwrap(),
            )
            .unwrap();
            stem
        }

        fn launch(&self, job: &str, t: &SupersedeTag) {
            let body = serde_json::json!({
                "schema": "blut.launch/v1",
                "class": "ci",
                "code_identity": "x",
                "host": "h",
                "boot_id": "b",
                "ticket": TicketMeta::default().with_supersede(t.clone()),
            });
            std::fs::write(
                self.jobs.join(job).join("launch.json"),
                serde_json::to_vec(&body).unwrap(),
            )
            .unwrap();
        }

        fn mark(&self, t: SupersedeTag, job: &str, c: &SupersedeConfig) -> Vec<String> {
            let meta = TicketMeta::default().with_supersede(t);
            mark_in(&self.dir, &self.jobs, Some("b"), &meta, job, c, 42).unwrap()
        }

        fn events(&self) -> Vec<serde_json::Value> {
            std::fs::read_to_string(self.dir.join("events.jsonl"))
                .unwrap_or_default()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect()
        }

        fn waiting(&self, stem: &str, t: SupersedeTag) -> Waiting {
            Waiting::new(stem, QueueClass::Ci, ResourceNeeds::new(), 1)
                .with_meta(TicketMeta::default().with_supersede(t))
        }
    }

    #[test]
    fn enforce_marks_waiting_running_and_launch_only_jobs() {
        let s = Scratch::new();
        let old = tag("k", 1, Some("refs/heads/a"));
        for (job, state) in [("w", "running"), ("r", "running"), ("l", "running")] {
            s.job(job, state);
        }
        let ticket = s.entry(TICKETS, "w", &old, "b");
        s.entry(LEASES, "r", &old, "b");
        s.launch("l", &old);
        // Finished, an earlier boot, and equal generation: never victims.
        s.job("done", "done");
        s.entry(LEASES, "done", &old, "b");
        s.job("stale", "running");
        s.entry(LEASES, "stale", &old, "a-previous-boot");
        s.job("rerun", "running");
        s.entry(LEASES, "rerun", &tag("k", 2, Some("refs/heads/a")), "b");

        let got = s.mark(
            tag("k", 2, Some("refs/heads/a")),
            "new",
            &cfg(SupersedeMode::Enforce, &[]),
        );
        assert_eq!(got, ["l", "r", "w"]);
        for job in ["l", "r", "w"] {
            assert!(s.dir.join(SUPERSEDED).join(format!("{job}.json")).is_file());
        }
        let events = s.events();
        assert_eq!(events.len(), 3, "{events:?}");
        assert!(
            events.iter().all(|e| e["event"] == "supersede"
                && e["by_job"] == "new"
                && e["cancelled"] == true)
        );
        let why = check(&s.dir, &s.waiting(&ticket, old)).expect("withdrawn");
        assert!(why.contains("new"), "{why}");
    }

    #[test]
    fn without_cancel_running_only_waiting_jobs_are_cancelled() {
        let s = Scratch::new();
        let old = tag("k", 1, None);
        s.job("w", "running");
        s.job("r", "running");
        s.entry(TICKETS, "w", &old, "b");
        s.entry(LEASES, "r", &old, "b");
        let mut c = cfg(SupersedeMode::Enforce, &[]);
        c.cancel_running = false;
        assert_eq!(s.mark(tag("k", 2, None), "new", &c), ["w"]);
        assert!(!s.dir.join(SUPERSEDED).join("r.json").exists());
        let spared: Vec<_> = s
            .events()
            .into_iter()
            .filter(|e| e["job_id"] == "r")
            .collect();
        assert_eq!(spared.len(), 1);
        assert_eq!(spared[0]["running"], true);
        assert_eq!(spared[0]["cancelled"], false);
    }

    #[test]
    fn report_writes_events_only_and_off_nothing() {
        let s = Scratch::new();
        let old = tag("k", 1, None);
        s.job("w", "running");
        let ticket = s.entry(TICKETS, "w", &old, "b");
        assert!(
            s.mark(tag("k", 2, None), "new", &cfg(SupersedeMode::Off, &[]))
                .is_empty()
        );
        assert!(s.events().is_empty());
        assert!(
            s.mark(tag("k", 2, None), "new", &cfg(SupersedeMode::Report, &[]))
                .is_empty()
        );
        let events = s.events();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["mode"], "report");
        assert_eq!(events[0]["cancelled"], false);
        assert!(!s.dir.join(SUPERSEDED).exists());
        assert!(check(&s.dir, &s.waiting(&ticket, old)).is_none());
    }

    #[test]
    fn the_superseding_job_is_never_its_own_victim() {
        let s = Scratch::new();
        s.job("new", "running");
        s.entry(TICKETS, "new", &tag("k", 1, None), "b");
        assert!(
            s.mark(tag("k", 2, None), "new", &cfg(SupersedeMode::Enforce, &[]))
                .is_empty()
        );
    }

    #[test]
    fn check_ignores_tickets_without_a_tag_or_a_marker() {
        let s = Scratch::new();
        let old = tag("k", 1, None);
        s.job("w", "running");
        let ticket = s.entry(TICKETS, "w", &old, "b");
        std::fs::create_dir_all(s.dir.join(SUPERSEDED)).unwrap();
        assert!(check(&s.dir, &s.waiting(&ticket, old)).is_none());
        let untagged = Waiting::new(&ticket, QueueClass::Ci, ResourceNeeds::new(), 1);
        std::fs::write(s.dir.join(SUPERSEDED).join("w.json"), "{}").unwrap();
        assert!(check(&s.dir, &untagged).is_none());
    }
}
