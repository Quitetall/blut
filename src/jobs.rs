// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-job persistence on disk.
//!
//! One subdir per job under `paths::jobs_dir()`. Layout:
//!
//! ```text
//! <jobs_dir>/<id>/
//!     spec.json      — TrainSpec serialized at job start
//!     status.jsonl   — append-only StatusUpdate stream (one per line)
//!     pid            — child trainer.py pid; empty if foreground
//!     log.txt        — captured stderr from trainer (forwarded by
//!                      tracing in the foreground path)
//!     state          — one of: running | done | failed | cancelled
//! ```
//!
//! Job ids are timestamped + randomly suffixed so two jobs started
//! the same second don't collide. Stable sort order matches start
//! time when listing.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};
use crate::paths;
use crate::protocol::StatusUpdate;
use crate::spec::TrainSpec;
use crate::tenant::Tenant;

/// Compact, sortable job id: `YYYYMMDD-HHMMSS-NNNNNNNNN`.
///
/// The trailing nanoseconds field is monotonic-within-the-second
/// so lexicographic sort matches chronological order even when two
/// ids land in the same wall-clock second. Nanoseconds is 9 chars
/// of zero-padded decimal — wider than wall-clock precision but
/// keeps the format fixed-width.
pub fn new_job_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs();
    let nanos = now.subsec_nanos();
    let (y, m, d, h, mi, se) = unix_to_ymdhms(secs);
    format!("{y:04}{m:02}{d:02}-{h:02}{mi:02}{se:02}-{nanos:09}")
}

/// Lifecycle state for one job. Persisted as a single-word file so
/// `lamu-train jobs` doesn't need to parse JSON to filter.
///
/// `Queued` and `Paused` are display states of a live job (general runner,
/// #138 and #142): [`list_jobs`] derives them from a `running` job's status
/// stream and pause records. The on-disk state file is never written with
/// either.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum JobState {
    Running,
    Done,
    Failed,
    Cancelled,
    /// Live, but every waiting node is held by host admission.
    Queued,
    /// Live, with paused nodes.
    Paused,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Queued => "queued",
            Self::Paused => "paused",
        }
    }
    pub fn parse_label(s: &str) -> Option<Self> {
        match s.trim() {
            "running" => Some(Self::Running),
            "done" => Some(Self::Done),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            "queued" => Some(Self::Queued),
            "paused" => Some(Self::Paused),
            _ => None,
        }
    }

    /// The job's driver may still be working on it: running, queued or paused.
    pub fn is_live(self) -> bool {
        matches!(self, Self::Running | Self::Queued | Self::Paused)
    }
}

/// Lightweight summary of one job — what `lamu-train jobs` prints.
/// Built from on-disk state alone; no live process queries.
#[derive(Clone, Debug, Serialize)]
pub struct JobSummary {
    pub id: String,
    pub state: JobState,
    pub pid: Option<u32>,
    pub output_name: Option<String>,
    pub last_loss: Option<f32>,
    pub last_step: Option<u32>,
    pub final_loss: Option<f32>,
}

pub fn write_spec(job_id: &str, spec: &TrainSpec) -> Result<()> {
    let path = paths::job_dir(job_id)?.join("spec.json");
    let body = serde_json::to_vec_pretty(spec)
        .map_err(|e| TrainError::other(format!("serialize spec: {e}")))?;
    std::fs::write(&path, body).map_err(|e| TrainError::Io { path, source: e })
}

pub fn read_spec(job_id: &str) -> Result<TrainSpec> {
    let path = paths::job_dir(job_id)?.join("spec.json");
    let body = std::fs::read(&path).map_err(|e| TrainError::Io {
        path: path.clone(),
        source: e,
    })?;
    serde_json::from_slice(&body).map_err(|e| TrainError::other(format!("parse spec.json: {e}")))
}

/// Persist the owning tenant beside the job's other canonical filesystem
/// records. Lineage is a rebuildable index, so it must be able to recover the
/// tenant from disk rather than from an in-memory launch argument.
pub fn write_tenant(job_id: &str, tenant: &Tenant) -> Result<()> {
    let path = paths::job_dir(job_id)?.join("tenant");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, tenant.to_string()).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| TrainError::Io { path, source })
}

/// Read a job's owning tenant. Jobs created before ADR 0096 have no marker and
/// belong to the flat `default` namespace. A present but invalid marker is
/// refused fail-closed; it is never silently coerced to default.
pub fn read_tenant(job_id: &str) -> Result<Tenant> {
    // Read paths must never materialize job state. In particular, the web
    // export sidecar calls this before serving status; using `job_dir()` here
    // used to turn a GET for an unknown id into an empty on-disk job.
    let path = paths::jobs_dir()?.join(job_id).join("tenant");
    let body = match std::fs::read_to_string(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Tenant::default()),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let label = body.trim();
    Tenant::parse(label)
        .filter(|tenant| tenant.to_string() == label)
        .ok_or_else(|| {
            TrainError::other(format!(
                "invalid tenant marker '{}' at {}",
                label,
                path.display()
            ))
        })
}

/// What a job's launch knew about itself, recorded once when execution starts.
///
/// The lineage index is rebuilt from job directories, so anything it reports
/// about a run has to be on disk in the job directory. It used to probe the
/// indexing process instead: `git rev-parse HEAD` of whatever directory
/// `blut` happened to run in, and "now" as the end time. A `lineage reindex`
/// from another checkout rewrote every historical run's git SHA, and the
/// start time was never recorded at all, so no SLA rule could ever match.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LaunchProvenance {
    /// `git rev-parse HEAD` of the launch directory, when it is a repository.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    /// The engine build commit (`BLUT_GIT_HASH`) of the binary that launched
    /// the job.
    pub blut_build: String,
    /// The code identity folded into every stage cache key: the engine and
    /// each registered cookbook by name, version, build commit and dirty
    /// digest. Absent on jobs launched before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_identity: Option<crate::framework::code_identity::CodeIdentity>,
    /// Unix seconds when execution started.
    pub started_unix: i64,
    /// The repository the job was launched from (#141): the remote URL of
    /// the launch directory's git toplevel, credentials removed, else the
    /// toplevel path. Absent outside a repository and on jobs launched
    /// before it was recorded. Duration history is keyed on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
}

const PROVENANCE_FILE: &str = "provenance.json";

/// Record [`LaunchProvenance`] for a job that is starting. Written once: a
/// `plan resume` keeps the original launch's record.
pub(crate) fn write_provenance(job_id: &str, git_sha: Option<String>) -> Result<()> {
    let path = paths::job_dir(job_id)?.join(PROVENANCE_FILE);
    if path.exists() {
        return Ok(());
    }
    let record = LaunchProvenance {
        git_sha,
        blut_build: env!("BLUT_GIT_HASH").to_string(),
        code_identity: Some(crate::framework::code_identity::current().clone()),
        started_unix: jiff::Timestamp::now().as_second(),
        repo: crate::broker::history::launch_repo(),
    };
    let body = serde_json::to_vec_pretty(&record)
        .map_err(|e| TrainError::other(format!("serialize {PROVENANCE_FILE}: {e}")))?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| TrainError::Io { path, source })
}

/// Read a job's [`LaunchProvenance`]. Jobs launched before it existed return
/// `None`; a present but unreadable record is an error, never a guess.
pub(crate) fn read_provenance(job_id: &str) -> Result<Option<LaunchProvenance>> {
    read_provenance_at(&paths::jobs_dir()?.join(job_id))
}

/// [`read_provenance`] for a job directory given by path. It never creates
/// the directory.
pub(crate) fn read_provenance_at(job_dir: &Path) -> Result<Option<LaunchProvenance>> {
    let path = job_dir.join(PROVENANCE_FILE);
    let body = match std::fs::read(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|e| TrainError::other(format!("parse {}: {e}", path.display())))
}

/// The creation time encoded in a `YYYYMMDD-HHMMSS-NNNNNNNNN` job id (UTC), for
/// jobs that predate [`LaunchProvenance`]. `None` for any other id shape.
pub(crate) fn job_id_unix(job_id: &str) -> Option<i64> {
    let stamp = job_id.get(..15)?;
    let parsed = jiff::civil::DateTime::strptime("%Y%m%d-%H%M%S", stamp).ok()?;
    let utc = parsed.to_zoned_datetime(jiff::tz::TimeZone::UTC).ok()?;
    Some(utc.timestamp().as_second())
}

/// When a job reached its terminal state: the modification time of its
/// `state` file, which is rewritten on every transition. `None` while the
/// job is running or when the state cannot be read.
pub(crate) fn terminal_state_unix(job_id: &str) -> Option<i64> {
    let path = paths::jobs_dir().ok()?.join(job_id).join("state");
    let body = std::fs::read_to_string(&path).ok()?;
    match JobState::parse_label(&body)? {
        JobState::Running => None,
        _ => {
            let modified = std::fs::metadata(&path).ok()?.modified().ok()?;
            let secs = modified
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?
                .as_secs();
            i64::try_from(secs).ok()
        }
    }
}

/// Persist the experiment grouping key used by `run://<name>/<run>`.
/// Safe identifier grammar keeps the marker URI/log-safe and path-free.
pub fn write_experiment(job_id: &str, experiment: &str) -> Result<()> {
    if !crate::experiment_registry::is_safe_experiment_name(experiment) {
        return Err(TrainError::other(format!(
            "invalid experiment name '{experiment}' (expected [A-Za-z0-9_.-]+)"
        )));
    }
    let path = paths::job_dir(job_id)?.join("experiment");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, experiment).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| TrainError::Io { path, source })
}

/// Read an experiment marker. Legacy jobs return `None` and are grouped by
/// recipe name by the lineage migration/view.
pub fn read_experiment(job_id: &str) -> Result<Option<String>> {
    let path = paths::job_dir(job_id)?.join("experiment");
    let body = match std::fs::read_to_string(&path) {
        Ok(body) => body,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let experiment = body.trim();
    if !crate::experiment_registry::is_safe_experiment_name(experiment) || experiment != body {
        return Err(TrainError::other(format!(
            "invalid experiment marker '{}' at {}",
            experiment,
            path.display()
        )));
    }
    Ok(Some(experiment.to_string()))
}

/// `status.jsonl` rotation threshold in bytes. `BLUT_STATUS_MAX_MB` (or
/// `LAMU_STATUS_MAX_MB`) overrides the 64 MiB default (0 disables rotation).
/// A long training run's per-step spam can otherwise grow the log unbounded.
pub fn status_max_bytes() -> u64 {
    crate::paths::env_var("BLUT_STATUS_MAX_MB")
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(64)
        .saturating_mul(1024 * 1024)
}

/// Roll `status.jsonl` over to `status.jsonl.1` (single generation,
/// prior `.1` overwritten) when it reaches the cap. Best-effort: a
/// rename failure is logged, never propagated — losing rotation must
/// not fail a job. Returns `true` if a rotation happened. Readers
/// (`read_status`, the TUI tail, the lineage scanner) read `.1` then
/// the current file so no history is lost across one rollover.
pub fn rotate_status_if_needed(path: &std::path::Path) -> bool {
    rotate_status_with_cap(path, status_max_bytes())
}

/// Cap-parameterized core of [`rotate_status_if_needed`] (env-free, so it
/// is unit-testable without touching the process-global `BLUT_STATUS_MAX_MB`).
fn rotate_status_with_cap(path: &std::path::Path, cap: u64) -> bool {
    if cap == 0 {
        return false;
    }
    let len = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(_) => return false, // not yet created
    };
    if len < cap {
        return false;
    }
    // `with_extension` replaces the last component: `status.jsonl` ->
    // `status.jsonl.1` (callers always pass the `status.jsonl` path).
    let rolled = path.with_extension("jsonl.1");
    if let Err(e) = std::fs::rename(path, &rolled) {
        tracing::warn!("status rotation rename failed for {}: {e}", path.display());
        return false;
    }
    true
}

pub fn append_status(job_id: &str, update: &StatusUpdate) -> Result<()> {
    use std::io::Write;
    let path = paths::job_dir(job_id)?.join("status.jsonl");
    rotate_status_if_needed(&path);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| TrainError::Io {
            path: path.clone(),
            source: e,
        })?;
    let line = serde_json::to_string(update)
        .map_err(|e| TrainError::other(format!("serialize status: {e}")))?;
    writeln!(f, "{line}").map_err(|e| TrainError::Io {
        path: path.clone(),
        source: e,
    })
}

/// Every trainer [`StatusUpdate`] in a job's `status.jsonl`, in order: bare
/// update lines, and updates a stage forwarded as a `stage_step` event's
/// `update` payload. A plan launch only writes the second kind (a trainer
/// stage relays its trainer's stdout that way), and this read only the first,
/// so `blut logs` printed nothing and `blut jobs` no step or loss for every
/// job a recipe ran.
pub fn read_status(job_id: &str) -> Result<Vec<StatusUpdate>> {
    Ok(read_progress(job_id)?
        .into_iter()
        .map(|progress| progress.update)
        .collect())
}

/// One trainer update and, when a stage forwarded it, the stage it came from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Progress {
    /// `(node_idx, stage_name)` of the forwarding stage; `None` for a bare
    /// update line.
    pub(crate) source: Option<(u32, String)>,
    pub(crate) update: StatusUpdate,
}

/// [`read_status`], keeping each update's forwarding stage.
pub(crate) fn read_progress(job_id: &str) -> Result<Vec<Progress>> {
    Ok(read_status_lines(job_id)?
        .iter()
        .filter_map(|line| progress_from_line(line))
        .collect())
}

/// The trainer update one `status.jsonl` line carries, if any.
fn progress_from_line(line: &str) -> Option<Progress> {
    // Cheap test first: most lines of a plan launch are stage events that are
    // not `stage_step`, and every bare update line parses directly.
    if !line.contains("\"stage_step\"") {
        return serde_json::from_str(line).ok().map(|update| Progress {
            source: None,
            update,
        });
    }
    let event: serde_json::Value = serde_json::from_str(line).ok()?;
    if event.get("kind").and_then(|kind| kind.as_str()) != Some("stage_step") {
        return None;
    }
    let update = serde_json::from_value(event.get("update")?.clone()).ok()?;
    let node_idx = event
        .get("node_idx")
        .and_then(|idx| idx.as_u64())
        .and_then(|idx| u32::try_from(idx).ok())?;
    let stage_name = event.get("stage_name")?.as_str()?.to_string();
    Some(Progress {
        source: Some((node_idx, stage_name)),
        update,
    })
}

/// Raw `status.jsonl` lines (rotation-aware: `.1` generation then the
/// current file). The base for both the legacy `StatusUpdate` reader
/// (above) and the framework `StageEvent` lineage reader — status.jsonl
/// can hold EITHER format depending on the launch path, so consumers
/// parse tolerantly.
pub fn read_status_lines(job_id: &str) -> Result<Vec<String>> {
    read_status_lines_at(&paths::job_dir(job_id)?)
}

/// [`read_status_lines`] for a job directory given by path. Unlike
/// `paths::job_dir`, it never creates the directory.
pub fn read_status_lines_at(job_dir: &Path) -> Result<Vec<String>> {
    let path = job_dir.join("status.jsonl");
    let mut out = Vec::new();
    for p in [path.with_extension("jsonl.1"), path] {
        if !p.exists() {
            continue;
        }
        let body = std::fs::read_to_string(&p).map_err(|e| TrainError::Io {
            path: p.clone(),
            source: e,
        })?;
        out.extend(
            body.lines()
                .filter(|l| !l.trim().is_empty())
                .map(String::from),
        );
    }
    Ok(out)
}

pub fn write_pid(job_id: &str, pid: u32) -> Result<()> {
    let path = paths::job_dir(job_id)?.join("pid");
    std::fs::write(&path, pid.to_string()).map_err(|e| TrainError::Io { path, source: e })
}

pub fn read_pid(job_id: &str) -> Result<Option<u32>> {
    let path = paths::job_dir(job_id)?.join("pid");
    match std::fs::read_to_string(&path) {
        Ok(s) => Ok(s.trim().parse().ok()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(TrainError::Io { path, source: e }),
    }
}

/// Write `job_id`'s state. Writing `running` first records this process as
/// the job's driver (the record [`record_driver`] writes, which the launch
/// then holds), so a `running` state never exists without a driver on
/// record: a launch killed between the two writes reads `failed`, not
/// `running` forever (#243).
pub fn write_state(job_id: &str, state: JobState) -> Result<()> {
    let dir = paths::job_dir(job_id)?;
    if state == JobState::Running {
        let me = crate::python_kill::capture_identity(std::process::id());
        let body = driver_record_body(&me, crate::host_identity::boot_id().as_deref());
        let path = dir.join(DRIVER_FILE);
        std::fs::write(&path, body).map_err(|e| TrainError::Io { path, source: e })?;
    }
    let path = dir.join("state");
    std::fs::write(&path, state.as_str()).map_err(|e| TrainError::Io { path, source: e })
}

pub fn read_state(job_id: &str) -> Result<JobState> {
    let path = paths::job_dir(job_id)?.join("state");
    let body = std::fs::read_to_string(&path).map_err(|e| TrainError::Io {
        path: path.clone(),
        source: e,
    })?;
    JobState::parse_label(&body).ok_or_else(|| {
        TrainError::other(format!(
            "unknown state '{}' at {}",
            body.trim(),
            path.display()
        ))
    })
}

pub fn list_jobs() -> Result<Vec<JobSummary>> {
    let dir = paths::jobs_dir()?;
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(TrainError::Io {
                path: dir,
                source: e,
            });
        }
    };
    for entry in entries.flatten() {
        if !entry.path().is_dir() {
            continue;
        }
        let id = match entry.file_name().into_string() {
            Ok(s) => s,
            Err(_) => continue,
        };
        out.push(summarize(&id));
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

/// How long a job directory may go without a readable state file before
/// [`list_jobs`] calls it orphaned. A launch writes its state right after it
/// creates the directory (admission comes first), so only a process that died
/// in between, or a directory made by hand, stays without one this long.
const STATELESS_GRACE: std::time::Duration = std::time::Duration::from_secs(60);

/// The state of a job directory whose state file is missing or unreadable
/// (#193): `Failed` once it is older than [`STATELESS_GRACE`] and records no
/// driver and no pid, so it never reads as running forever; otherwise
/// `Running`, as before, which the driver and pid checks then refine.
fn stateless_state(id: &str, pid: Option<u32>) -> JobState {
    let recorded = pid.is_some() || read_driver(id).ok().flatten().is_some();
    let old = paths::jobs_dir()
        .ok()
        .and_then(|dir| std::fs::metadata(dir.join(id)).ok())
        .and_then(|meta| meta.modified().ok())
        .and_then(|modified| modified.elapsed().ok())
        .is_some_and(|age| age >= STATELESS_GRACE);
    if old && !recorded {
        JobState::Failed
    } else {
        JobState::Running
    }
}

fn summarize(id: &str) -> JobSummary {
    let pid = read_pid(id).unwrap_or(None);
    let on_disk_state = read_state(id).unwrap_or_else(|_| stateless_state(id, pid));
    let spec = read_spec(id).ok();
    let updates = read_status(id).unwrap_or_default();
    let mut last_loss = None;
    let mut last_step = None;
    let mut final_loss = None;
    for u in &updates {
        match u {
            StatusUpdate::Step { step, loss, .. } => {
                last_loss = Some(*loss);
                last_step = Some(*step);
            }
            StatusUpdate::Done { final_loss: fl, .. } => final_loss = Some(*fl),
            _ => {}
        }
    }
    // MONITOR-2: the on-disk `state` file only flips to a terminal value
    // when blut runs the cancel / completion path. A job whose process
    // crashed or was SIGKILL'd out-of-band (OOM killer, host reboot,
    // manual `kill -9`) leaves `state=running` on disk forever, so the
    // cockpit shows it Running indefinitely. Reconcile liveness against
    // the recorded pid: if a Running job has a real recorded pid that is
    // *definitively* gone, report it as Failed instead.
    // The child pid alone cannot see a job whose stages run IN-PROCESS (no
    // trainer child, so no `pid` file): kill -9 of the blut process left it
    // `running` forever. The recorded driver closes that gap.
    let state = if on_disk_state == JobState::Running
        && read_driver(id)
            .ok()
            .flatten()
            .is_some_and(|d| driver_gone(&d))
    {
        JobState::Failed
    } else {
        reconcile_liveness(on_disk_state, pid)
    };
    let state = if on_disk_state == JobState::Running && state == JobState::Running {
        live_display_state(id)
    } else {
        state
    };
    JobSummary {
        id: id.to_string(),
        state,
        pid,
        output_name: spec.map(|s| s.output_name),
        last_loss,
        last_step,
        final_loss,
    }
}

/// MONITOR-2 reconciliation. Given the on-disk job state and the
/// recorded pid (the child process-group leader written to the `pid`
/// file at spawn), decide the *reported* state.
///
/// Conservative by design — only reclassifies `Running` → `Failed` when
/// **all** of the following hold, so a just-spawned job is never falsely
/// reported dead:
///   * the on-disk state is `Running` (terminal states are authoritative
///     and never second-guessed),
///   * a pid was actually recorded (`Some`) — a job that hasn't published
///     its child pid yet is left Running, and
///   * that pid is *definitively gone* (`kill(pid,0)` → `ESRCH`).
///     An `Unsignalable` (EPERM) pid still exists (owned by another user
///     / reparented to init); we treat "exists but can't signal" as
///     alive and leave it Running rather than risk a false Failed.
fn reconcile_liveness(on_disk: JobState, pid: Option<u32>) -> JobState {
    if on_disk != JobState::Running {
        return on_disk;
    }
    match pid {
        // A recorded pid that is *definitively* gone → the process tree
        // crashed; report Failed. `pid_definitely_gone` returns false for
        // both "alive" and "exists-but-unsignalable", so we never falsely
        // mark a live (or merely unsignalable) job Failed.
        Some(pid) if pid_definitely_gone(pid) => JobState::Failed,
        // Live pid, unsignalable pid, or no recorded pid yet (foreground
        // job / child not spawned): nothing definitive — leave it Running.
        _ => JobState::Running,
    }
}

/// True iff the recorded pid is *definitively* gone (`kill(pid,0)` →
/// `ESRCH`). Returns false when the process exists, when it exists but
/// is unsignalable (EPERM), or when liveness can't be determined (non-
/// Unix) — i.e. errs on the side of "still alive" so a healthy job is
/// never reported Failed.
#[cfg(unix)]
fn pid_definitely_gone(pid: u32) -> bool {
    use crate::python_kill::PidStatus;
    matches!(crate::python_kill::pid_alive(pid), PidStatus::Gone)
}

#[cfg(not(unix))]
fn pid_definitely_gone(_pid: u32) -> bool {
    // No portable cheap liveness probe off-Unix; never false-positive a
    // crash.
    false
}

/// Render a job dir layout summary as plain text — used by the
/// `jobs` and `log` subcommands. Public so tests + external tooling
/// can re-use the formatting.
pub fn render_log(updates: &[StatusUpdate]) -> String {
    let mut out = String::new();
    for u in updates {
        match u {
            StatusUpdate::Step {
                step,
                total,
                loss,
                lr,
                vram_mb,
            } => {
                out.push_str(&format!(
                    "step {step}/{total}  loss={loss:.4}  lr={lr:.2e}  vram={vram_mb}MB\n"
                ));
            }
            StatusUpdate::Eval { step, eval_loss } => {
                out.push_str(&format!("eval @{step}  loss={eval_loss:.4}\n"));
            }
            StatusUpdate::Saved { path } => {
                out.push_str(&format!("saved {}\n", path.display()));
            }
            StatusUpdate::Done {
                final_loss,
                checkpoint_dir,
            } => {
                out.push_str(&format!(
                    "done  final_loss={final_loss:.4}  ckpt={}\n",
                    checkpoint_dir.display()
                ));
            }
            StatusUpdate::Failed { error } => {
                out.push_str(&format!("FAILED: {error}\n"));
            }
            StatusUpdate::Heartbeat { phase, .. } => {
                if let Some(p) = phase {
                    out.push_str(&format!("… {p}\n"));
                }
            }
        }
    }
    out
}

/// Convert UNIX seconds to (Y,M,D,h,m,s) using the same algorithm
/// as a date-time library, but without the dep.
/// Assumes UTC; lossless for any value in the i64 second range.
fn unix_to_ymdhms(secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    let days = secs / 86400;
    let rem = secs % 86400;
    let h = (rem / 3600) as u32;
    let mi = ((rem % 3600) / 60) as u32;
    let se = (rem % 60) as u32;

    // Civil-from-days algorithm by Howard Hinnant.
    let z = days as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as u32, m as u32, d as u32, h, mi, se)
}

/// Public wrapper over `unix_to_ymdhms` for sibling modules (the
/// TUI views formatter reuses the same dependency-free civil-from-days
/// conversion rather than pulling in a date-time library just to print a date).
pub fn unix_to_ymdhms_pub(secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    unix_to_ymdhms(secs)
}

/// Look up a job by exact id OR by unique prefix. Used so the user
/// can type `lamu-train cancel 20260510` instead of pasting the
/// full id. Errors when zero or multiple matches.
pub fn resolve_job_id(query: &str) -> Result<String> {
    if query.trim().is_empty() {
        return Err(TrainError::other(
            "job id is empty. Run `blut jobs` to list.",
        ));
    }
    let jobs = list_jobs()?;
    let exact: Vec<_> = jobs.iter().filter(|j| j.id == query).collect();
    if exact.len() == 1 {
        return Ok(exact[0].id.clone());
    }
    let prefix: Vec<_> = jobs.iter().filter(|j| j.id.starts_with(query)).collect();
    match prefix.len() {
        0 => Err(TrainError::other(format!(
            "no job matches '{query}'. Run `blut jobs` to list."
        ))),
        1 => Ok(prefix[0].id.clone()),
        n => {
            let names: Vec<&str> = prefix.iter().map(|j| j.id.as_str()).collect();
            Err(TrainError::other(format!(
                "'{query}' is ambiguous ({n} matches): {names:?}"
            )))
        }
    }
}

/// `blut cancel` core.
///
/// A job whose blut process (its DRIVER, see [`record_driver`]) is still
/// alive is stopped through that process: SIGTERM runs its cancel handler,
/// which cancels the executor and kills every trainer group, and after
/// `grace` it is SIGKILLed. Stopping only the trainer child is not enough —
/// a job with no subprocess stage has no child at all, and a retrying stage
/// would spawn a new one. With no live driver, the recorded trainer group (a
/// child orphaned by a crashed driver) is SIGTERMed and then SIGKILLed.
///
/// Either way, the Slurm jobs ([`cancel_slurm_jobs`]) and systemd user units
/// ([`cancel_systemd_units`]) recorded for the job that still run are
/// stopped, and each one stopped is reported on stderr: both outlive a
/// driver that was SIGKILLed. A unit gets SIGTERM and, 10 s later, SIGKILL
/// (its own stop timeout); `grace` does not apply to it.
///
/// A job that already finished (`done`/`failed`/`cancelled`) has only those
/// stopped; its state is never rewritten.
/// Refuses, without signalling anything, when the driver also runs other
/// jobs (a sweep or backfill), because stopping it would stop them all.
///
/// A paused job (#142) is cancelled like any other: its frozen units are
/// thawed before they are stopped ([`cancel_systemd_units`]), and its pause
/// records are removed last.
pub async fn cancel_job(job_id: &str, grace: std::time::Duration) -> Result<()> {
    // Nested launches go with their parent, each told why first.
    for child in crate::broker::nested::children_of(job_id) {
        let origin = crate::cancel_origin::CancelOrigin::cascade(job_id);
        if let Err(e) = crate::cancel_origin::record(&child, &origin) {
            tracing::warn!("record why {child} is cancelled: {e}");
        }
        if let Err(e) = Box::pin(cancel_job(&child, grace)).await {
            eprintln!("warning: could not cancel {child}, nested under {job_id}: {e}");
        }
    }
    let state = read_state(job_id).ok();
    let driver = read_driver(job_id)?
        .filter(|d| d.pid != std::process::id() && crate::python_kill::identity_alive(d));
    if let Some(driver) = driver {
        let siblings = jobs_sharing_driver(job_id, &driver);
        if !siblings.is_empty() {
            return Err(TrainError::other(format!(
                "job {job_id} runs in blut process {} together with {} other running \
                 job(s) ({}); cancelling it alone is not possible. Stop the whole batch \
                 with `kill -TERM {}`.",
                driver.pid,
                siblings.len(),
                siblings.join(", "),
                driver.pid
            )));
        }
        crate::python_kill::terminate_process(&driver, grace)
            .await
            .map_err(|e| TrainError::other(format!("cancel {job_id}: {e}")))?;
    } else if matches!(
        state,
        Some(JobState::Done | JobState::Failed | JobState::Cancelled)
    ) {
        // Nothing local is left, but a Slurm job, a systemd unit or a cgroup
        // leaf its stage started can be, and so can a stage it submitted to a
        // cloud queue.
        stop_slurm_jobs(job_id);
        stop_systemd_units(job_id);
        stop_cgroup_leaves(job_id);
        clear_pause_records(job_id);
        return stop_cloud_jobs(job_id).await;
    }
    let pid = read_pid(job_id)?;
    if let Some(pid) = pid {
        crate::python_kill::graceful_kill_pid(pid, grace).await;
    }
    stop_slurm_jobs(job_id);
    stop_systemd_units(job_id);
    stop_cgroup_leaves(job_id);
    // A job submitted with `--launcher k8s` runs in a cluster. Its follower
    // (stopped above) deletes the BlutPlan on SIGTERM; deleting it here too
    // covers a follower that is already gone. Deletion is idempotent.
    if let Ok(dir) = job_dir_path(job_id) {
        crate::config::k8s_cluster::cancel_recorded(&dir)
            .map_err(|e| TrainError::other(format!("cancel {job_id}: delete its BlutPlan: {e}")))?;
    }
    // The run ends here unless its driver already ended it (EX-runrec).
    let _ = crate::run_record::finish_run(
        job_id,
        JobState::Cancelled,
        &crate::run_record::OutcomeSrc::State,
    );
    let _ = clear_pid(job_id);
    let _ = clear_driver(job_id);
    // After everything is stopped, so no node waiting at its pause gate can
    // start in between.
    clear_pause_records(job_id);
    // Last, so the job reads cancelled even when the queue cannot be reached.
    stop_cloud_jobs(job_id).await
}

/// Remove a cancelled job's pause records (#142), warning on failure.
fn clear_pause_records(job_id: &str) {
    if let Err(e) = crate::pause::clear_pause(job_id, None) {
        eprintln!("warning: could not remove the pause records of {job_id}: {e}");
    }
}

/// Cancel every stage the job submitted to a cloud queue that is still queued
/// or running (`--launcher cloud`), and say which. A worker running one stops
/// it at its next status read. The queue is reopened from the job's record, so
/// an `s3://` queue needs the `AWS_*` variables the run had; without them this
/// is an error naming them, not a silent success.
async fn stop_cloud_jobs(job_id: &str) -> Result<()> {
    #[cfg(feature = "cloud")]
    {
        let Ok(dir) = job_dir_path(job_id) else {
            return Ok(());
        };
        if crate::cloud::records::recorded_jobs(&dir).is_empty() {
            return Ok(());
        }
        match crate::cloud::records::cancel_recorded_jobs(&dir, "cancelled by `blut cancel`").await
        {
            Ok(ids) if ids.is_empty() => {}
            Ok(ids) => eprintln!("cancelled cloud job(s) {} of {job_id}", ids.join(", ")),
            Err(e) => {
                return Err(TrainError::other(format!(
                    "cancel {job_id}: its cloud jobs could not be cancelled: {e}. Run `blut \
                     cancel {job_id}` again with the queue reachable (for an s3:// queue, the \
                     AWS_* variables the run used)"
                )));
            }
        }
    }
    #[cfg(not(feature = "cloud"))]
    let _ = job_id;
    Ok(())
}

/// File listing, one per line, the Slurm job names a job's stages were told
/// to use ([`slurm_job_name`]).
const SLURM_JOBS_FILE: &str = "slurm_jobs";

/// The Slurm job name for node `node_idx` of the job in `job_dir`:
/// `blut-<job id>-<node index>`.
pub fn slurm_job_name(job_dir: &Path, node_idx: u32) -> String {
    let job = job_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("blut-{job}-{node_idx}")
}

/// Record `name` in the job directory, once.
pub fn record_slurm_job_name(job_dir: &Path, name: &str) -> Result<()> {
    let path = job_dir.join(SLURM_JOBS_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == name) {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| TrainError::Io {
            path: path.clone(),
            source,
        })?;
    use std::io::Write;
    writeln!(f, "{name}").map_err(|source| TrainError::Io { path, source })
}

/// The Slurm job names recorded for `job_id`.
pub fn slurm_job_names(job_id: &str) -> Result<Vec<String>> {
    let path = paths::jobs_dir()?.join(job_id).join(SLURM_JOBS_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(String::from)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// Slurm jobs still queued or running under a name recorded for `job_id`:
/// `(name, ids)` for each name that has any.
pub fn live_slurm_jobs(job_id: &str) -> Result<Vec<(String, Vec<String>)>> {
    let mut live = Vec::new();
    for name in slurm_job_names(job_id)? {
        let ids = crate::config::launcher::slurm_jobs_named(&name)?;
        if !ids.is_empty() {
            live.push((name, ids));
        }
    }
    Ok(live)
}

/// Why `plan resume` must not start yet: a Slurm job a stage of `job_id`
/// started is still queued or running. `None` when there is none.
pub fn slurm_resume_blocker(job_id: &str) -> Result<Option<String>> {
    let live = live_slurm_jobs(job_id)?;
    if live.is_empty() {
        return Ok(None);
    }
    let list = live
        .iter()
        .map(|(name, ids)| format!("{} ({name})", ids.join(", ")))
        .collect::<Vec<_>>()
        .join("; ");
    Ok(Some(format!(
        "job {job_id} still has Slurm job(s) running that its stages started: {list}. \
         Stop them with `blut cancel {job_id}`, or wait for them to finish, then resume"
    )))
}

/// `scancel` every Slurm job still running under a name recorded for
/// `job_id`. Returns the ids cancelled.
pub fn cancel_slurm_jobs(job_id: &str) -> Result<Vec<String>> {
    let mut cancelled = Vec::new();
    for name in slurm_job_names(job_id)? {
        cancelled.extend(crate::config::launcher::scancel_named(&name)?);
    }
    Ok(cancelled)
}

/// `scancel` the job's recorded Slurm jobs and say what happened. A Slurm job
/// keeps running when the process that started it is killed (killing `srun`
/// does not end the job), so stopping a BLUT job has to stop it too.
fn stop_slurm_jobs(job_id: &str) {
    if slurm_job_names(job_id)
        .map(|n| n.is_empty())
        .unwrap_or(true)
    {
        return;
    }
    match cancel_slurm_jobs(job_id) {
        Ok(ids) if ids.is_empty() => {}
        Ok(ids) => eprintln!("cancelled Slurm job(s) {} of {job_id}", ids.join(", ")),
        Err(e) => eprintln!("warning: could not stop the Slurm jobs of {job_id}: {e}"),
    }
}

/// File listing, one per line, the systemd user units a job's stages were
/// placed in ([`record_systemd_unit`]).
const SYSTEMD_UNITS_FILE: &str = "systemd_units";

/// Display state of a job whose on-disk state is `running` and whose driver
/// is alive: `paused` when it has paused nodes, `queued` when no node runs or
/// is paused and some unfinished node is held by host admission, otherwise
/// `running`. Display only; never written to the state file.
fn live_display_state(id: &str) -> JobState {
    if crate::pause::paused_nodes(id).is_ok_and(|nodes| !nodes.is_empty()) {
        return JobState::Paused;
    }
    let Ok(jobs_dir) = paths::jobs_dir() else {
        return JobState::Running;
    };
    let job_dir = jobs_dir.join(id);
    let Some(plan) = crate::framework::graph::PlanGraph::read_from(&job_dir) else {
        return JobState::Running;
    };
    let lines = read_status_lines_at(&job_dir).unwrap_or_default();
    let observed = crate::framework::graph::fold_job(&plan, &lines);
    use crate::framework::graph::NodeStatus;
    let active = observed
        .iter()
        .any(|o| matches!(o.status, Some(NodeStatus::Running | NodeStatus::Paused)));
    let held = observed
        .iter()
        .any(|o| !o.holds.is_empty() && !o.status.is_some_and(NodeStatus::is_terminal));
    if !active && held {
        JobState::Queued
    } else {
        JobState::Running
    }
}

/// What the current task is doing for a job: the job directory, and the plan
/// node when the executor runs one ([`in_node`]).
#[derive(Clone, Debug)]
struct JobScope {
    job_dir: PathBuf,
    node: Option<NodeScope>,
}

/// The plan node a task runs (general runner): its index, queue class, the
/// systemd slice it must run in and its declared host needs. Containment
/// reads it when it places a process (`LocalSystemd::spawn_contained_with`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NodeScope {
    /// Plan node index (topo position).
    pub node_idx: u32,
    /// Queue class of the launch.
    pub class: blut_types::admission::QueueClass,
    /// The systemd slice the node's processes must run in, when the launch
    /// maps one. A slice-bearing node never runs outside it (fail closed).
    pub slice: Option<String>,
    /// The node's declared host needs.
    pub needs: Option<blut_types::admission::ResourceNeeds>,
    /// What `[queue.class.<class>]` sets for the node's units (0.4).
    pub class_settings: Option<crate::config::broker::classes::ClassSettings>,
}

impl NodeScope {
    /// Node `node_idx` in `class`, with no slice and no needs.
    pub fn new(node_idx: u32, class: blut_types::admission::QueueClass) -> Self {
        Self {
            node_idx,
            class,
            slice: None,
            needs: None,
            class_settings: None,
        }
    }

    /// Set (or clear) the slice.
    pub fn with_slice(mut self, slice: Option<String>) -> Self {
        self.slice = slice;
        self
    }

    /// Set (or clear) the needs.
    pub fn with_needs(mut self, needs: Option<blut_types::admission::ResourceNeeds>) -> Self {
        self.needs = needs;
        self
    }

    /// Set (or clear) the class settings.
    pub fn with_class_settings(
        mut self,
        settings: Option<crate::config::broker::classes::ClassSettings>,
    ) -> Self {
        self.class_settings = settings;
        self
    }
}

tokio::task_local! {
    /// The job (and node) of the work running on this task ([`in_job`],
    /// [`in_node`]).
    static JOB_SCOPE: JobScope;
}

/// Run `fut` as work of the job in `job_dir`. While it runs, every process
/// [`LocalSystemd::spawn_contained`](crate::config::launcher::LocalSystemd::spawn_contained)
/// places in a systemd user unit from this task is recorded with the job
/// ([`record_systemd_unit`]) before the process starts, so `blut cancel` and
/// `plan resume` find the unit even after the BLUT process that started it
/// was killed.
///
/// The executor runs every local stage attempt this way. A stage that spawns
/// its process from a task of its own (`tokio::spawn`) wraps that task's
/// future in this too: a task does not inherit it.
pub async fn in_job<F: std::future::Future>(job_dir: PathBuf, fut: F) -> F::Output {
    JOB_SCOPE
        .scope(
            JobScope {
                job_dir,
                node: None,
            },
            fut,
        )
        .await
}

/// [`in_job`] for one plan node: also makes `scope` the
/// [`current_node_scope`] while `fut` runs. The executor runs every local
/// stage attempt this way.
pub async fn in_node<F: std::future::Future>(
    job_dir: PathBuf,
    scope: NodeScope,
    fut: F,
) -> F::Output {
    JOB_SCOPE
        .scope(
            JobScope {
                job_dir,
                node: Some(scope),
            },
            fut,
        )
        .await
}

/// The job directory [`in_job`] set for the current task, if any.
#[cfg(target_os = "linux")]
pub(crate) fn current_job_dir() -> Option<PathBuf> {
    JOB_SCOPE.try_with(|scope| scope.job_dir.clone()).ok()
}

/// The plan node [`in_node`] set for the current task, if any.
pub fn current_node_scope() -> Option<NodeScope> {
    JOB_SCOPE
        .try_with(|scope| scope.node.clone())
        .ok()
        .flatten()
}

/// The id (job directory name) of the job the current task works for, if any.
pub fn current_job_id() -> Option<String> {
    JOB_SCOPE
        .try_with(|scope| {
            scope
                .job_dir
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
        })
        .ok()
        .flatten()
}

/// A `systemctl` command: the program is `$BLUT_SYSTEMCTL` when set and
/// non-empty (a test shim), else `systemctl` from `PATH`.
pub(crate) fn systemctl_command() -> std::process::Command {
    let program = std::env::var_os("BLUT_SYSTEMCTL")
        .filter(|program| !program.is_empty())
        .unwrap_or_else(|| "systemctl".into());
    std::process::Command::new(program)
}

/// The `Description=` of a systemd unit recorded for the job in `job_dir`:
/// `blut job <job id>`. A recorded unit is only treated as the job's while
/// its description says so: a unit name is `<unit>-<pid>-<seq>`, and once the
/// recorded unit is gone, a later BLUT process given the same pid can start
/// a unit of the same name for another job.
pub(crate) fn systemd_unit_description(job_dir: &Path) -> String {
    let job = job_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    format!("blut job {job}")
}

/// Record `unit` (a systemd user unit name, with or without `.service`) in
/// the job directory, once.
pub fn record_systemd_unit(job_dir: &Path, unit: &str) -> Result<()> {
    let unit = unit.strip_suffix(".service").unwrap_or(unit);
    if !valid_unit_name(unit) {
        return Err(TrainError::other(format!(
            "not a unit name BLUT gives a stage: {unit:?}"
        )));
    }
    let path = job_dir.join(SYSTEMD_UNITS_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == unit) {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| TrainError::Io {
            path: path.clone(),
            source,
        })?;
    use std::io::Write;
    writeln!(f, "{unit}").map_err(|source| TrainError::Io { path, source })
}

/// File listing `<node idx> <unit>`, one per line: which plan node each
/// recorded systemd unit belongs to ([`record_systemd_unit_for_node`]).
const SYSTEMD_UNITS_BY_NODE_FILE: &str = "systemd_units_by_node";

/// Record that `unit` (with or without `.service`) runs plan node `node_idx`
/// of the job in `job_dir`, once. Recorded next to [`record_systemd_unit`].
pub fn record_systemd_unit_for_node(job_dir: &Path, node_idx: u32, unit: &str) -> Result<()> {
    let unit = unit.strip_suffix(".service").unwrap_or(unit);
    if !valid_unit_name(unit) {
        return Err(TrainError::other(format!(
            "not a unit name BLUT gives a stage: {unit:?}"
        )));
    }
    let line = format!("{node_idx} {unit}");
    let path = job_dir.join(SYSTEMD_UNITS_BY_NODE_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == line) {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| TrainError::Io {
            path: path.clone(),
            source,
        })?;
    use std::io::Write;
    writeln!(f, "{line}").map_err(|source| TrainError::Io { path, source })
}

/// The systemd units recorded for node `node_idx` of `job_id`, without the
/// `.service` suffix.
pub fn systemd_units_for_node(job_id: &str, node_idx: u32) -> Result<Vec<String>> {
    let path = paths::jobs_dir()?
        .join(job_id)
        .join(SYSTEMD_UNITS_BY_NODE_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .filter_map(|l| l.trim().split_once(' '))
            .filter(|(idx, unit)| idx.parse::<u32>() == Ok(node_idx) && valid_unit_name(unit))
            .map(|(_, unit)| unit.to_string())
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// A unit name as `LocalSystemd::spawn_contained` makes them: `[A-Za-z0-9_-]`
/// only. Anything else in the record is skipped, never passed to `systemctl`.
fn valid_unit_name(unit: &str) -> bool {
    !unit.is_empty()
        && unit
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// The systemd units recorded for `job_id`, without the `.service` suffix.
pub fn systemd_unit_names(job_id: &str) -> Result<Vec<String>> {
    let path = paths::jobs_dir()?.join(job_id).join(SYSTEMD_UNITS_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .map(str::trim)
            .filter(|l| valid_unit_name(l))
            .map(String::from)
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The units recorded for `job_id` that are still running for it, as
/// `<name>.service`.
///
/// A unit counts while it is active, starting, stopping or reloading and its
/// description is the job's, `blut job <job id>`: a unit name is
/// `<unit>-<pid>-<seq>`, so once the recorded unit is gone a later BLUT
/// process given the same pid can start one of the same name for another
/// job. A unit that has stopped is gone (`--collect`) and does not count, so
/// its record never blocks anything. Errors when `systemctl --user` cannot be
/// asked (no user bus): then no user unit can be running here either, which
/// is why the resume check does not block on that error.
pub fn live_systemd_units(job_id: &str) -> Result<Vec<String>> {
    live_units_among(job_id, systemd_unit_names(job_id)?)
}

/// [`live_systemd_units`] restricted to the units recorded for plan node
/// `node_idx` ([`record_systemd_unit_for_node`]).
pub fn live_systemd_units_for_node(job_id: &str, node_idx: u32) -> Result<Vec<String>> {
    live_units_among(job_id, systemd_units_for_node(job_id, node_idx)?)
}

/// Which of `names` (unit names without `.service`) still run for `job_id`,
/// as `<name>.service`. See [`live_systemd_units`].
fn live_units_among(job_id: &str, names: Vec<String>) -> Result<Vec<String>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let description = systemd_unit_description(&paths::jobs_dir()?.join(job_id));
    let services: Vec<String> = names.iter().map(|n| format!("{n}.service")).collect();
    let out = systemctl_command()
        .args([
            "--user",
            "show",
            "--property=Id,ActiveState,Description",
            "--",
        ])
        .args(&services)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| TrainError::other(format!("systemctl invocation failed: {e}")))?;
    if !out.status.success() {
        return Err(TrainError::other(format!(
            "systemctl --user show failed (exit {}): {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let shown = parse_systemctl_show(&String::from_utf8_lossy(&out.stdout));
    Ok(services
        .into_iter()
        .filter(|s| shown.iter().any(|u| u.id == *s && u.runs_for(&description)))
        .collect())
}

/// One unit of `systemctl show --property=Id,ActiveState,Description`.
#[derive(Debug, Default, PartialEq, Eq)]
struct ShownUnit {
    id: String,
    active_state: String,
    description: String,
}

impl ShownUnit {
    /// Whether the unit has processes that may be running and is the one
    /// whose description is `description`.
    fn runs_for(&self, description: &str) -> bool {
        self.description == description
            && matches!(
                self.active_state.as_str(),
                "active" | "activating" | "deactivating" | "reloading" | "refreshing"
            )
    }
}

/// `systemctl show` prints one `Key=Value` block per unit, blocks separated
/// by an empty line.
fn parse_systemctl_show(stdout: &str) -> Vec<ShownUnit> {
    let mut units = Vec::new();
    let mut unit = ShownUnit::default();
    for line in stdout.lines().chain(std::iter::once("")) {
        if line.trim().is_empty() {
            if !unit.id.is_empty() {
                units.push(std::mem::take(&mut unit));
            }
            unit = ShownUnit::default();
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "Id" => unit.id = value.to_string(),
            "ActiveState" => unit.active_state = value.to_string(),
            "Description" => unit.description = value.to_string(),
            _ => {}
        }
    }
    units
}

/// Why `plan resume` must not start yet: a systemd unit a stage of `job_id`
/// was placed in still runs. `None` when there is none.
pub fn systemd_resume_blocker(job_id: &str) -> Result<Option<String>> {
    let live = live_systemd_units(job_id)?;
    if live.is_empty() {
        return Ok(None);
    }
    Ok(Some(format!(
        "job {job_id} still has systemd unit(s) running that its stages started: {}. \
         Stop them with `blut cancel {job_id}`, or wait for them to finish, then resume",
        live.join(", ")
    )))
}

/// How long [`cancel_systemd_units`] waits for `systemctl --user stop`. A
/// unit BLUT starts is SIGKILLed 10 s into its stop; this leaves room for
/// that and for a unit started without that stop timeout.
const SYSTEMD_STOP_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// `systemctl --user stop` every unit recorded for `job_id` that still runs
/// for it ([`live_systemd_units`]), and wait for them to stop: SIGTERM to
/// every process in the unit, SIGKILL after the unit's stop timeout. Returns
/// the units stopped, as `<name>.service`; errors naming any still running.
///
/// The units are thawed first (`systemctl --user thaw`, #142): a process of
/// a paused, frozen unit cannot handle its SIGTERM until it is thawed.
pub fn cancel_systemd_units(job_id: &str) -> Result<Vec<String>> {
    let live = live_systemd_units(job_id)?;
    if live.is_empty() {
        return Ok(live);
    }
    crate::containment::freezer::thaw_all(&live);
    let mut stop = systemctl_command()
        .args(["--user", "stop", "--"])
        .args(&live)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| TrainError::other(format!("systemctl invocation failed: {e}")))?;
    // The exit status is not the answer: a unit that stopped by itself
    // between the check and the stop makes `systemctl stop` fail with "not
    // loaded". What still runs afterwards is.
    let deadline = std::time::Instant::now() + SYSTEMD_STOP_WAIT;
    loop {
        match stop.try_wait() {
            Ok(Some(_)) | Err(_) => break,
            Ok(None) if std::time::Instant::now() >= deadline => {
                // The stop job stays queued in the user manager.
                let _ = stop.kill();
                let _ = stop.wait();
                break;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    }
    let still = live_systemd_units(job_id)?;
    if !still.is_empty() {
        return Err(TrainError::other(format!(
            "systemd unit(s) {} still running {SYSTEMD_STOP_WAIT:?} after `systemctl --user stop`",
            still.join(", ")
        )));
    }
    Ok(live)
}

/// Stop the job's recorded systemd units and say what happened. The
/// transient service a stage runs in keeps running when the BLUT process that
/// started it is killed, so stopping a BLUT job has to stop it too.
fn stop_systemd_units(job_id: &str) {
    if systemd_unit_names(job_id)
        .map(|n| n.is_empty())
        .unwrap_or(true)
    {
        return;
    }
    match cancel_systemd_units(job_id) {
        Ok(units) if units.is_empty() => {}
        Ok(units) => eprintln!("stopped systemd unit(s) {} of {job_id}", units.join(", ")),
        Err(e) => eprintln!("warning: could not stop the systemd units of {job_id}: {e}"),
    }
}

/// File listing the cgroup-v2 leaves a job's stages were placed in
/// ([`record_cgroup_leaf`]), one `<inode> <path>` per line.
const CGROUP_LEAVES_FILE: &str = "cgroup_leaves";

/// How long [`cancel_cgroup_leaves`] waits after SIGTERM before it kills the
/// leaf (`cgroup.kill`): the grace a systemd unit gets (`TimeoutStopSec=10s`).
const CGROUP_STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(10);
/// How long it then waits for the killed leaf to empty.
const CGROUP_KILL_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// Record a cgroup-v2 `leaf` a stage of the job in `job_dir` is placed in,
/// before the stage's process starts, once. Under the `cgroup2` backend (no
/// systemd user bus) a stage's process runs in its own session inside the
/// leaf, so it keeps running when the BLUT process that started it is
/// SIGKILLed; the record is how `blut cancel` and `plan resume` find it.
///
/// The leaf's inode is recorded with it: a cgroup's inode is its cgroup id,
/// never reused while the system runs, so a later leaf of the same name (unit
/// names are `<unit>-<pid>-<seq>`, and pids are reused) is never taken for
/// this job's.
pub fn record_cgroup_leaf(job_dir: &Path, leaf: &Path) -> Result<()> {
    let leaf_str = leaf.to_str().filter(|s| !s.contains('\n'));
    let (Some(leaf_str), true) = (leaf_str, valid_leaf_path(leaf)) else {
        return Err(TrainError::other(format!(
            "not a cgroup leaf BLUT gives a stage: {}",
            leaf.display()
        )));
    };
    let inode = leaf_inode(leaf).ok_or_else(|| {
        TrainError::other(format!("stat cgroup leaf {}: not found", leaf.display()))
    })?;
    let line = format!("{inode} {leaf_str}");
    let path = job_dir.join(CGROUP_LEAVES_FILE);
    let existing = std::fs::read_to_string(&path).unwrap_or_default();
    if existing.lines().any(|l| l == line) {
        return Ok(());
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| TrainError::Io {
            path: path.clone(),
            source,
        })?;
    use std::io::Write;
    writeln!(f, "{line}").map_err(|source| TrainError::Io { path, source })
}

/// A leaf path as the `cgroup2` backend makes them: absolute, no `..`, and
/// named like a unit (`[A-Za-z0-9_-]`). Anything else in the record is
/// skipped, never written to or signalled.
fn valid_leaf_path(leaf: &Path) -> bool {
    leaf.is_absolute()
        && !leaf
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        && leaf
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(valid_unit_name)
}

#[cfg(unix)]
fn leaf_inode(leaf: &Path) -> Option<u64> {
    use std::os::unix::fs::MetadataExt as _;
    std::fs::metadata(leaf)
        .ok()
        .filter(|m| m.is_dir())
        .map(|m| m.ino())
}

#[cfg(not(unix))]
fn leaf_inode(_leaf: &Path) -> Option<u64> {
    None
}

/// The cgroup leaves recorded in `job_dir` with their inodes.
fn recorded_cgroup_leaves(job_dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let path = job_dir.join(CGROUP_LEAVES_FILE);
    match std::fs::read_to_string(&path) {
        Ok(body) => Ok(body
            .lines()
            .filter_map(|l| {
                let (inode, leaf) = l.split_once(' ')?;
                let leaf = PathBuf::from(leaf);
                Some((inode.parse().ok()?, leaf)).filter(|(_, leaf)| valid_leaf_path(leaf))
            })
            .collect()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The cgroup leaves recorded for `job_id` ([`record_cgroup_leaf`]).
pub fn cgroup_leaf_paths(job_id: &str) -> Result<Vec<PathBuf>> {
    Ok(recorded_cgroup_leaves(&paths::jobs_dir()?.join(job_id))?
        .into_iter()
        .map(|(_, leaf)| leaf)
        .collect())
}

/// The live processes of a leaf: the pids in its `cgroup.procs` that still
/// exist. A cgroup lists only its members, so this is its whole list there.
fn leaf_pids(leaf: &Path) -> Vec<u32> {
    let procs = std::fs::read_to_string(leaf.join("cgroup.procs")).unwrap_or_default();
    procs
        .lines()
        .filter_map(|l| l.trim().parse::<u32>().ok())
        .filter(|&pid| pid_exists(pid))
        .collect()
}

#[cfg(unix)]
fn pid_exists(pid: u32) -> bool {
    !matches!(
        crate::python_kill::pid_alive(pid),
        crate::python_kill::PidStatus::Gone
    )
}

#[cfg(not(unix))]
fn pid_exists(_pid: u32) -> bool {
    false
}

/// The leaves recorded in `job_dir` that still hold processes and are the
/// ones recorded (same inode). A leaf that is gone, empty, or was recreated
/// under the same name does not count, so an old record never blocks.
pub(crate) fn live_cgroup_leaves_at(job_dir: &Path) -> Result<Vec<PathBuf>> {
    Ok(recorded_cgroup_leaves(job_dir)?
        .into_iter()
        .filter(|(inode, leaf)| leaf_inode(leaf) == Some(*inode) && !leaf_pids(leaf).is_empty())
        .map(|(_, leaf)| leaf)
        .collect())
}

/// The cgroup leaves recorded for `job_id` that still hold processes.
pub fn live_cgroup_leaves(job_id: &str) -> Result<Vec<PathBuf>> {
    live_cgroup_leaves_at(&paths::jobs_dir()?.join(job_id))
}

/// Why `plan resume` must not start yet: a cgroup leaf a stage of `job_id`
/// was placed in still holds processes. `None` when there is none.
pub fn cgroup_resume_blocker(job_id: &str) -> Result<Option<String>> {
    cgroup_resume_blocker_at(job_id, &paths::jobs_dir()?.join(job_id))
}

pub(crate) fn cgroup_resume_blocker_at(job_id: &str, job_dir: &Path) -> Result<Option<String>> {
    let live = live_cgroup_leaves_at(job_dir)?;
    if live.is_empty() {
        return Ok(None);
    }
    let names: Vec<String> = live.iter().map(|l| l.display().to_string()).collect();
    Ok(Some(format!(
        "job {job_id} still has processes running in cgroup leaf(s) its stages were placed \
         in: {}. Stop them with `blut cancel {job_id}`, or wait for them to finish, then resume",
        names.join(", ")
    )))
}

/// Stop every process in the leaves recorded for `job_id` that still hold
/// any: SIGTERM to each, then, after a 10 s grace, `cgroup.kill` (SIGKILL to
/// the whole leaf at once; each pid when the kernel predates it),
/// as `systemctl stop` does for a unit. Emptied leaves are removed. Returns
/// the leaves stopped; errors naming any still populated.
pub fn cancel_cgroup_leaves(job_id: &str) -> Result<Vec<PathBuf>> {
    cancel_cgroup_leaves_at(&paths::jobs_dir()?.join(job_id), CGROUP_STOP_GRACE)
}

pub(crate) fn cancel_cgroup_leaves_at(
    job_dir: &Path,
    grace: std::time::Duration,
) -> Result<Vec<PathBuf>> {
    let live = live_cgroup_leaves_at(job_dir)?;
    if live.is_empty() {
        return Ok(live);
    }
    let all_empty = |deadline: std::time::Instant| {
        wait_until(deadline, || live.iter().all(|l| leaf_pids(l).is_empty()))
    };
    for leaf in &live {
        signal_pids(&leaf_pids(leaf), false);
    }
    if !all_empty(std::time::Instant::now() + grace) {
        for leaf in &live {
            if std::fs::write(leaf.join("cgroup.kill"), b"1").is_err() {
                signal_pids(&leaf_pids(leaf), true);
            }
        }
        all_empty(std::time::Instant::now() + CGROUP_KILL_WAIT);
    }
    let still: Vec<String> = live
        .iter()
        .filter(|l| !leaf_pids(l).is_empty())
        .map(|l| l.display().to_string())
        .collect();
    for leaf in &live {
        // rmdir succeeds only on an empty cgroup; a leftover is harmless.
        let _ = std::fs::remove_dir(leaf);
    }
    if !still.is_empty() {
        return Err(TrainError::other(format!(
            "cgroup leaf(s) {} still hold processes after SIGTERM and cgroup.kill",
            still.join(", ")
        )));
    }
    Ok(live)
}

fn wait_until(deadline: std::time::Instant, mut done: impl FnMut() -> bool) -> bool {
    loop {
        if done() {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[cfg(unix)]
fn signal_pids(pids: &[u32], kill: bool) {
    use nix::sys::signal::{Signal, kill as send};
    use nix::unistd::Pid;
    let signal = if kill {
        Signal::SIGKILL
    } else {
        Signal::SIGTERM
    };
    for &pid in pids {
        let _ = send(Pid::from_raw(pid as i32), signal);
    }
}

#[cfg(not(unix))]
fn signal_pids(_pids: &[u32], _kill: bool) {}

/// Stop the processes left in the job's recorded cgroup leaves and say what
/// happened. A stage placed in a leaf by the `cgroup2` backend keeps running
/// when the BLUT process that started it is killed.
fn stop_cgroup_leaves(job_id: &str) {
    if cgroup_leaf_paths(job_id)
        .map(|n| n.is_empty())
        .unwrap_or(true)
    {
        return;
    }
    match cancel_cgroup_leaves(job_id) {
        Ok(leaves) if leaves.is_empty() => {}
        Ok(leaves) => {
            let names: Vec<String> = leaves.iter().map(|l| l.display().to_string()).collect();
            eprintln!("stopped cgroup leaf(s) {} of {job_id}", names.join(", "));
        }
        Err(e) => eprintln!("warning: could not stop the cgroup leaves of {job_id}: {e}"),
    }
}

/// Why `plan resume` must not start `job_id` yet, or `None`: its BLUT process
/// is still running, or a Slurm job ([`slurm_resume_blocker`]), systemd unit
/// ([`systemd_resume_blocker`]) or cgroup-v2 leaf ([`cgroup_resume_blocker`])
/// one of its stages started still runs. Resuming next to any of them would
/// put two trainers on one job's work. A check that cannot be made (no
/// `squeue`, no systemd user bus) does not block.
///
/// A live job that is paused (#142) is named as such: it is unpaused, not
/// resumed.
pub fn resume_blocker(job_id: &str) -> Option<String> {
    if let Some(pid) = live_driver(job_id) {
        if crate::pause::paused_nodes(job_id).is_ok_and(|nodes| !nodes.is_empty()) {
            return Some(format!("job {job_id} is paused; run blut resume {job_id}"));
        }
        return Some(format!(
            "job {job_id} is still running (blut pid {pid}); wait for it to finish, \
             or stop it with `blut cancel {job_id}`, then resume"
        ));
    }
    if let Ok(Some(why)) = slurm_resume_blocker(job_id) {
        return Some(why);
    }
    if let Ok(Some(why)) = systemd_resume_blocker(job_id) {
        return Some(why);
    }
    if let Ok(Some(why)) = cgroup_resume_blocker(job_id) {
        return Some(why);
    }
    None
}

/// File naming the blut process that executes a job in-process.
const DRIVER_FILE: &str = "driver";

/// Record THIS process as the driver of `job_id` until the returned guard
/// drops. The record is what lets a separate process tell a live job from a
/// dead one when no trainer child exists (`blut jobs`), stop it (`blut
/// cancel`), and refuse to resume it underneath itself (`blut plan resume`).
/// It survives only an abnormal exit (SIGKILL, OOM kill, power loss), which
/// is exactly the case it is there to detect. Recording is best-effort: a
/// failure is logged and the job runs as before.
///
/// The record reads `<pid>[ <start_time>] boot=<boot id>`. The boot id
/// ([`crate::host_identity::boot_id`]; left out on a host without one) is
/// how `blut queue recover` tells a job whose driver was lost to a reboot
/// from one that runs, or died, in this boot (#142).
pub fn record_driver(job_id: &str) -> DriverRecord {
    let me = crate::python_kill::capture_identity(std::process::id());
    let body = driver_record_body(&me, crate::host_identity::boot_id().as_deref());
    let written = paths::job_dir(job_id)
        .and_then(|dir| {
            let path = dir.join(DRIVER_FILE);
            std::fs::write(&path, body).map_err(|e| TrainError::Io { path, source: e })
        })
        .map_err(|e| tracing::warn!("record driver for {job_id}: {e}"))
        .is_ok();
    DriverRecord {
        job_id: job_id.to_string(),
        written,
    }
}

/// The body of a driver record for `me` in boot `boot`. A boot id with
/// whitespace in it would split into two tokens, so it is left out.
pub(crate) fn driver_record_body(
    me: &crate::python_kill::ChildIdentity,
    boot: Option<&str>,
) -> String {
    let mut body = match me.start_time {
        Some(start) => format!("{} {start}", me.pid),
        None => me.pid.to_string(),
    };
    if let Some(boot) = boot.filter(|b| !b.is_empty() && !b.chars().any(char::is_whitespace)) {
        body.push_str(" boot=");
        body.push_str(boot);
    }
    body
}

/// Guard returned by [`record_driver`]; removes the record on drop.
#[must_use = "the driver record is removed when this guard drops"]
pub struct DriverRecord {
    job_id: String,
    written: bool,
}

impl Drop for DriverRecord {
    fn drop(&mut self) {
        // Keep the record when the job is still marked `running`: the run
        // ended without recording a final state (the state write failed, e.g.
        // on a full disk), and the record is then the only thing that lets
        // `blut jobs` see that this process is gone.
        if self.written && read_state(&self.job_id).ok() != Some(JobState::Running) {
            let _ = clear_driver(&self.job_id);
        }
    }
}

/// A job's driver record ([`record_driver`]): the process and the boot it
/// ran in.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverInfo {
    /// The driver process: `pid` and, where the platform exposes it, the
    /// process start time that guards against pid reuse.
    pub identity: crate::python_kill::ChildIdentity,
    /// The boot the driver ran in; `None` for a record written before boot
    /// ids were recorded, or on a host without one.
    pub boot_id: Option<String>,
}

impl DriverInfo {
    /// A record of `identity` in boot `boot_id`.
    pub fn new(identity: crate::python_kill::ChildIdentity, boot_id: Option<String>) -> Self {
        Self { identity, boot_id }
    }
}

/// Parse a driver record body. The first token is the pid, the first later
/// bare number the start time and a `boot=` token the boot id, so `pid`,
/// `pid start`, `pid boot=x` and `pid start boot=x` all read; other tokens
/// are skipped. `None` when the first token is not a pid.
pub(crate) fn parse_driver_record(body: &str) -> Option<DriverInfo> {
    let mut parts = body.split_whitespace();
    let pid = parts.next()?.parse::<u32>().ok()?;
    let mut start_time = None;
    let mut boot_id = None;
    for part in parts {
        if let Some(boot) = part.strip_prefix("boot=") {
            if boot_id.is_none() && !boot.is_empty() {
                boot_id = Some(boot.to_string());
            }
        } else if start_time.is_none()
            && let Ok(start) = part.parse::<u64>()
        {
            start_time = Some(start);
        }
    }
    Some(DriverInfo {
        identity: crate::python_kill::ChildIdentity {
            pid,
            pgid: pid,
            start_time,
        },
        boot_id,
    })
}

/// The recorded driver of `job_id`, if any (`pid` and, where the platform
/// exposes it, the process start time that guards against pid reuse).
pub fn read_driver(job_id: &str) -> Result<Option<crate::python_kill::ChildIdentity>> {
    Ok(read_driver_info(job_id)?.map(|info| info.identity))
}

/// The recorded driver of `job_id` with the boot it ran in, if any.
pub fn read_driver_info(job_id: &str) -> Result<Option<DriverInfo>> {
    read_driver_info_at(&paths::job_dir(job_id)?)
}

/// [`read_driver_info`] of the job directory `job_dir`, by path: the
/// directory is not created.
pub fn read_driver_info_at(job_dir: &Path) -> Result<Option<DriverInfo>> {
    let path = job_dir.join(DRIVER_FILE);
    let body = match std::fs::read_to_string(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(TrainError::Io { path, source: e }),
    };
    Ok(parse_driver_record(&body))
}

fn clear_driver(job_id: &str) -> Result<()> {
    let path = paths::job_dir(job_id)?.join(DRIVER_FILE);
    let _ = std::fs::remove_file(path);
    Ok(())
}

/// The pid of the process still executing `job_id`, or `None` when no
/// driver is recorded or the recorded one is gone (or its pid was reused).
pub fn live_driver(job_id: &str) -> Option<u32> {
    read_driver(job_id)
        .ok()
        .flatten()
        .filter(crate::python_kill::identity_alive)
        .map(|d| d.pid)
}

/// True only when the recorded driver is definitively not running. Off Unix
/// liveness cannot be probed, so this never claims a driver is gone there.
#[cfg(unix)]
fn driver_gone(d: &crate::python_kill::ChildIdentity) -> bool {
    !crate::python_kill::identity_alive(d)
}

#[cfg(not(unix))]
fn driver_gone(_d: &crate::python_kill::ChildIdentity) -> bool {
    false
}

/// Other `running` jobs whose recorded driver is the same live process.
fn jobs_sharing_driver(job_id: &str, driver: &crate::python_kill::ChildIdentity) -> Vec<String> {
    let Ok(dir) = paths::jobs_dir() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let Ok(id) = entry.file_name().into_string() else {
            continue;
        };
        if id == job_id || !entry.path().join(DRIVER_FILE).is_file() {
            continue;
        }
        if read_state(&id).ok() == Some(JobState::Running)
            && read_driver(&id).ok().flatten().is_some_and(|other| {
                other.pid == driver.pid && other.start_time == driver.start_time
            })
        {
            out.push(id);
        }
    }
    out.sort();
    out
}

/// Remove a job's `pid` file (called when the job's last live child
/// exits, or on cancel) so a stale/reused pgid can't be signalled later.
pub fn clear_pid(job_id: &str) -> Result<()> {
    let path = paths::job_dir(job_id)?.join("pid");
    let _ = std::fs::remove_file(path);
    Ok(())
}

/// Public path getter for tools that want to reach into a job dir
/// directly (log tail, etc.).
pub fn job_dir_path(job_id: &str) -> Result<PathBuf> {
    paths::job_dir(job_id)
}

/// Convenience: tail the last N lines of the rendered log.
pub fn tail_log(job_id: &str, lines: usize) -> Result<String> {
    let updates = read_status(job_id)?;
    let rendered = render_log(&updates);
    Ok(rendered
        .lines()
        .rev()
        .take(lines)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    #[test]
    fn rotate_rolls_over_at_cap_and_preserves_history() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("status.jsonl");

        // Under cap: no rotation.
        std::fs::write(&path, b"a\nb\n").unwrap();
        assert!(!rotate_status_with_cap(&path, 1024));
        assert!(!path.with_extension("jsonl.1").exists());

        // At/over cap: rotate to .1, original gone.
        assert!(rotate_status_with_cap(&path, 4));
        assert!(path.with_extension("jsonl.1").exists());
        assert!(!path.exists());
        assert_eq!(
            std::fs::read_to_string(path.with_extension("jsonl.1")).unwrap(),
            "a\nb\n"
        );

        // Fresh writes land in a new current file; both generations readable.
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .unwrap();
        writeln!(f, "c").unwrap();
        // read_status order = .1 (older) then current (newer).
        let combined = {
            let mut out = String::new();
            for p in [path.with_extension("jsonl.1"), path.clone()] {
                out.push_str(&std::fs::read_to_string(&p).unwrap());
            }
            out
        };
        assert_eq!(combined, "a\nb\nc\n");
    }

    #[test]
    fn rotate_cap_zero_disables() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("status.jsonl");
        std::fs::write(&path, vec![0u8; 1_000_000]).unwrap();
        assert!(!rotate_status_with_cap(&path, 0));
        assert!(path.exists());
    }

    fn with_jobs_dir<F: FnOnce()>(f: F) {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        if let Err(panic) = r {
            std::panic::resume_unwind(panic);
        }
    }

    fn sample_spec() -> TrainSpec {
        TrainSpec {
            base_model: "Qwen/Qwen3-7B".into(),
            output_name: "test-out".into(),
            output_dir: PathBuf::from("/tmp/lamu-train-test"),
            method: crate::spec::Method::QLora {
                rank: 16,
                alpha: 32,
            },
            dataset: crate::spec::DatasetSource::JsonlPath {
                path: PathBuf::from("/tmp/x.jsonl"),
            },
            optimizer: crate::spec::Optim::AdamW,
            lr: 2e-4,
            epochs: 1,
            batch_size: 1,
            grad_accum: 1,
            seq_len: 512,
            seed: 42,
            quant: "Q4_K_M".into(),
            skip_convert: false,
            dpo_beta: None,
            nproc_per_node: 1,
            nnodes: 1,
        }
    }

    #[test]
    fn job_id_format_is_sortable() {
        let a = new_job_id();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let b = new_job_id();
        assert_ne!(a, b);
        // Lexicographic order matches chronological order — both
        // the timestamp prefix and the nanosecond suffix are
        // fixed-width zero-padded decimal.
        assert!(a < b, "a={a} b={b}");
        // Shape: YYYYMMDD-HHMMSS-NNNNNNNNN = 25 chars.
        assert_eq!(a.len(), 25, "id={a}");
    }

    #[test]
    fn write_then_read_spec_roundtrip() {
        with_jobs_dir(|| {
            let id = "test-spec-rt";
            let spec = sample_spec();
            write_spec(id, &spec).unwrap();
            let back = read_spec(id).unwrap();
            assert_eq!(back.base_model, spec.base_model);
            assert_eq!(back.output_name, spec.output_name);
        });
    }

    #[test]
    fn append_then_read_status() {
        with_jobs_dir(|| {
            let id = "test-status";
            for s in 1..=3 {
                append_status(
                    id,
                    &StatusUpdate::Step {
                        step: s,
                        total: 3,
                        loss: 1.0 / s as f32,
                        lr: 0.0001,
                        vram_mb: 1234,
                    },
                )
                .unwrap();
            }
            append_status(
                id,
                &StatusUpdate::Done {
                    final_loss: 0.123,
                    checkpoint_dir: PathBuf::from("/tmp/x"),
                },
            )
            .unwrap();
            let back = read_status(id).unwrap();
            assert_eq!(back.len(), 4);
            assert!(matches!(back[3], StatusUpdate::Done { .. }));
        });
    }

    /// A plan launch writes trainer progress only as `stage_step` events (the
    /// trainer stage forwards each `StatusUpdate`), and `read_status` parsed
    /// only bare update lines: `blut logs` printed nothing and `blut jobs` had
    /// no step, loss or final loss for any job a recipe ran.
    #[test]
    fn read_status_includes_updates_a_stage_forwarded() {
        use crate::framework::status::{HostedEvent, StageEvent};
        with_jobs_dir(|| {
            let id = "20261030-000000-000000001";
            let dir = paths::job_dir(id).unwrap();
            std::fs::create_dir_all(&dir).unwrap();
            let step = |update: serde_json::Value| {
                serde_json::to_string(&HostedEvent::wrap(
                    &None,
                    StageEvent::StageStep {
                        node_idx: 2,
                        stage_name: "train".into(),
                        update,
                    },
                ))
                .unwrap()
            };
            let as_value = |u: &StatusUpdate| serde_json::to_value(u).unwrap();
            let lines = [
                "{\"kind\":\"stage_begin\",\"node_idx\":2,\"stage_name\":\"train\",\"input_hash\":\"x\"}"
                    .to_string(),
                step(as_value(&StatusUpdate::Heartbeat {
                    phase: Some("load".into()),
                    vram_mb: None,
                })),
                step(as_value(&StatusUpdate::Step {
                    step: 1,
                    total: 2,
                    loss: 2.0,
                    lr: 0.001,
                    vram_mb: 0,
                })),
                // Not trainer protocol: metrics, gauges, a cookbook's own kind.
                step(serde_json::json!({"step": 1, "val_r": 0.4})),
                step(serde_json::json!({"kind": "gpu_gauge", "gpu_util": 90.0})),
                step(serde_json::json!({"kind": "hf_step", "step": 1, "loss": 1.0})),
                // A forwarded peer's line carries a `host` tag.
                format!(
                    "{{\"host\":\"ab12\",{}",
                    &step(as_value(&StatusUpdate::Step {
                        step: 2,
                        total: 2,
                        loss: 1.0,
                        lr: 0.001,
                        vram_mb: 0,
                    }))[1..]
                ),
                step(as_value(&StatusUpdate::Done {
                    final_loss: 0.5,
                    checkpoint_dir: PathBuf::from("/ckpt"),
                })),
                "{\"kind\":\"stage_end\",\"node_idx\":2,\"stage_name\":\"train\"}".to_string(),
            ];
            std::fs::write(dir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();
            // A bare update line (the single-trainer launch's format) still reads.
            append_status(
                id,
                &StatusUpdate::Eval {
                    step: 2,
                    eval_loss: 0.7,
                },
            )
            .unwrap();

            let progress = read_progress(id).unwrap();
            let kinds: Vec<(&str, Option<u32>)> = progress
                .iter()
                .map(|p| {
                    let kind = match p.update {
                        StatusUpdate::Heartbeat { .. } => "heartbeat",
                        StatusUpdate::Step { .. } => "step",
                        StatusUpdate::Done { .. } => "done",
                        StatusUpdate::Eval { .. } => "eval",
                        _ => "other",
                    };
                    (kind, p.source.as_ref().map(|(idx, _)| *idx))
                })
                .collect();
            assert_eq!(
                kinds,
                [
                    ("heartbeat", Some(2)),
                    ("step", Some(2)),
                    ("step", Some(2)),
                    ("done", Some(2)),
                    ("eval", None),
                ]
            );
            assert_eq!(read_status(id).unwrap().len(), 5);
            write_state(id, JobState::Done).unwrap();
            let summary = list_jobs().unwrap().pop().unwrap();
            assert_eq!(summary.last_step, Some(2));
            assert_eq!(summary.last_loss, Some(1.0));
            assert_eq!(summary.final_loss, Some(0.5));
        });
    }

    #[test]
    fn pid_round_trip() {
        with_jobs_dir(|| {
            let id = "test-pid";
            assert!(read_pid(id).unwrap().is_none());
            write_pid(id, 12345).unwrap();
            assert_eq!(read_pid(id).unwrap(), Some(12345));
        });
    }

    /// Sets `dir`'s modification time `age` into the past.
    #[cfg(unix)]
    fn age_dir(dir: &Path, age: std::time::Duration) {
        let when = std::time::SystemTime::now() - age;
        std::fs::File::open(dir)
            .unwrap()
            .set_modified(when)
            .unwrap();
    }

    /// #193: a job directory without a state file (empty, or holding only a
    /// lock file) is not a running job once it is older than the grace.
    #[cfg(unix)]
    #[test]
    fn an_old_job_dir_without_a_state_file_is_failed() {
        with_jobs_dir(|| {
            let dir = paths::jobs_dir().unwrap();
            for (id, files) in [
                ("20260618-070000-000000001", &[][..]),
                ("20260618-070000-000000002", &[".state.lock"][..]),
            ] {
                std::fs::create_dir_all(dir.join(id)).unwrap();
                for file in files {
                    std::fs::write(dir.join(id).join(file), "").unwrap();
                }
                age_dir(&dir.join(id), STATELESS_GRACE * 2);
            }
            let states: Vec<_> = list_jobs().unwrap().iter().map(|j| j.state).collect();
            assert_eq!(states, [JobState::Failed, JobState::Failed]);
        });
    }

    /// A launch writes its state right after it makes the directory: within
    /// the grace a directory without one still reads as running.
    #[test]
    fn a_fresh_job_dir_without_a_state_file_is_running() {
        with_jobs_dir(|| {
            std::fs::create_dir_all(paths::jobs_dir().unwrap().join("fresh")).unwrap();
            assert_eq!(list_jobs().unwrap()[0].state, JobState::Running);
        });
    }

    /// An old directory without a state file whose recorded driver still
    /// lives is not orphaned.
    #[cfg(unix)]
    #[test]
    fn an_old_stateless_job_dir_with_a_live_driver_is_running() {
        with_jobs_dir(|| {
            let id = "stateless-driver";
            let _driver = record_driver(id);
            age_dir(&paths::jobs_dir().unwrap().join(id), STATELESS_GRACE * 2);
            assert_eq!(list_jobs().unwrap()[0].state, JobState::Running);
        });
    }

    #[test]
    fn state_round_trip() {
        with_jobs_dir(|| {
            let id = "test-state";
            write_state(id, JobState::Running).unwrap();
            assert_eq!(read_state(id).unwrap(), JobState::Running);
            write_state(id, JobState::Done).unwrap();
            assert_eq!(read_state(id).unwrap(), JobState::Done);
        });
    }

    #[test]
    fn list_jobs_returns_sorted() {
        with_jobs_dir(|| {
            for id in [
                "20260510-100000-100000000",
                "20260510-110000-200000000",
                "20260510-090000-300000000",
            ] {
                write_state(id, JobState::Done).unwrap();
            }
            let listed = list_jobs().unwrap();
            assert_eq!(listed.len(), 3);
            assert_eq!(listed[0].id, "20260510-090000-300000000");
            assert_eq!(listed[2].id, "20260510-110000-200000000");
        });
    }

    #[test]
    fn list_jobs_handles_missing_dir() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var(
                "LAMU_TRAIN_JOBS_DIR",
                "/tmp/lamu-jobs-truly-nonexistent-xyz",
            );
        }
        let r = list_jobs().unwrap();
        assert!(r.is_empty());
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    #[test]
    fn resolve_job_id_by_prefix() {
        with_jobs_dir(|| {
            for id in ["20260510-100000-000000001", "20260510-110000-000000002"] {
                write_state(id, JobState::Done).unwrap();
            }
            assert_eq!(
                resolve_job_id("20260510-1100").unwrap(),
                "20260510-110000-000000002"
            );
            assert!(resolve_job_id("20260510").is_err()); // ambiguous
            assert!(resolve_job_id("nope").is_err()); // no match
        });
    }

    #[test]
    fn render_log_renders_each_kind() {
        let updates = vec![
            StatusUpdate::Step {
                step: 1,
                total: 10,
                loss: 1.5,
                lr: 0.0002,
                vram_mb: 8000,
            },
            StatusUpdate::Eval {
                step: 5,
                eval_loss: 0.9,
            },
            StatusUpdate::Saved {
                path: PathBuf::from("/tmp/ckpt"),
            },
            StatusUpdate::Done {
                final_loss: 0.5,
                checkpoint_dir: PathBuf::from("/tmp/ckpt"),
            },
        ];
        let r = render_log(&updates);
        assert!(r.contains("step 1/10"));
        assert!(r.contains("eval @5"));
        assert!(r.contains("saved /tmp/ckpt"));
        assert!(r.contains("done"));
    }

    #[test]
    fn unix_to_ymdhms_known_dates() {
        // 1970-01-01 00:00:00 UTC
        assert_eq!(unix_to_ymdhms(0), (1970, 1, 1, 0, 0, 0));
        // 2024-01-01 00:00:00 UTC
        assert_eq!(unix_to_ymdhms(1_704_067_200), (2024, 1, 1, 0, 0, 0));
        // 2026-05-10 12:34:56 UTC = 1_778_412_896
        let (y, m, _d, h, mi, se) = unix_to_ymdhms(1_778_761_896);
        assert_eq!((y, m), (2026, 5));
        assert_eq!((h, mi, se), (12, 31, 36));
    }

    // ── MONITOR-2: JobState liveness reconciliation ─────────────────

    /// The conservative guards on `reconcile_liveness`, exercised
    /// directly (no process needed): terminal states pass through
    /// untouched, and a Running job with no recorded pid stays Running.
    #[test]
    fn reconcile_liveness_is_conservative() {
        // Terminal states are authoritative — never second-guessed even
        // with a definitely-dead pid (pid 1 is init; we pass None to keep
        // it deterministic, and also a clearly-dead-shaped pid below).
        assert_eq!(
            reconcile_liveness(JobState::Done, Some(999_999_999)),
            JobState::Done
        );
        assert_eq!(reconcile_liveness(JobState::Failed, None), JobState::Failed);
        assert_eq!(
            reconcile_liveness(JobState::Cancelled, Some(999_999_999)),
            JobState::Cancelled
        );
        // Running with NO recorded pid → left Running (don't false-fail a
        // just-spawned job that hasn't published its pid yet).
        assert_eq!(
            reconcile_liveness(JobState::Running, None),
            JobState::Running
        );
    }

    /// MONITOR-2 core: a job left in `Running` on disk whose recorded pid
    /// is definitively dead must be REPORTED as `Failed` by the listing
    /// path (`list_jobs`/`summarize`). We get a guaranteed-dead pid by
    /// spawning a trivial process, reaping it, and polling until the
    /// kernel reports it gone.
    #[cfg(unix)]
    #[test]
    fn dead_pid_running_job_reconciled_to_failed() {
        use crate::python_kill::{PidStatus, pid_alive};
        use std::process::Command;
        use std::time::{Duration, Instant};

        // Spawn + reap a short-lived process so its pid is definitively
        // gone (and reaped → no zombie keeping it "alive").
        let mut child = Command::new("true").spawn().expect("spawn `true`");
        let dead_pid = child.id();
        child.wait().expect("reap `true`");
        // Poll until the kernel reports the pid gone (ESRCH). If it never
        // goes (pid reused by an unrelated process within the window),
        // skip rather than assert a flaky result.
        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_alive(dead_pid) != PidStatus::Gone && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if pid_alive(dead_pid) != PidStatus::Gone {
            eprintln!("skipping: pid {dead_pid} did not become Gone (reused?)");
            return;
        }

        with_jobs_dir(|| {
            let id = "20260528-120000-000000001";
            // On-disk state says Running, but the recorded pid is dead.
            write_state(id, JobState::Running).unwrap();
            write_pid(id, dead_pid).unwrap();

            let listed = list_jobs().unwrap();
            let job = listed.iter().find(|j| j.id == id).expect("job listed");
            assert_eq!(
                job.state,
                JobState::Failed,
                "dead-pid Running job must be reported Failed (MONITOR-2)"
            );
            // The on-disk `state` file is left untouched (reconciliation
            // is report-only here) — the pid is still surfaced.
            assert_eq!(read_state(id).unwrap(), JobState::Running);
            assert_eq!(job.pid, Some(dead_pid));
        });
    }

    /// A Running job whose recorded pid is a *live* process must stay
    /// Running — the reconciliation must not false-positive a healthy
    /// job.
    #[cfg(unix)]
    #[test]
    fn live_pid_running_job_stays_running() {
        use std::process::Command;

        // A real, live child that outlives the assertion.
        let mut child = Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn `sleep 30`");
        let live_pid = child.id();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_jobs_dir(|| {
                let id = "20260528-120000-000000002";
                write_state(id, JobState::Running).unwrap();
                write_pid(id, live_pid).unwrap();

                let listed = list_jobs().unwrap();
                let job = listed.iter().find(|j| j.id == id).expect("job listed");
                assert_eq!(
                    job.state,
                    JobState::Running,
                    "live-pid Running job must stay Running (no false Failed)"
                );
            });
        }));

        // Always clean up the live child, even if the assertion panicked.
        let _ = child.kill();
        let _ = child.wait();
        if let Err(p) = result {
            std::panic::resume_unwind(p);
        }
    }

    // ── Job driver: cancel / liveness for in-process jobs ───────────

    /// Spawn `sleep 30` as a stand-in driver and reap it on a thread, so its
    /// exit is observable (an unreaped child would linger as a zombie).
    #[cfg(target_os = "linux")]
    fn spawn_driver_stand_in() -> (
        crate::python_kill::ChildIdentity,
        std::sync::mpsc::Receiver<()>,
    ) {
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn `sleep 30`");
        let identity = crate::python_kill::capture_identity(child.id());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = child.wait();
            let _ = tx.send(());
        });
        (identity, rx)
    }

    #[cfg(target_os = "linux")]
    fn write_driver_file(id: &str, d: &crate::python_kill::ChildIdentity) {
        let body = format!("{} {}", d.pid, d.start_time.expect("linux start time"));
        std::fs::write(paths::job_dir(id).unwrap().join(DRIVER_FILE), body).unwrap();
    }

    fn block_on<F: std::future::Future>(f: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(f)
    }

    /// `blut cancel` on a job whose stages run in-process (no trainer child,
    /// so no `pid` file) used to print "cancelled." and exit 0 while the job
    /// ran on to `done`. It must stop the driving process.
    #[cfg(target_os = "linux")]
    #[test]
    fn cancel_stops_the_driver_of_an_in_process_job() {
        let (driver, exited) = spawn_driver_stand_in();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_jobs_dir(|| {
                let id = "20261020-000000-000000001";
                write_state(id, JobState::Running).unwrap();
                write_driver_file(id, &driver);
                block_on(cancel_job(id, std::time::Duration::from_secs(5))).unwrap();
                assert!(
                    exited
                        .recv_timeout(std::time::Duration::from_secs(10))
                        .is_ok(),
                    "the driver must have been stopped"
                );
                assert_eq!(read_state(id).unwrap(), JobState::Cancelled);
                assert!(read_driver(id).unwrap().is_none());
            })
        }));
        let _ = nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(driver.pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        );
        if let Err(p) = result {
            std::panic::resume_unwind(p);
        }
    }

    /// A driver that runs several jobs (a sweep or backfill) is not stopped to
    /// cancel one of them; the refusal says how to stop the batch.
    #[cfg(target_os = "linux")]
    #[test]
    fn cancel_refuses_a_driver_shared_with_other_running_jobs() {
        let (driver, exited) = spawn_driver_stand_in();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_jobs_dir(|| {
                for id in ["20261020-000000-000000002", "20261020-000000-000000003"] {
                    write_state(id, JobState::Running).unwrap();
                    write_driver_file(id, &driver);
                }
                let err = block_on(cancel_job(
                    "20261020-000000-000000002",
                    std::time::Duration::from_secs(1),
                ))
                .expect_err("must refuse");
                assert!(err.to_string().contains("kill -TERM"), "{err}");
                assert!(
                    exited
                        .recv_timeout(std::time::Duration::from_millis(300))
                        .is_err(),
                    "the shared driver must not be signalled"
                );
                assert_eq!(
                    read_state("20261020-000000-000000002").unwrap(),
                    JobState::Running
                );
            })
        }));
        let _ = nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(driver.pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        );
        if let Err(p) = result {
            std::panic::resume_unwind(p);
        }
    }

    /// Cancelling a job that already finished must not rewrite its state:
    /// `done` used to become `cancelled`.
    #[test]
    fn cancel_leaves_a_finished_job_alone() {
        with_jobs_dir(|| {
            let id = "20261020-000000-000000004";
            write_state(id, JobState::Done).unwrap();
            block_on(cancel_job(id, std::time::Duration::from_secs(1))).unwrap();
            assert_eq!(read_state(id).unwrap(), JobState::Done);
        });
    }

    /// A job whose driver was SIGKILLed (no trainer child, so no `pid` file)
    /// used to stay `running` forever in `blut jobs`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_job_whose_driver_died_is_reported_failed() {
        let (driver, exited) = spawn_driver_stand_in();
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(driver.pid as i32),
            nix::sys::signal::Signal::SIGKILL,
        )
        .unwrap();
        exited
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("driver stand-in exits");
        with_jobs_dir(|| {
            let id = "20261020-000000-000000005";
            write_state(id, JobState::Running).unwrap();
            write_driver_file(id, &driver);
            let job = list_jobs()
                .unwrap()
                .into_iter()
                .find(|j| j.id == id)
                .unwrap();
            assert_eq!(job.state, JobState::Failed);
            assert_eq!(live_driver(id), None);
        });
    }

    /// The record names this process while the guard lives and is removed
    /// when it drops (the normal-exit path).
    #[cfg(target_os = "linux")]
    #[test]
    fn driver_record_names_this_process_until_dropped() {
        with_jobs_dir(|| {
            let id = "20261020-000000-000000006";
            let guard = record_driver(id);
            assert_eq!(live_driver(id), Some(std::process::id()));
            drop(guard);
            assert!(read_driver(id).unwrap().is_none());
        });
    }

    /// A run that could not write its final state (full disk) left the job
    /// `running` with no trace of its process, so it looked live forever.
    #[test]
    fn driver_record_outlives_a_run_that_never_left_running() {
        with_jobs_dir(|| {
            let id = "20261020-000000-000000007";
            write_state(id, JobState::Running).unwrap();
            drop(record_driver(id));
            assert!(read_driver(id).unwrap().is_some());
            write_state(id, JobState::Done).unwrap();
            drop(record_driver(id));
            assert!(read_driver(id).unwrap().is_none());
        });
    }

    // ── systemd units a job's stages were placed in ─────────────────

    /// The record mirrors the Slurm one: one name per line, recorded once,
    /// `.service` optional on the way in; a line that is not a unit name BLUT
    /// gives a stage is never handed to `systemctl`.
    #[test]
    fn systemd_units_are_recorded_once_and_read_back() {
        with_jobs_dir(|| {
            let id = "20261030-000000-000000001";
            let dir = paths::job_dir(id).unwrap();
            assert!(systemd_unit_names(id).unwrap().is_empty());
            record_systemd_unit(&dir, "blut-train-12-1").unwrap();
            record_systemd_unit(&dir, "blut-train-12-1.service").unwrap();
            record_systemd_unit(&dir, "blut-eval-12-2").unwrap();
            assert!(record_systemd_unit(&dir, "x; rm -rf /").is_err());
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(dir.join(SYSTEMD_UNITS_FILE))
                .unwrap();
            use std::io::Write;
            writeln!(f, "planted unit.service\n").unwrap();
            assert_eq!(
                systemd_unit_names(id).unwrap(),
                vec!["blut-train-12-1".to_string(), "blut-eval-12-2".to_string()]
            );
        });
    }

    #[test]
    fn systemctl_show_blocks_parse_and_only_the_jobs_running_unit_counts() {
        let out = "Id=blut-a-1-1.service\nDescription=blut job J\nActiveState=active\n\n\
                   Id=blut-b-1-2.service\nDescription=blut-b-1-2.service\nActiveState=inactive\n\n\
                   Id=blut-c-1-3.service\nActiveState=deactivating\nDescription=blut job J\n\
                   \nId=blut-d-1-4.service\nDescription=blut job other\nActiveState=active\n";
        let units = parse_systemctl_show(out);
        assert_eq!(units.len(), 4);
        assert_eq!(
            units[2],
            ShownUnit {
                id: "blut-c-1-3.service".into(),
                active_state: "deactivating".into(),
                description: "blut job J".into(),
            }
        );
        let running: Vec<&str> = units
            .iter()
            .filter(|u| u.runs_for("blut job J"))
            .map(|u| u.id.as_str())
            .collect();
        // b is gone; d has the name pattern but belongs to another job.
        assert_eq!(running, ["blut-a-1-1.service", "blut-c-1-3.service"]);
        for state in ["inactive", "failed", "maintenance", ""] {
            let u = ShownUnit {
                id: "x.service".into(),
                active_state: state.into(),
                description: "blut job J".into(),
            };
            assert!(!u.runs_for("blut job J"), "{state}");
        }
    }

    #[test]
    fn the_unit_description_names_the_job() {
        assert_eq!(
            systemd_unit_description(Path::new("/jobs/20261030-000000-000000001")),
            "blut job 20261030-000000-000000001"
        );
    }

    /// No record, no `systemctl` call, nothing to block or stop.
    #[test]
    fn a_job_without_units_has_none_live_and_no_blocker() {
        with_jobs_dir(|| {
            let id = "20261030-000000-000000002";
            write_state(id, JobState::Running).unwrap();
            // A job whose driver is gone: this process wrote its state.
            clear_driver(id).unwrap();
            assert!(live_systemd_units(id).unwrap().is_empty());
            assert_eq!(systemd_resume_blocker(id).unwrap(), None);
            assert!(cancel_systemd_units(id).unwrap().is_empty());
            assert_eq!(resume_blocker(id), None);
        });
    }

    // ── cgroup-v2 leaves a job's stages were placed in ─────────────

    /// A process standing in for a stage left running in a leaf: reaped by a
    /// thread as soon as it exits, so its pid stops existing then.
    #[cfg(unix)]
    fn orphan_in_fake_leaf(leaf: &Path) -> (u32, std::thread::JoinHandle<Option<i32>>) {
        let mut child = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        std::fs::create_dir_all(leaf).unwrap();
        std::fs::write(leaf.join("cgroup.procs"), format!("{pid}\n")).unwrap();
        let reaper = std::thread::spawn(move || {
            use std::os::unix::process::ExitStatusExt as _;
            child.wait().ok().and_then(|s| s.signal())
        });
        (pid, reaper)
    }

    /// E2E follow-up: a stage contained in a cgroup-v2 leaf (no systemd user
    /// bus) was not recorded, so a SIGKILLed driver left its trainer running
    /// where `blut cancel` and `plan resume` could not see it. A plain
    /// directory stands in for the leaf (`cgroup.procs` lists the process);
    /// the live test in `containment::cgroup2` uses a real leaf.
    #[cfg(unix)]
    #[test]
    fn a_recorded_cgroup_leaf_blocks_resume_until_cancel_stops_it() {
        with_jobs_dir(|| {
            let id = "20261030-000000-000000003";
            let dir = paths::job_dir(id).unwrap();
            write_state(id, JobState::Running).unwrap();
            // A job whose driver is gone: this process wrote its state.
            clear_driver(id).unwrap();
            let cg = tempfile::tempdir().unwrap();
            let leaf = cg.path().join("blut-train-77-1");
            let (pid, reaper) = orphan_in_fake_leaf(&leaf);
            record_cgroup_leaf(&dir, &leaf).unwrap();
            record_cgroup_leaf(&dir, &leaf).unwrap();
            assert_eq!(
                cgroup_leaf_paths(id).unwrap(),
                vec![leaf.clone()],
                "recorded once"
            );
            assert_eq!(live_cgroup_leaves(id).unwrap(), vec![leaf.clone()]);

            let why = resume_blocker(id).expect("a populated leaf blocks the resume");
            assert!(why.contains(&leaf.display().to_string()), "{why}");
            assert!(why.contains(&format!("blut cancel {id}")), "{why}");

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(cancel_job(id, std::time::Duration::from_secs(1)))
                .unwrap();
            assert_eq!(
                reaper.join().unwrap(),
                Some(nix::sys::signal::Signal::SIGTERM as i32),
                "the orphan was stopped with SIGTERM (pid {pid})"
            );
            assert!(live_cgroup_leaves(id).unwrap().is_empty());
            assert_eq!(resume_blocker(id), None);
            assert_eq!(read_state(id).unwrap(), JobState::Cancelled);
        });
    }

    /// Only the leaf recorded counts: a record that is not a leaf path BLUT
    /// makes is refused or skipped, and a leaf recreated under the same name
    /// (another inode) is not the job's.
    #[cfg(unix)]
    #[test]
    fn only_the_recorded_cgroup_leaf_counts() {
        let job = tempfile::tempdir().unwrap();
        let cg = tempfile::tempdir().unwrap();
        assert!(record_cgroup_leaf(job.path(), Path::new("relative/blut-x-1-1")).is_err());
        assert!(record_cgroup_leaf(job.path(), &cg.path().join("bad name")).is_err());
        assert!(
            record_cgroup_leaf(job.path(), &cg.path().join("missing-1-1")).is_err(),
            "a leaf that does not exist has no inode to record"
        );
        let leaf = cg.path().join("blut-eval-9-2");
        let (pid, reaper) = orphan_in_fake_leaf(&leaf);
        let wrong_inode = leaf_inode(&leaf).unwrap() + 1;
        std::fs::write(
            job.path().join(CGROUP_LEAVES_FILE),
            format!(
                "{wrong_inode} {}\nnot-a-number {}\n7 ../escape/blut-x-1-1\n",
                leaf.display(),
                leaf.display()
            ),
        )
        .unwrap();
        assert!(live_cgroup_leaves_at(job.path()).unwrap().is_empty());
        assert_eq!(cgroup_resume_blocker_at("j", job.path()).unwrap(), None);
        assert!(
            cancel_cgroup_leaves_at(job.path(), std::time::Duration::from_secs(1))
                .unwrap()
                .is_empty(),
            "nothing recorded as this job's is signalled"
        );
        signal_pids(&[pid], true);
        assert!(reaper.join().unwrap().is_some());
    }

    /// The job directory reaches code running on the task `in_job` scopes,    /// The job directory reaches code running on the task `in_job` scopes,
    /// and only there: not outside it, not on a task spawned from it.
    #[cfg(target_os = "linux")]
    #[test]
    fn in_job_scopes_the_job_dir_to_its_task() {
        block_on(async {
            assert_eq!(current_job_dir(), None);
            let dir = PathBuf::from("/jobs/20261030-000000-000000003");
            let seen = in_job(dir.clone(), async {
                tokio::task::yield_now().await;
                let here = current_job_dir();
                let spawned = tokio::spawn(async { current_job_dir() }).await.unwrap();
                (here, spawned)
            })
            .await;
            assert_eq!(seen, (Some(dir), None));
            assert_eq!(current_job_dir(), None);
        });
    }
}

#[cfg(test)]
#[path = "jobs_tests_pol.rs"]
mod tests_pol;
