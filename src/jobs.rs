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

mod cgroup;
mod driver;
mod scope;
mod slurm;
mod systemd;

pub use cgroup::*;
pub use driver::*;
pub use scope::*;
pub use slurm::*;
pub use systemd::*;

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

/// The length of a job id ([`new_job_id`]).
pub const JOB_ID_LEN: usize = 25;

/// The fewest characters of a job id that name it by prefix: its date and
/// its time through the minutes (`YYYYMMDD-HHMM`). The launch judge reads a
/// prefix this long or longer as a read of each job it begins
/// (docs/EXPORT_BOUNDARY.md §3.3 item 3), so nothing shorter may resolve.
pub const JOB_PREFIX_MIN: usize = 13;

/// Whether byte `b` may stand at position `at` of a job id
/// (`YYYYMMDD-HHMMSS-NNNNNNNNN`).
pub fn job_id_byte(at: usize, b: u8) -> bool {
    match at {
        8 | 15 => b == b'-',
        _ => b.is_ascii_digit(),
    }
}

/// Whether `query` may name jobs by prefix: it is shaped as the start of a
/// job id, [`JOB_PREFIX_MIN`] characters or more and shorter than one.
pub fn is_job_id_prefix(query: &str) -> bool {
    (JOB_PREFIX_MIN..JOB_ID_LEN).contains(&query.len())
        && query.bytes().enumerate().all(|(at, b)| job_id_byte(at, b))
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
    write_marker(
        &paths::job_dir(job_id)?,
        blut_types::trust::TENANT_MARKER,
        &tenant.to_string(),
    )
}

/// The file a job directory launched before the v2 custody record
/// recorded every argument its launch gave its stages in. No launch writes
/// it now (`custody-inputs.json` holds what a launch judged,
/// docs/EXPORT_BOUNDARY.md §5.2), and nothing reads it: a job without a v2
/// record is withheld (§12). Tests hold every launch to not writing it.
#[cfg(test)]
pub(crate) const LAUNCH_ARGS_FILE: &str = "launch-args.json";

/// Write `text` to the marker `name` of the job directory `dir`, atomically.
fn write_marker(dir: &std::path::Path, name: &str, text: &str) -> Result<()> {
    let path = dir.join(name);
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| TrainError::Io { path, source })
}

/// Write the owning tenant and a legacy custody word to the job directory
/// `dir`, as a launch did before the v2 custody record
/// (docs/EXPORT_BOUNDARY.md §12): the fixture of a pre-v2 job. A launch
/// records its custody with `custody::gate::JudgedLaunch::record` only.
#[cfg(test)]
pub(crate) fn write_markers_in(
    dir: &std::path::Path,
    tenant: &Tenant,
    custody: blut_types::trust::DataClass,
) -> Result<()> {
    write_marker(dir, blut_types::trust::TENANT_MARKER, &tenant.to_string())?;
    write_marker(dir, blut_types::trust::CUSTODY_MARKER, custody.marker())
}

/// Record `custody` in the existing job directory `dir` unless its custody
/// marker already records one at least as strict: a recorded custody is
/// only ever made stricter, never looser. The export boundary's judgement
/// of a job launched before the marker cutover that records none is what
/// the sidecars then read. Whether it wrote.
pub(crate) fn record_custody_at(
    dir: &std::path::Path,
    custody: blut_types::trust::DataClass,
) -> Result<bool> {
    use blut_types::trust::{CUSTODY_MARKER, DataClass};
    let path = dir.join(CUSTODY_MARKER);
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let recorded = DataClass::from_marker(&text);
            if recorded.stricter(custody) == recorded {
                return Ok(false);
            }
        }
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(TrainError::Io { path, source }),
    }
    write_marker(dir, CUSTODY_MARKER, custody.marker())?;
    Ok(true)
}

/// The custody the job directory `job_id` under `jobs_dir` records, read by
/// the sidecars' rule ([`blut_types::trust::JobCustody::of_markers`]).
/// `None` when there is no such directory; a name that could not be one
/// (a separator, a traversal) is Restricted. Reads only: creates nothing.
pub fn recorded_custody_in(
    jobs_dir: &std::path::Path,
    job_id: &str,
) -> Option<blut_types::trust::JobCustody> {
    use blut_types::trust::{CUSTODY_MARKER, DataClass, JobCustody, MarkerRead, TENANT_MARKER};
    if !crate::export::safe_job_component(job_id) {
        return Some(JobCustody {
            tenant: None,
            class: DataClass::Restricted,
        });
    }
    let dir = jobs_dir.join(job_id);
    if !dir.is_dir() {
        return None;
    }
    let read = |name: &str| std::fs::read_to_string(dir.join(name));
    let (tenant, custody) = (read(TENANT_MARKER), read(CUSTODY_MARKER));
    Some(JobCustody::of_markers(
        job_id,
        MarkerRead::of(&tenant),
        MarkerRead::of(&custody),
    ))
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
    /// The folder the job was launched from: what a relative path in its
    /// arguments names (the export boundary resolves them against it).
    /// Absent on jobs launched before it was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// The home folder of the launch, what `~/` in its arguments names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub home: Option<String>,
}

const PROVENANCE_FILE: &str = "provenance.json";

/// Record [`LaunchProvenance`] for a job that is starting. Written once: a
/// `plan resume` keeps the original launch's record.
pub(crate) fn write_provenance(job_id: &str, git_sha: Option<String>) -> Result<()> {
    let path = paths::job_dir(job_id)?.join(PROVENANCE_FILE);
    if path.exists() {
        return Ok(());
    }
    let absolute = |p: std::path::PathBuf| p.is_absolute().then_some(p);
    let record = LaunchProvenance {
        git_sha,
        blut_build: env!("BLUT_GIT_HASH").to_string(),
        code_identity: Some(crate::framework::code_identity::current().clone()),
        started_unix: jiff::Timestamp::now().as_second(),
        repo: crate::broker::history::launch_repo(),
        cwd: std::env::current_dir()
            .ok()
            .and_then(absolute)
            .map(|p| p.to_string_lossy().into_owned()),
        home: std::env::var_os("HOME")
            .map(std::path::PathBuf::from)
            .and_then(absolute)
            .map(|p| p.to_string_lossy().into_owned()),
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

/// Append `update` to the job's `status.jsonl`, stamped
/// `"data_class":"restricted"` while the job's custody is not Open
/// (docs/EXPORT_BOUNDARY.md §5.4).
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
    let mut line = serde_json::to_value(update)
        .map_err(|e| TrainError::other(format!("serialize status: {e}")))?;
    // G16: a line of a job that is not Open says so (§5.4).
    if let Some(dir) = path.parent()
        && crate::custody::record::lines_restricted(dir)
    {
        crate::framework::status::stamp_restricted(&mut line);
    }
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

/// A job's last step and loss, and its final loss: the numbers of a
/// [`JobSummary`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProgressNumbers {
    pub last_loss: Option<f32>,
    pub last_step: Option<u32>,
    pub final_loss: Option<f32>,
}

impl ProgressNumbers {
    /// The numbers `updates`, in order, leave: the last step's, and the
    /// final loss of the last `done`.
    fn of<'a>(updates: impl IntoIterator<Item = &'a StatusUpdate>) -> Self {
        let mut numbers = Self::default();
        for u in updates {
            match u {
                StatusUpdate::Step { step, loss, .. } => {
                    numbers.last_loss = Some(*loss);
                    numbers.last_step = Some(*step);
                }
                StatusUpdate::Done { final_loss: fl, .. } => numbers.final_loss = Some(*fl),
                _ => {}
            }
        }
        numbers
    }
}

/// [`JobSummary`]'s numbers of `job_id`, drawn only from the status lines an
/// export may draw from: a line marked restricted, or one forwarding a
/// trainer update marked so ([`blut_types::trust::line_marked_restricted`]),
/// counts for nothing, as the line itself leaves in no form (G2,
/// docs/EXPORT_BOUNDARY.md §8). A log that cannot be read, or an id that is
/// not one path component, gives no numbers, and no directory is made. The
/// local summary ([`list_jobs`]) still reads every line.
pub fn open_progress(job_id: &str) -> ProgressNumbers {
    let one_component =
        !job_id.is_empty() && job_id != "." && job_id != ".." && !job_id.contains(['/', '\\']);
    let lines = paths::jobs_dir()
        .ok()
        .filter(|_| one_component)
        .and_then(|jobs| read_status_lines_at(&jobs.join(job_id)).ok());
    let Some(lines) = lines else {
        return ProgressNumbers::default();
    };
    let updates: Vec<StatusUpdate> = lines
        .iter()
        .filter(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .is_ok_and(|value| !blut_types::trust::line_marked_restricted(&value))
        })
        .filter_map(|line| progress_from_line(line))
        .map(|progress| progress.update)
        .collect();
    ProgressNumbers::of(&updates)
}

fn summarize(id: &str) -> JobSummary {
    let pid = read_pid(id).unwrap_or(None);
    let on_disk_state = read_state(id).unwrap_or_else(|_| stateless_state(id, pid));
    let spec = read_spec(id).ok();
    let updates = read_status(id).unwrap_or_default();
    let ProgressNumbers {
        last_loss,
        last_step,
        final_loss,
    } = ProgressNumbers::of(&updates);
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
/// can type `blut cancel 20260510-1100` instead of pasting the
/// full id. A prefix must run through the minutes (`YYYYMMDD-HHMM`,
/// [`is_job_id_prefix`]): the launch judge reads no shorter one as naming a
/// job. Errors when zero or multiple matches.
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
    if !is_job_id_prefix(query) {
        return Err(TrainError::other(format!(
            "no job matches '{query}'; give the whole id, or its first {JOB_PREFIX_MIN} \
             characters or more (YYYYMMDD-HHMM...). Run `blut jobs` to list."
        )));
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
#[path = "jobs_tests_pol.rs"]
mod tests_pol;

#[cfg(test)]
mod tests;
