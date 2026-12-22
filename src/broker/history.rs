// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Duration history for queue estimates (#141, P141-history): one sample per
//! finished node, keyed by repository and workload.
//!
//! The status log is the only data path. [`ingest`] folds the `status.jsonl`
//! of every job that finished since the last ingest (through
//! `graph::fold_job`, with labels and needs from the job's `plan.json` and
//! the repository from its `provenance.json`) into [`DurationSample`]s, and
//! appends them to `<admission_state_dir>/history/durations.jsonl` under a
//! file lock (`history/durations.lock`). `history/watermark.json` records
//! how far the job directories have been scanned. Ingest only reads job
//! directories; it never writes or creates anything in them.
//!
//! A node gives a sample when it ended done, failed or cancelled and its
//! status lines carry write times (`at_ms`): elapsed runs from its host
//! admission (from its `stage_begin`, when the host queue did not admit
//! it) to its end, less the time it spent paused. A cache hit, a node that
//! never ran and a job written before status lines carried `at_ms` give
//! none. A sample is recorded once per job, node and end time, so ingesting
//! again, or a `plan resume` of the job, does not duplicate it.
//!
//! [`estimate_node`] ingests at most once per [`INGEST_INTERVAL`] per
//! process, then estimates from the last [`WINDOW`] done samples of the key.
//!
//! Per node (P8, docs/PARTICIPATION.md): a sample of a node that ran here
//! records this machine's identity (`broker::node_identity`) in `node`; a
//! node placed on a mesh peer records the peer's identity from the
//! `stage_placed` line (its advert names it); a node placed on another host
//! without one keeps only its `host`. A key with a node
//! ([`EstimateKey::with_node`]) estimates from that node's own samples, and
//! when it has too few, from every node's samples scaled by the calibrated
//! speeds in [`SPEEDS_FILE`] (`blut node calibrate`). Samples written before
//! node identities are read as before: one with no host, or with this
//! machine's host name, is this node's; one with another host is that
//! host's. A key without a node estimates exactly as before.
//!
//! Per profile (P5, P8): a sample records the participation profile in
//! force on its node when the node was admitted (`profile`): the local
//! ledger names it on `stage_admitted`, a host reached over SSH on the
//! `stage_admitted` it sends back, and a mesh placement on `stage_placed`
//! (the peer's own advert). A sample with none, including every line written
//! before profiles were recorded, has [`UNKNOWN_PROFILE`]; the first ingest
//! after the upgrade writes it into those lines (`migrate_profiles`). A
//! key with a node and a profile ([`EstimateKey::with_profile`]) estimates
//! from the node's runs under that profile, else under `unknown`, else under
//! every profile, else from every node as above ([`estimate_detail`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use blut_types::admission::QueueClass;
use blut_types::history::{
    DEFAULT_MIN_SAMPLES, DurationSample, EstimateBasis, NodeSpeed, SampleOutcome, UNKNOWN_PROFILE,
};
use blut_types::queue::Estimate;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Result, TrainError};
use crate::framework::graph::{NodeStatus, PlanGraph};
use crate::jobs::JobState;

/// Directory under `paths::admission_state_dir()` holding the history.
pub const HISTORY_DIR: &str = "history";
/// The samples, one JSON [`DurationSample`] per line.
pub const DURATIONS_FILE: &str = "durations.jsonl";
/// How far [`ingest`] has scanned the job directories.
pub const WATERMARK_FILE: &str = "watermark.json";
/// Calibrated node speeds ([`NodeSpeed`] by node identity).
pub const SPEEDS_FILE: &str = "speeds.json";
const SPEEDS_SCHEMA: &str = "blut.node-speeds/v1";
/// The lock every writer of the history takes.
const LOCK_FILE: &str = "durations.lock";
/// Which mesh peer each node identity is bound to ([`bind_node_peer`]).
pub const NODE_PEERS_FILE: &str = "node_peers.json";
/// Done samples an estimate uses: the most recent ones of its key.
pub const WINDOW: usize = 50;
/// [`estimate_node`] ingests at most this often per process.
pub const INGEST_INTERVAL: Duration = Duration::from_secs(30);
/// Above this size, an ingest compacts `durations.jsonl`.
pub const COMPACT_ABOVE_BYTES: u64 = 16 * 1024 * 1024;
/// What compaction keeps: the most recent samples of each key.
pub const COMPACT_KEEP_PER_KEY: usize = 200;
/// A job whose state changed this long before the last scan is looked at
/// again, so one that finished while that scan ran is not missed.
const RESCAN_OVERLAP_MS: u64 = 60_000;
const WATERMARK_SCHEMA: &str = "blut.history-watermark/v1";
/// The job's launch record (`cli::launch_options::LAUNCH_FILE`).
const LAUNCH_FILE: &str = "launch.json";
/// The longest participation profile name a run is filed under.
const MAX_PROFILE_LEN: usize = 64;

/// `profile` when a run may be filed under it: a profile name as
/// `[presence.profiles]` names are (lowercase letters, digits, `-` and `_`),
/// at most 64 bytes. Another machine names the profile its run was admitted
/// or placed under (an SSH host's forwarded `stage_admitted`, a mesh peer's
/// advert), so this is checked where that text enters: anything else is
/// dropped there and the run is filed under [`UNKNOWN_PROFILE`]. What passes
/// is plain ASCII and needs no escaping where it is shown.
pub(crate) fn accepted_profile(profile: &str) -> Option<&str> {
    (profile.len() <= MAX_PROFILE_LEN
        && crate::config::broker::presence::valid_profile_name(profile))
    .then_some(profile)
}

/// What a duration estimate is keyed on.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EstimateKey {
    /// The repository the work came from, when known.
    pub repo: Option<String>,
    /// The workload: the node's label, else its stage name.
    pub workload: String,
    /// The node (machine identity, or the host name of an old sample) the
    /// estimate is for; `None` estimates over every node's samples.
    pub node: Option<String>,
    /// The participation profile the estimate is for, with a node: that
    /// node's runs under it count first. `None` counts every profile.
    pub profile: Option<String>,
}

impl EstimateKey {
    /// A key for `workload` in `repo`, on any node.
    pub fn new(repo: Option<String>, workload: impl Into<String>) -> Self {
        Self {
            repo,
            workload: workload.into(),
            node: None,
            profile: None,
        }
    }

    /// The same key on `node` only.
    pub fn with_node(mut self, node: impl Into<String>) -> Self {
        self.node = Some(node.into());
        self
    }

    /// The same key under participation profile `profile` (with a node; a
    /// key without one ignores it).
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }
}

/// What a per-node estimate needs besides the samples: who this machine is
/// (to place samples from before node identities) and the calibrated
/// speeds.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NodeContext {
    /// This machine's node identity.
    pub local_id: Option<String>,
    /// This machine's host name.
    pub local_host: Option<String>,
    /// Calibrated relative speed by node identity.
    pub speeds: BTreeMap<String, f64>,
}

impl NodeContext {
    /// No local node and no speeds.
    pub fn new() -> Self {
        Self::default()
    }

    /// This machine is `id`, named `host`.
    pub fn with_local(mut self, id: impl Into<String>, host: impl Into<String>) -> Self {
        self.local_id = Some(id.into());
        self.local_host = Some(host.into());
        self
    }

    /// `node` runs the calibration workload at `speed`.
    pub fn with_speed(mut self, node: impl Into<String>, speed: f64) -> Self {
        self.speeds.insert(node.into(), speed);
        self
    }

    /// This machine's identity and host name, and the speeds on record.
    pub fn read() -> Self {
        let speeds = read_speeds()
            .unwrap_or_else(|e| {
                tracing::warn!("node speeds unreadable: {e}");
                BTreeMap::new()
            })
            .into_iter()
            .map(|(node, speed)| (node, speed.speed))
            .collect();
        Self {
            local_id: super::node_identity::local_id(),
            local_host: Some(crate::host_identity::hostname()),
            speeds,
        }
    }

    /// The node a sample ran on: its `node`, else (a sample from before
    /// node identities) this machine when it has no host or this
    /// machine's host name, else its host.
    pub fn origin<'a>(&'a self, sample: &'a DurationSample) -> Option<&'a str> {
        if let Some(node) = &sample.node {
            return Some(node);
        }
        match &sample.host {
            Some(host) if self.local_host.as_ref() != Some(host) => Some(host),
            _ => self.local_id.as_deref(),
        }
    }

    /// A usable speed of `node`: known, finite and positive.
    fn speed(&self, node: Option<&str>) -> Option<f64> {
        self.speeds
            .get(node?)
            .copied()
            .filter(|s| s.is_finite() && *s > 0.0)
    }
}

/// An estimate and where it came from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct DetailedEstimate {
    /// The estimate.
    pub estimate: Estimate,
    /// Where it came from; `None` for a key without a node.
    pub basis: Option<EstimateBasis>,
}

/// `<admission_state_dir>/history`, created when missing.
pub fn history_dir() -> Result<PathBuf> {
    let dir = crate::paths::admission_state_dir()?.join(HISTORY_DIR);
    std::fs::create_dir_all(&dir).map_err(|source| TrainError::Io {
        path: dir.clone(),
        source,
    })?;
    Ok(dir)
}

/// `<admission_state_dir>/history/durations.jsonl`.
pub fn durations_path() -> Result<PathBuf> {
    Ok(history_dir()?.join(DURATIONS_FILE))
}

/// Fold every job in `jobs_dir` that finished since the last ingest into
/// duration samples and append them to the history. Returns how many
/// samples were added. A job whose files cannot be read is skipped with a
/// warning.
pub fn ingest(jobs_dir: &Path) -> Result<usize> {
    ingest_into(jobs_dir, &history_dir()?)
}

/// Drop the history and ingest every finished job in `jobs_dir` again.
/// Samples of jobs whose directories are gone are lost.
pub fn rebuild(jobs_dir: &Path) -> Result<usize> {
    let dir = history_dir()?;
    let _lock = lock(&dir)?;
    for name in [DURATIONS_FILE, WATERMARK_FILE] {
        let path = dir.join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(source) => return Err(TrainError::Io { path, source }),
        }
    }
    ingest_locked(jobs_dir, &dir, Watermark::default())
}

/// Every sample on record, in file order. A line that does not parse (a
/// write cut short, a newer format) is skipped.
pub fn read_samples() -> Result<Vec<DurationSample>> {
    read_samples_at(&durations_path()?)
}

/// The duration estimate for one node.
///
/// It first ingests the jobs directory, at most once per [`INGEST_INTERVAL`]
/// per process, then uses the last [`WINDOW`] done samples of `key`. When
/// the key names a repository with no done samples of the workload, it uses
/// the workload's samples recorded without a repository. Fewer than
/// [`DEFAULT_MIN_SAMPLES`] samples give [`Estimate::NoHistory`].
///
/// A key with a node also reads this machine's identity and the speeds on
/// record ([`NodeContext::read`]); see [`estimate_detail`].
pub fn estimate_node(key: &EstimateKey) -> Estimate {
    estimate_node_detail(key).estimate
}

/// [`estimate_node`] with where the estimate came from.
pub fn estimate_node_detail(key: &EstimateKey) -> DetailedEstimate {
    let ctx = if key.node.is_some() {
        NodeContext::read()
    } else {
        NodeContext::new()
    };
    estimate_node_detail_with(key, &ctx)
}

/// [`estimate_node_detail`] with this machine and the speeds in `ctx`
/// instead of reading them.
pub fn estimate_node_detail_with(key: &EstimateKey, ctx: &NodeContext) -> DetailedEstimate {
    lazy_ingest();
    match cached_samples() {
        Ok(samples) => estimate_detail(&samples, key, ctx),
        Err(e) => {
            tracing::warn!("duration history unreadable: {e}");
            DetailedEstimate {
                estimate: Estimate::no_history(0, DEFAULT_MIN_SAMPLES),
                basis: None,
            }
        }
    }
}

/// [`estimate_node`] over `samples` instead of the history on disk, with no
/// ingest and no local node or speeds ([`NodeContext::new`]).
pub fn estimate_from(samples: &[DurationSample], key: &EstimateKey) -> Estimate {
    estimate_detail(samples, key, &NodeContext::new()).estimate
}

/// The estimate of `key` over `samples`.
///
/// Without a node, every sample of the key counts (the repository falling
/// back to samples recorded without one). With a node, its own samples
/// ([`NodeContext::origin`]) count first ([`EstimateBasis::Node`]). With a
/// profile as well, the node's own samples count in three steps, each taken
/// only when the one before has too few: those under the profile
/// ([`EstimateBasis::Node`]), those under [`UNKNOWN_PROFILE`]
/// ([`EstimateBasis::UnknownProfile`]: from before profiles were recorded)
/// and those under every profile ([`EstimateBasis::AnyProfile`]). When the
/// node's own are too few, every node's samples count, each scaled by its
/// node's speed over this node's when both are calibrated
/// ([`EstimateBasis::Calibrated`] if any was), else as recorded
/// ([`EstimateBasis::AllNodes`]). Profiles are not matched across nodes:
/// each node names its own (P4), so `present` on one is not `present` on
/// another.
pub fn estimate_detail(
    samples: &[DurationSample],
    key: &EstimateKey,
    ctx: &NodeContext,
) -> DetailedEstimate {
    let Some(node) = key.node.as_deref() else {
        return DetailedEstimate {
            estimate: any_node_estimate(samples, key),
            basis: None,
        };
    };
    let own = |s: &DurationSample| ctx.origin(s) == Some(node);
    let mut steps: Vec<(Option<&str>, EstimateBasis)> = Vec::new();
    match key.profile.as_deref() {
        None => steps.push((None, EstimateBasis::Node)),
        Some(profile) => {
            steps.push((Some(profile), EstimateBasis::Node));
            if profile != UNKNOWN_PROFILE {
                steps.push((Some(UNKNOWN_PROFILE), EstimateBasis::UnknownProfile));
            }
            steps.push((None, EstimateBasis::AnyProfile));
        }
    }
    for (profile, basis) in steps {
        let estimate = estimate_where(samples, key, |s| {
            own(s) && profile.is_none_or(|p| s.profile == p)
        });
        if matches!(estimate, Estimate::Known { .. }) {
            return DetailedEstimate {
                estimate,
                basis: Some(basis),
            };
        }
    }
    let target = ctx.speed(Some(node));
    let mut scaled_any = false;
    let pooled: Vec<DurationSample> = samples
        .iter()
        .map(|s| {
            let origin = ctx.origin(s);
            let mut s = s.clone();
            if origin != Some(node)
                && let (Some(to), Some(from)) = (target, ctx.speed(origin))
            {
                scaled_any = true;
                s.elapsed_ms = scale_ms(s.elapsed_ms, from / to);
            }
            s
        })
        .collect();
    DetailedEstimate {
        estimate: any_node_estimate(&pooled, key),
        basis: Some(if scaled_any {
            EstimateBasis::Calibrated
        } else {
            EstimateBasis::AllNodes
        }),
    }
}

/// `ms` times `factor`, rounded, saturating.
fn scale_ms(ms: u64, factor: f64) -> u64 {
    let scaled = (ms as f64 * factor).round();
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else if scaled > 0.0 {
        scaled as u64
    } else {
        0
    }
}

/// The estimate of `key`'s repository and workload over `samples`, any
/// node.
fn any_node_estimate(samples: &[DurationSample], key: &EstimateKey) -> Estimate {
    estimate_where(samples, key, |_| true)
}

/// The estimate of `key`'s repository and workload over the samples that
/// `keep` accepts, the repository falling back to samples recorded without
/// one.
fn estimate_where(
    samples: &[DurationSample],
    key: &EstimateKey,
    keep: impl Fn(&DurationSample) -> bool,
) -> Estimate {
    let done = key_done(samples, key.repo.as_deref(), &key.workload, &keep);
    if done.is_empty() && key.repo.is_some() {
        return window_estimate(key_done(samples, None, &key.workload, &keep));
    }
    window_estimate(done)
}

/// The estimate from exactly the samples of `(repo, workload)`, with no
/// fallback to samples recorded without a repository.
pub(crate) fn key_estimate(
    samples: &[DurationSample],
    repo: Option<&str>,
    workload: &str,
) -> Estimate {
    window_estimate(key_done(samples, repo, workload, &|_| true))
}

fn key_done<'a>(
    samples: &'a [DurationSample],
    repo: Option<&str>,
    workload: &str,
    keep: &dyn Fn(&DurationSample) -> bool,
) -> Vec<&'a DurationSample> {
    samples
        .iter()
        .filter(|s| {
            s.outcome == SampleOutcome::Done
                && s.workload == workload
                && s.repo.as_deref() == repo
                && keep(s)
        })
        .collect()
}

/// Median and 80th percentile (nearest rank) of the last [`WINDOW`]
/// samples by end time.
fn window_estimate(mut done: Vec<&DurationSample>) -> Estimate {
    done.sort_by(|a, b| {
        (a.finished_unix_ms, &a.job_id, a.node_idx).cmp(&(
            b.finished_unix_ms,
            &b.job_id,
            b.node_idx,
        ))
    });
    let window = &done[done.len().saturating_sub(WINDOW)..];
    let n = u32::try_from(window.len()).unwrap_or(u32::MAX);
    if n < DEFAULT_MIN_SAMPLES {
        return Estimate::no_history(n, DEFAULT_MIN_SAMPLES);
    }
    let mut ms: Vec<u64> = window.iter().map(|s| s.elapsed_ms).collect();
    ms.sort_unstable();
    Estimate::known(n, nearest_rank(&ms, 50), nearest_rank(&ms, 80), None)
}

/// The `pct` percentile of non-empty ascending `sorted` by nearest rank:
/// the smallest value with at least `pct`% of the values at or below it.
fn nearest_rank(sorted: &[u64], pct: usize) -> u64 {
    let rank = (pct * sorted.len()).div_ceil(100).max(1);
    sorted[rank.min(sorted.len()) - 1]
}

// ── calibrated speeds ───────────────────────────────────────────────────

/// `history/speeds.json`.
#[derive(Debug, Default, Serialize, Deserialize)]
struct SpeedsFile {
    #[serde(default)]
    schema: String,
    #[serde(default)]
    nodes: BTreeMap<String, NodeSpeed>,
}

/// The calibrated speeds on record, by node identity. A missing file has
/// none. A read creates nothing: a missing history directory reads as empty.
pub fn read_speeds() -> Result<BTreeMap<String, NodeSpeed>> {
    read_speeds_in(&crate::paths::locate_admission_state_dir()?.join(HISTORY_DIR))
}

/// [`read_speeds`] without creating the history directory: a missing one
/// reads as no speeds (`blut doctor`).
pub fn read_speeds_if_any() -> Result<BTreeMap<String, NodeSpeed>> {
    read_speeds_in(&crate::paths::locate_admission_state_dir()?.join(HISTORY_DIR))
}

/// Record `speed`, replacing the node's earlier one.
pub fn record_speed(speed: NodeSpeed) -> Result<()> {
    record_speed_in(&history_dir()?, speed)
}

fn read_speeds_in(dir: &Path) -> Result<BTreeMap<String, NodeSpeed>> {
    let path = dir.join(SPEEDS_FILE);
    let body = match std::fs::read(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let file: SpeedsFile = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("{}: {e}", path.display())))?;
    Ok(file.nodes)
}

fn record_speed_in(dir: &Path, speed: NodeSpeed) -> Result<()> {
    let _lock = lock(dir)?;
    let mut nodes = read_speeds_in(dir).unwrap_or_else(|e| {
        tracing::warn!("{e}; starting the speeds over");
        BTreeMap::new()
    });
    nodes.insert(speed.node.clone(), speed);
    let file = SpeedsFile {
        schema: SPEEDS_SCHEMA.to_string(),
        nodes,
    };
    let body = serde_json::to_vec_pretty(&file)
        .map_err(|e| TrainError::other(format!("serialize {SPEEDS_FILE}: {e}")))?;
    write_atomic(&dir.join(SPEEDS_FILE), &body)
}

// ── ingest ──────────────────────────────────────────────────────────────

fn ingest_into(jobs_dir: &Path, dir: &Path) -> Result<usize> {
    // Cheap check first: no lock and no history read when nothing finished
    // and nothing is left to migrate.
    let watermark = Watermark::read(dir);
    if !watermark.needs_migration(dir) && scan(jobs_dir, &watermark)?.is_empty() {
        return Ok(0);
    }
    let _lock = lock(dir)?;
    ingest_locked(jobs_dir, dir, Watermark::read(dir))
}

fn lock(dir: &Path) -> Result<crate::fslock::Guard> {
    let path = dir.join(LOCK_FILE);
    crate::fslock::lock_path(&path).map_err(|source| TrainError::Io { path, source })
}

/// The ingest proper; the caller holds the history lock. History from
/// before profiles were recorded is migrated first ([`migrate_profiles`]).
fn ingest_locked(jobs_dir: &Path, dir: &Path, mut watermark: Watermark) -> Result<usize> {
    let started = now_unix_ms();
    let path = dir.join(DURATIONS_FILE);
    let migrating = watermark.needs_migration(dir);
    if migrating {
        let migrated = migrate_profiles(&path)?;
        if migrated > 0 {
            tracing::info!(
                "duration history: {migrated} sample(s) from before profiles were recorded \
                 now have the `{UNKNOWN_PROFILE}` profile"
            );
        }
    }
    watermark.profiles_migrated = true;
    let jobs = scan(jobs_dir, &watermark)?;
    if jobs.is_empty() {
        if migrating {
            watermark.schema = WATERMARK_SCHEMA.to_string();
            watermark.write(dir)?;
        }
        return Ok(0);
    }
    let ids: BTreeSet<&str> = jobs.iter().map(|job| job.id.as_str()).collect();
    let mut recorded = recorded_keys(&path, &ids)?;
    let local_node = super::node_identity::local_id();
    let mut fresh = Vec::new();
    for job in &jobs {
        match job_samples(&job.dir, &job.id, local_node.as_deref()) {
            Ok(samples) => fresh.extend(
                samples
                    .into_iter()
                    .filter(|sample| recorded.insert(SampleKey::of(sample))),
            ),
            Err(e) => tracing::warn!("duration history: skipping job {}: {e}", job.id),
        }
    }
    append(&path, &fresh)?;
    watermark.advance(started, &jobs);
    watermark.write(dir)?;
    compact_if_above(&path, COMPACT_ABOVE_BYTES, COMPACT_KEEP_PER_KEY)?;
    Ok(fresh.len())
}

/// A finished job not yet ingested at its current state.
struct FinishedJob {
    id: String,
    dir: PathBuf,
    /// Modification time (unix ms) of the job's `state` file.
    state_ms: u64,
}

/// Jobs whose `state` is done, failed or cancelled and changed after the
/// watermark, oldest first.
fn scan(jobs_dir: &Path, watermark: &Watermark) -> Result<Vec<FinishedJob>> {
    let entries = match std::fs::read_dir(jobs_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(TrainError::Io {
                path: jobs_dir.to_path_buf(),
                source,
            });
        }
    };
    let floor = watermark.floor();
    let mut jobs = Vec::new();
    for entry in entries.flatten() {
        let Ok(id) = entry.file_name().into_string() else {
            continue;
        };
        let dir = entry.path();
        let state = dir.join("state");
        let Ok(label) = std::fs::read_to_string(&state) else {
            continue;
        };
        if !matches!(
            JobState::parse_label(&label),
            Some(JobState::Done | JobState::Failed | JobState::Cancelled)
        ) {
            continue;
        }
        let Some(state_ms) = modified_unix_ms(&state) else {
            continue;
        };
        if floor.is_some_and(|floor| state_ms <= floor)
            || watermark.seen.get(&id) == Some(&state_ms)
        {
            continue;
        }
        jobs.push(FinishedJob { id, dir, state_ms });
    }
    jobs.sort_by(|a, b| (a.state_ms, &a.id).cmp(&(b.state_ms, &b.id)));
    Ok(jobs)
}

fn modified_unix_ms(path: &Path) -> Option<u64> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    let since = modified.duration_since(SystemTime::UNIX_EPOCH).ok()?;
    u64::try_from(since.as_millis()).ok()
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// `history/watermark.json`.
#[derive(Debug, Default, Serialize, Deserialize)]
struct Watermark {
    #[serde(default)]
    schema: String,
    /// When the last ingest that found work began its scan (unix ms).
    #[serde(default)]
    scanned_to_unix_ms: u64,
    /// Jobs ingested whose state changed after [`Watermark::floor`], by the
    /// modification time (unix ms) of their `state` file.
    #[serde(default)]
    seen: BTreeMap<String, u64>,
    /// Whether the history's lines from before profiles were recorded have
    /// been given the `unknown` profile ([`migrate_profiles`]).
    #[serde(default)]
    profiles_migrated: bool,
}

impl Watermark {
    /// A missing watermark starts from nothing. So does a corrupt one: every
    /// job is looked at again, and the per-sample check keeps the history
    /// free of duplicates.
    fn read(dir: &Path) -> Self {
        let path = dir.join(WATERMARK_FILE);
        let Ok(body) = std::fs::read(&path) else {
            return Self::default();
        };
        serde_json::from_slice(&body).unwrap_or_else(|e| {
            tracing::warn!("{}: {e}; rescanning every job", path.display());
            Self::default()
        })
    }

    /// Whether the history in `dir` may still hold lines from before
    /// profiles were recorded. A missing history has none.
    fn needs_migration(&self, dir: &Path) -> bool {
        !self.profiles_migrated && dir.join(DURATIONS_FILE).exists()
    }

    /// Jobs whose state last changed at or before this are done with.
    fn floor(&self) -> Option<u64> {
        (self.scanned_to_unix_ms > 0)
            .then(|| self.scanned_to_unix_ms.saturating_sub(RESCAN_OVERLAP_MS))
    }

    fn advance(&mut self, scan_started_ms: u64, jobs: &[FinishedJob]) {
        self.schema = WATERMARK_SCHEMA.to_string();
        self.scanned_to_unix_ms = self.scanned_to_unix_ms.max(scan_started_ms);
        for job in jobs {
            self.seen.insert(job.id.clone(), job.state_ms);
        }
        if let Some(floor) = self.floor() {
            self.seen.retain(|_, state_ms| *state_ms > floor);
        }
    }

    fn write(&self, dir: &Path) -> Result<()> {
        let body = serde_json::to_vec_pretty(self)
            .map_err(|e| TrainError::other(format!("serialize {WATERMARK_FILE}: {e}")))?;
        write_atomic(&dir.join(WATERMARK_FILE), &body)
    }
}

fn write_atomic(path: &Path, body: &[u8]) -> Result<()> {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    let tmp = path.with_file_name(name);
    std::fs::write(&tmp, body).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, path).map_err(|source| TrainError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Give every line of the history at `path` written before profiles were
/// recorded (a sample with no `profile`) the [`UNKNOWN_PROFILE`] profile,
/// replacing the file atomically. Lines that name a profile, and lines that
/// do not parse as a sample, are kept as they are. Returns how many lines
/// changed; with none, the file is not rewritten. A missing file has none.
/// The caller holds the lock.
pub(crate) fn migrate_profiles(path: &Path) -> Result<usize> {
    let mut body = Vec::new();
    let mut migrated = 0usize;
    for_each_line(path, |line| {
        let old = serde_json::from_slice::<Value>(line)
            .ok()
            .filter(|v| v.is_object() && v.get("profile").is_none())
            .and_then(|_| serde_json::from_slice::<DurationSample>(line).ok())
            .and_then(|sample| serde_json::to_vec(&sample).ok());
        match old {
            Some(rewritten) => {
                migrated += 1;
                body.extend_from_slice(&rewritten);
            }
            None => body.extend_from_slice(line),
        }
        body.push(b'\n');
    })?;
    if migrated > 0 {
        write_atomic(path, &body)?;
    }
    Ok(migrated)
}

/// Bind node identity `node` to the authenticated mesh peer `peer` (its
/// full peer id), or check the binding: `true` when `node` is now bound to
/// `peer`, `false` when another peer holds it. The first peer that runs a
/// stage under a node identity keeps it, so a second peer naming the same
/// identity cannot write samples under it (PT-EST). Bindings live in
/// [`NODE_PEERS_FILE`] beside the samples, under the history lock.
///
/// Only a peer this machine's registry trusts at `ADVERT_TRUST` or more
/// (`trusted_now`) creates a binding; an untrusted peer gets `false` and no
/// binding, so it cannot squat an honest node's identity. A binding is
/// dropped with its peer ([`unbind_peer`]: `blut p2p peers remove`, or
/// lowering its trust below `registered`), after which another trusted
/// peer, such as the same machine under a rotated key, can take the node.
///
/// `trusted_now` answers from the peer registry on disk and is asked while
/// the history lock is held, after any earlier binding change: a process
/// that loaded the registry before the peer was lowered or removed (whose
/// `unbind_peer` ran under the same lock) cannot bind it again.
pub fn bind_node_peer(node: &str, peer: &str, trusted_now: &dyn Fn() -> bool) -> Result<bool> {
    bind_node_peer_in(&history_dir()?, node, peer, trusted_now)
}

/// Drop every node binding held by `peer` (full peer id); how many.
pub fn unbind_peer(peer: &str) -> Result<usize> {
    unbind_peer_in(&history_dir()?, peer)
}

fn read_bindings(path: &Path) -> Result<BTreeMap<String, String>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|e| TrainError::other(format!("{}: {e}", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(source) => Err(TrainError::Io {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn write_bindings(path: &Path, bindings: &BTreeMap<String, String>) -> Result<()> {
    let body = serde_json::to_vec_pretty(bindings)
        .map_err(|e| TrainError::other(format!("serialize {NODE_PEERS_FILE}: {e}")))?;
    write_atomic(path, &body)
}

/// Every node identity bound to a mesh peer, with the peer holding it
/// ([`bind_node_peer`]).
pub fn read_node_bindings() -> Result<BTreeMap<String, String>> {
    read_node_bindings_in(&history_dir()?)
}

/// Move every node binding held by a peer in `from` to `to`, after a key
/// rotation (PARTICIPATION.md P11): the node's samples stay with the node
/// under its new key. `false`, and nothing changes, when `node` (if not
/// empty) is held by a peer that is neither in `from` nor `to`. Under the
/// history lock.
pub fn transfer_node_bindings(node: &str, from: &[String], to: &str) -> Result<bool> {
    transfer_node_bindings_in(&history_dir()?, node, from, to)
}

pub(crate) fn read_node_bindings_in(dir: &Path) -> Result<BTreeMap<String, String>> {
    let _lock = lock(dir)?;
    read_bindings(&dir.join(NODE_PEERS_FILE))
}

pub(crate) fn transfer_node_bindings_in(
    dir: &Path,
    node: &str,
    from: &[String],
    to: &str,
) -> Result<bool> {
    let _lock = lock(dir)?;
    let path = dir.join(NODE_PEERS_FILE);
    let mut bindings = read_bindings(&path)?;
    if let Some(holder) = bindings.get(node)
        && holder != to
        && !from.contains(holder)
    {
        return Ok(false);
    }
    let mut moved = 0usize;
    for holder in bindings.values_mut() {
        if from.contains(holder) {
            *holder = to.to_string();
            moved += 1;
        }
    }
    if moved > 0 {
        write_bindings(&path, &bindings)?;
    }
    Ok(true)
}

pub(crate) fn unbind_peer_in(dir: &Path, peer: &str) -> Result<usize> {
    let _lock = lock(dir)?;
    let path = dir.join(NODE_PEERS_FILE);
    let mut bindings = read_bindings(&path)?;
    let before = bindings.len();
    bindings.retain(|_, holder| holder != peer);
    let dropped = before - bindings.len();
    if dropped > 0 {
        write_bindings(&path, &bindings)?;
    }
    Ok(dropped)
}

pub(crate) fn bind_node_peer_in(
    dir: &Path,
    node: &str,
    peer: &str,
    trusted_now: &dyn Fn() -> bool,
) -> Result<bool> {
    let _lock = lock(dir)?;
    if !trusted_now() {
        return Ok(false);
    }
    let path = dir.join(NODE_PEERS_FILE);
    let mut bindings = read_bindings(&path)?;
    if let Some(holder) = bindings.get(node) {
        return Ok(holder == peer);
    }
    bindings.insert(node.to_string(), peer.to_string());
    write_bindings(&path, &bindings)?;
    Ok(true)
}

/// What makes a sample unique: a node of a job ends once per attempt.
#[derive(Debug, PartialEq, Eq, Hash, Deserialize)]
struct SampleKey {
    job_id: String,
    node_idx: u32,
    finished_unix_ms: u64,
}

impl SampleKey {
    fn of(sample: &DurationSample) -> Self {
        Self {
            job_id: sample.job_id.clone(),
            node_idx: sample.node_idx,
            finished_unix_ms: sample.finished_unix_ms,
        }
    }
}

/// The keys already recorded for the jobs in `ids`.
fn recorded_keys(path: &Path, ids: &BTreeSet<&str>) -> Result<HashSet<SampleKey>> {
    let mut keys = HashSet::new();
    for_each_line(path, |line| {
        if let Ok(key) = serde_json::from_slice::<SampleKey>(line)
            && ids.contains(key.job_id.as_str())
        {
            keys.insert(key);
        }
    })?;
    Ok(keys)
}

/// Call `f` with each non-empty line of `path` (without its newline). A
/// missing file has no lines.
fn for_each_line(path: &Path, mut f: impl FnMut(&[u8])) -> Result<()> {
    let io = |source| TrainError::Io {
        path: path.to_path_buf(),
        source,
    };
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(source) => return Err(io(source)),
    };
    let mut reader = std::io::BufReader::new(file);
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line).map_err(io)? == 0 {
            return Ok(());
        }
        let trimmed = line.trim_ascii();
        if !trimmed.is_empty() {
            f(trimmed);
        }
    }
}

/// The samples in `path`, in file order, skipping lines that do not parse.
pub(crate) fn read_samples_at(path: &Path) -> Result<Vec<DurationSample>> {
    let mut samples = Vec::new();
    let mut malformed = 0usize;
    for_each_line(path, |line| match serde_json::from_slice(line) {
        Ok(sample) => samples.push(sample),
        Err(_) => malformed += 1,
    })?;
    if malformed > 0 {
        tracing::debug!(
            "{}: skipped {malformed} line(s) that do not parse",
            path.display()
        );
    }
    Ok(samples)
}

/// Append `samples` in one write. A writer that died mid-line left an
/// unterminated tail; the new lines start on a line of their own, so that
/// tail stays one unreadable line instead of spoiling the first new one.
fn append(path: &Path, samples: &[DurationSample]) -> Result<()> {
    if samples.is_empty() {
        return Ok(());
    }
    let io = |source| TrainError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut body = to_lines(samples)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(path)
        .map_err(io)?;
    if file.metadata().map_err(io)?.len() > 0 {
        let mut last = [0u8; 1];
        file.seek(std::io::SeekFrom::End(-1)).map_err(io)?;
        file.read_exact(&mut last).map_err(io)?;
        if last[0] != b'\n' {
            body.insert(0, b'\n');
        }
    }
    file.write_all(&body).map_err(io)
}

/// One JSON line per sample.
fn to_lines(samples: &[DurationSample]) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    for sample in samples {
        serde_json::to_writer(&mut body, sample)
            .map_err(|e| TrainError::other(format!("serialize a duration sample: {e}")))?;
        body.push(b'\n');
    }
    Ok(body)
}

/// When `path` is larger than `above` bytes, keep only the `per_key` most
/// recent samples (by end time) of each repository, workload, node and
/// profile, in file order, and replace the file atomically. The caller holds
/// the lock.
fn compact_if_above(path: &Path, above: u64, per_key: usize) -> Result<bool> {
    let len = match std::fs::metadata(path) {
        Ok(meta) => meta.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(source) => {
            return Err(TrainError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    if len <= above {
        return Ok(false);
    }
    let kept = compact(read_samples_at(path)?, per_key);
    write_atomic(path, &to_lines(&kept)?)?;
    Ok(true)
}

/// A sample's key: repository, workload, node and profile.
type KeyRef<'a> = (Option<&'a str>, &'a str, Option<&'a str>, &'a str);

fn compact(samples: Vec<DurationSample>, per_key: usize) -> Vec<DurationSample> {
    let mut by_key: HashMap<KeyRef<'_>, Vec<(u64, usize)>> = HashMap::new();
    for (i, sample) in samples.iter().enumerate() {
        by_key
            .entry((
                sample.repo.as_deref(),
                sample.workload.as_str(),
                sample.node.as_deref(),
                sample.profile.as_str(),
            ))
            .or_default()
            .push((sample.finished_unix_ms, i));
    }
    let mut keep = vec![false; samples.len()];
    for ends in by_key.values_mut() {
        ends.sort_unstable();
        for &(_, i) in ends.iter().rev().take(per_key) {
            keep[i] = true;
        }
    }
    samples
        .into_iter()
        .zip(keep)
        .filter_map(|(sample, keep)| keep.then_some(sample))
        .collect()
}

// ── one job ─────────────────────────────────────────────────────────────

/// The samples of one finished job. A job without `plan.json` gives none.
/// A node that ran here (not placed on another host) records `local_node`;
/// every node records the profile its last attempt was admitted or placed
/// under, when a status line names one.
fn job_samples(
    job_dir: &Path,
    job_id: &str,
    local_node: Option<&str>,
) -> Result<Vec<DurationSample>> {
    let Some(plan) = PlanGraph::read_from(job_dir) else {
        return Ok(Vec::new());
    };
    let lines = crate::jobs::read_status_lines_at(job_dir)?;
    let observed = crate::framework::graph::fold_job(&plan, &lines);
    let extras = fold_extras(&lines, plan.nodes.len());
    let repo = match crate::jobs::read_provenance_at(job_dir) {
        Ok(provenance) => provenance.and_then(|p| p.repo),
        Err(e) => {
            tracing::warn!("duration history: job {job_id}: {e}; no repository");
            None
        }
    };
    let launch = LaunchFacts::read(job_dir);
    let mut samples = Vec::new();
    for node in &plan.nodes {
        let (Some(seen), Some(extra), Ok(node_idx)) = (
            observed.get(node.idx),
            extras.get(node.idx),
            u32::try_from(node.idx),
        ) else {
            continue;
        };
        let outcome = match seen.status {
            Some(NodeStatus::Done) => SampleOutcome::Done,
            Some(NodeStatus::Failed) => SampleOutcome::Failed,
            Some(NodeStatus::Killed) => SampleOutcome::Cancelled,
            _ => continue,
        };
        let Some(end) = seen.end_at_ms else {
            continue;
        };
        // `stage_begin` precedes host admission, so the run starts at the
        // admission when there is one. A stale admission from an earlier
        // attempt precedes the new attempt's begin, hence the max.
        let start = match (seen.begin_at_ms, seen.admit_at_ms) {
            (Some(begin), Some(admit)) => begin.max(admit),
            (Some(at), None) | (None, Some(at)) => at,
            (None, None) => continue,
        };
        let elapsed = end.saturating_sub(start).saturating_sub(extra.paused_ms);
        let mut sample =
            DurationSample::new(job_id, node_idx, &node.stage_name, outcome, elapsed, end);
        if let Some(label) = &node.label {
            sample = sample.with_label(label);
        }
        if let Some(repo) = &repo {
            sample = sample.with_repo(repo);
        }
        if let Some(host) = seen.host.as_ref().or(launch.host.as_ref()) {
            sample = sample.with_host(host);
        }
        // A placement that names the node (a mesh peer's advert) is that
        // node's run; one on another host without it keeps only the host.
        if let Some(node) = &seen.node {
            sample = sample.with_node(node);
        } else if seen.host.is_none()
            && let Some(node) = local_node
        {
            sample = sample.with_node(node);
        }
        if let Some(profile) = &extra.profile {
            sample = sample.with_profile(profile);
        }
        if let Some(class) = launch.class {
            sample = sample.with_class(class);
        }
        if let Some(needs) = &node.needs {
            sample = sample.with_needs(needs.clone());
        }
        if let Some(waited) = extra.waited_ms {
            sample = sample.with_queued_ms(waited);
        }
        samples.push(sample);
    }
    Ok(samples)
}

/// What `launch.json` says that a sample records. Read leniently: a job
/// launched before it existed, or a record this reader cannot parse, gives
/// nothing.
#[derive(Debug, Default, Deserialize)]
struct LaunchFacts {
    #[serde(default)]
    class: Option<QueueClass>,
    #[serde(default)]
    host: Option<String>,
}

impl LaunchFacts {
    fn read(job_dir: &Path) -> Self {
        let path = job_dir.join(LAUNCH_FILE);
        let Ok(body) = std::fs::read(&path) else {
            return Self::default();
        };
        serde_json::from_slice(&body).unwrap_or_else(|e| {
            tracing::warn!("{}: {e}", path.display());
            Self::default()
        })
    }
}

/// What `fold_job` does not keep: the admission wait, the paused time and
/// the participation profile of each node's last attempt.
#[derive(Debug, Default, Clone)]
struct NodeExtras {
    waited_ms: Option<u64>,
    paused_ms: u64,
    /// The profile of the last `stage_admitted` (the ledger's, here or on an
    /// SSH host) or `stage_placed` (a mesh peer's advert) that names one.
    profile: Option<String>,
    closed: Closed,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Closed {
    #[default]
    Open,
    /// Failed or cancelled: a later attempt (`plan resume`) reopens it, as
    /// in `fold_job`.
    Reopenable,
    Final,
}

fn fold_extras(lines: &[String], n_nodes: usize) -> Vec<NodeExtras> {
    let mut out = vec![NodeExtras::default(); n_nodes];
    for line in lines {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(node) = event
            .get("node_idx")
            .and_then(Value::as_u64)
            .and_then(|idx| usize::try_from(idx).ok())
            .and_then(|idx| out.get_mut(idx))
        else {
            continue;
        };
        let kind = event.get("kind").and_then(Value::as_str).unwrap_or("");
        let begins = matches!(kind, "stage_begin" | "stage_skipped");
        if begins && node.closed == Closed::Reopenable {
            *node = NodeExtras::default();
        }
        if node.closed != Closed::Open {
            continue;
        }
        let field = |name| event.get(name).and_then(Value::as_u64);
        if matches!(kind, "stage_admitted" | "stage_placed")
            && let Some(profile) = event
                .get("profile")
                .and_then(Value::as_str)
                .and_then(accepted_profile)
        {
            node.profile = Some(profile.to_string());
        }
        match kind {
            // A begin while still open is a re-run of a node whose driver
            // died: its run starts over.
            "stage_begin" => *node = NodeExtras::default(),
            "stage_admitted" => node.waited_ms = field("waited_ms"),
            "stage_resumed" => {
                node.paused_ms = node
                    .paused_ms
                    .saturating_add(field("paused_ms").unwrap_or(0));
            }
            "stage_end" | "stage_skipped" | "stage_upstream_failed" | "stage_pruned" => {
                node.closed = Closed::Final;
            }
            "stage_failed" => node.closed = Closed::Reopenable,
            _ => {}
        }
    }
    out
}

// ── estimate_node's process-wide state ───────────────────────────────────

/// When each (jobs dir, history file) pair was last ingested by
/// [`estimate_node`].
static LAST_INGEST: Mutex<BTreeMap<(PathBuf, PathBuf), Instant>> = Mutex::new(BTreeMap::new());

fn lazy_ingest() {
    let (Ok(jobs_dir), Ok(durations)) = (crate::paths::jobs_dir(), durations_path()) else {
        return;
    };
    {
        let mut last = LAST_INGEST.lock().unwrap_or_else(|p| p.into_inner());
        let key = (jobs_dir.clone(), durations);
        if last
            .get(&key)
            .is_some_and(|at| at.elapsed() < INGEST_INTERVAL)
        {
            return;
        }
        last.insert(key, Instant::now());
    }
    if let Err(e) = ingest(&jobs_dir) {
        tracing::warn!("duration history ingest: {e}");
    }
}

/// The parsed history, re-read only when the file's size or modification
/// time changes.
struct CachedSamples {
    path: PathBuf,
    stamp: (u64, Option<SystemTime>),
    samples: Arc<Vec<DurationSample>>,
}

static CACHE: Mutex<Option<CachedSamples>> = Mutex::new(None);

fn cached_samples() -> Result<Arc<Vec<DurationSample>>> {
    let path = durations_path()?;
    let stamp = match std::fs::metadata(&path) {
        Ok(meta) => (meta.len(), meta.modified().ok()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (0, None),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let mut cache = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(cached) = cache.as_ref()
        && cached.path == path
        && cached.stamp == stamp
    {
        return Ok(cached.samples.clone());
    }
    let samples = Arc::new(read_samples_at(&path)?);
    *cache = Some(CachedSamples {
        path,
        stamp,
        samples: samples.clone(),
    });
    Ok(samples)
}

// ── the repository of a launch ──────────────────────────────────────────

/// The repository a launch runs in, recorded in `provenance.json`: the
/// remote URL of the current directory's git toplevel (`origin`, else its
/// first remote) with any credentials removed, else the toplevel path.
/// `None` outside a repository or without git.
pub(crate) fn launch_repo() -> Option<String> {
    launch_repo_in(&std::env::current_dir().ok()?)
}

/// [`launch_repo`] for the repository holding `dir`.
fn launch_repo_in(dir: &Path) -> Option<String> {
    let toplevel = git(Some(dir), &["rev-parse", "--show-toplevel"])?;
    let top = Some(Path::new(&toplevel));
    let remote = git(top, &["config", "--get", "remote.origin.url"]).or_else(|| {
        let remotes = git(top, &["remote"])?;
        let first = remotes.lines().next()?.trim();
        git(top, &["config", "--get", &format!("remote.{first}.url")])
    });
    Some(remote.map_or(toplevel, |url| strip_credentials(&url)))
}

fn git(dir: Option<&Path>, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    if let Some(dir) = dir {
        cmd.arg("-C").arg(dir);
    }
    let out = cmd
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (!text.is_empty()).then_some(text)
}

/// `scheme://user:secret@host/path` without `user:secret@`. Other forms
/// (`git@host:path`, a path) are returned as they are.
pub(crate) fn strip_credentials(url: &str) -> String {
    let url = url.trim();
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_string();
    };
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    match authority.rsplit_once('@') {
        Some((_, host)) => format!("{scheme}://{host}{path}"),
        None => url.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(job: &str, idx: u32, workload: &str, ms: u64, end: u64) -> DurationSample {
        DurationSample::new(job, idx, "stage", SampleOutcome::Done, ms, end).with_label(workload)
    }

    #[test]
    fn credentials_are_stripped_from_remote_urls() {
        assert_eq!(
            strip_credentials("https://user:tok3n@github.com/o/r.git\n"),
            "https://github.com/o/r.git"
        );
        assert_eq!(
            strip_credentials("ssh://git@host:22/o/r"),
            "ssh://host:22/o/r"
        );
        assert_eq!(
            strip_credentials("https://github.com/o/r"),
            "https://github.com/o/r"
        );
        assert_eq!(
            strip_credentials("git@github.com:o/r.git"),
            "git@github.com:o/r.git"
        );
        assert_eq!(strip_credentials("/srv/repos/r"), "/srv/repos/r");
    }

    /// Skipped (with a note) where no `git` is installed.
    #[test]
    fn launch_repo_is_the_remote_else_the_toplevel() {
        let run = |dir: &Path, args: &[&str]| {
            let ok = std::process::Command::new("git")
                .arg("-C")
                .arg(dir)
                .args(args)
                .output()
                .is_ok_and(|out| out.status.success());
            assert!(ok, "git {args:?}");
        };
        if git(None, &["--version"]).is_none() {
            eprintln!("skipped: no git");
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let checkout = tmp.path().join("checkout");
        std::fs::create_dir_all(checkout.join("sub")).unwrap();
        run(&checkout, &["init", "-q"]);
        let canonical = |p: &str| Path::new(p).canonicalize().unwrap();
        let toplevel = launch_repo_in(&checkout.join("sub")).unwrap();
        assert_eq!(canonical(&toplevel), checkout.canonicalize().unwrap());

        run(
            &checkout,
            &["remote", "add", "upstream", "https://example.org/up/r.git"],
        );
        assert_eq!(
            launch_repo_in(&checkout).as_deref(),
            Some("https://example.org/up/r.git")
        );
        run(
            &checkout,
            &[
                "remote",
                "add",
                "origin",
                "https://user:s3cret@example.org/o/r.git",
            ],
        );
        assert_eq!(
            launch_repo_in(&checkout.join("sub")).as_deref(),
            Some("https://example.org/o/r.git"),
            "origin wins, without its credentials"
        );
    }

    #[test]
    fn nearest_rank_percentiles() {
        let five = [1000, 2000, 3000, 4000, 5000];
        assert_eq!(nearest_rank(&five, 50), 3000);
        assert_eq!(nearest_rank(&five, 80), 4000);
        let four = [10, 20, 30, 40];
        assert_eq!(nearest_rank(&four, 50), 20);
        assert_eq!(nearest_rank(&four, 80), 40);
        assert_eq!(nearest_rank(&[7], 50), 7);
        assert_eq!(nearest_rank(&[7], 80), 7);
    }

    #[test]
    fn estimate_uses_the_last_window_of_done_samples() {
        // 60 samples of 1..=60 s, then the window keeps the last 50 by end time.
        let mut samples: Vec<_> = (1..=60u64)
            .map(|i| sample(&format!("j{i:02}"), 0, "w", i * 1000, 1_000 + i))
            .collect();
        samples.push(
            DurationSample::new("failed", 0, "stage", SampleOutcome::Failed, 999_999, 5_000)
                .with_label("w"),
        );
        samples.reverse();
        let est = estimate_from(&samples, &EstimateKey::new(None, "w"));
        // Window = 11..=60 s: nearest-rank median is the 25th (35 s), p80 the 40th (50 s).
        assert_eq!(est, Estimate::known(50, 35_000, 50_000, None));
    }

    #[test]
    fn repo_falls_back_to_unkeyed_samples_only_when_it_has_none() {
        let mut samples = vec![
            sample("a", 0, "w", 1000, 1),
            sample("b", 0, "w", 1000, 2),
            sample("c", 0, "w", 1000, 3),
        ];
        let repo = EstimateKey::new(Some("r".into()), "w");
        assert_eq!(
            estimate_from(&samples, &repo),
            Estimate::known(3, 1000, 1000, None)
        );
        samples.push(sample("d", 0, "w", 5000, 4).with_repo("r"));
        assert_eq!(
            estimate_from(&samples, &repo),
            Estimate::no_history(1, DEFAULT_MIN_SAMPLES)
        );
        assert_eq!(
            key_estimate(&samples, Some("other"), "w"),
            Estimate::no_history(0, DEFAULT_MIN_SAMPLES)
        );
    }

    fn on(job: &str, node: &str, ms: u64, end: u64) -> DurationSample {
        sample(job, 0, "w", ms, end).with_node(node)
    }

    fn detail(samples: &[DurationSample], node: &str, ctx: &NodeContext) -> DetailedEstimate {
        estimate_detail(samples, &EstimateKey::new(None, "w").with_node(node), ctx)
    }

    #[test]
    fn a_node_key_uses_that_nodes_samples_first() {
        let samples = vec![
            on("a1", "fast", 1_000, 1),
            on("a2", "fast", 1_000, 2),
            on("a3", "fast", 1_000, 3),
            on("b1", "slow", 9_000, 4),
            on("b2", "slow", 9_000, 5),
            on("b3", "slow", 9_000, 6),
        ];
        let ctx = NodeContext::new();
        let fast = detail(&samples, "fast", &ctx);
        assert_eq!(fast.estimate, Estimate::known(3, 1_000, 1_000, None));
        assert_eq!(fast.basis, Some(EstimateBasis::Node));
        let slow = detail(&samples, "slow", &ctx);
        assert_eq!(slow.estimate, Estimate::known(3, 9_000, 9_000, None));
        // Without a node, every sample counts, exactly as before.
        let any = estimate_detail(&samples, &EstimateKey::new(None, "w"), &ctx);
        assert_eq!(any.estimate, Estimate::known(6, 1_000, 9_000, None));
        assert_eq!(any.basis, None);
    }

    #[test]
    fn a_node_without_history_falls_back_to_calibrated_speeds() {
        let samples = vec![
            on("a1", "desk", 10_000, 1),
            on("a2", "desk", 10_000, 2),
            on("a3", "desk", 10_000, 3),
        ];
        // `laptop` runs the calibration at half the desktop's speed.
        let ctx = NodeContext::new()
            .with_speed("desk", 2.0)
            .with_speed("laptop", 1.0);
        let est = detail(&samples, "laptop", &ctx);
        assert_eq!(est.estimate, Estimate::known(3, 20_000, 20_000, None));
        assert_eq!(est.basis, Some(EstimateBasis::Calibrated));

        // Its own runs, once there are enough, win over the scaled ones.
        let mut with_own = samples.clone();
        with_own.extend([on("l1", "laptop", 15_000, 4), on("l2", "laptop", 15_000, 5)]);
        let est = detail(&with_own, "laptop", &ctx);
        assert_eq!(est.basis, Some(EstimateBasis::Calibrated));
        assert_eq!(est.estimate, Estimate::known(5, 20_000, 20_000, None));
        with_own.push(on("l3", "laptop", 15_000, 6));
        let est = detail(&with_own, "laptop", &ctx);
        assert_eq!(est.basis, Some(EstimateBasis::Node));
        assert_eq!(est.estimate, Estimate::known(3, 15_000, 15_000, None));

        // Uncalibrated, the other nodes' runs count as recorded.
        let est = detail(
            &samples,
            "laptop",
            &NodeContext::new().with_speed("desk", 2.0),
        );
        assert_eq!(est.estimate, Estimate::known(3, 10_000, 10_000, None));
        assert_eq!(est.basis, Some(EstimateBasis::AllNodes));
    }

    #[test]
    fn samples_from_before_node_identities_are_placed_by_host() {
        let ctx = NodeContext::new().with_local("host-me", "box");
        let old = |job: &str, host: Option<&str>| {
            let s = sample(job, 0, "w", 1, 1);
            match host {
                Some(h) => s.with_host(h),
                None => s,
            }
        };
        assert_eq!(ctx.origin(&old("a", None)), Some("host-me"));
        assert_eq!(ctx.origin(&old("b", Some("box"))), Some("host-me"));
        assert_eq!(ctx.origin(&old("c", Some("worker-7"))), Some("worker-7"));
        let tagged = old("d", Some("box")).with_node("peer-x");
        assert_eq!(ctx.origin(&tagged), Some("peer-x"));
        assert_eq!(NodeContext::new().origin(&old("e", None)), None);

        let samples = vec![
            old("a", None),
            old("b", Some("box")),
            old("c", Some("box")),
            old("d", Some("worker-7")),
        ];
        let mine = detail(&samples, "host-me", &ctx);
        assert_eq!(mine.basis, Some(EstimateBasis::Node));
        assert_eq!(mine.estimate, Estimate::known(3, 1, 1, None));
    }

    /// A one-node done job whose status log carries `placed`, a
    /// `stage_placed` line (or none).
    fn placed_job(placed: Option<&str>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let plan = serde_json::json!({
            "name": "run",
            "nodes": [{"idx": 0, "stage_name": "fit", "args_summary": "", "label": "fit"}],
            "edges": [],
        });
        std::fs::write(dir.path().join("plan.json"), plan.to_string()).unwrap();
        let mut lines = vec![line("stage_begin", 0, r#","at_ms":1000"#)];
        lines.extend(placed.map(|extra| line("stage_placed", 0, extra)));
        lines.push(line("stage_end", 0, r#","at_ms":4000"#));
        std::fs::write(dir.path().join("status.jsonl"), lines.join("\n") + "\n").unwrap();
        dir
    }

    /// A stage a mesh peer ran is that peer's sample (PT-EST learns per node
    /// from remote runs); an SSH placement without a node keeps its host; a
    /// local run and a `stage_placed` from before the node field keep
    /// working as before.
    #[test]
    fn a_placement_that_names_the_node_attributes_the_sample_to_it() {
        let one = |placed: Option<&str>| {
            let job = placed_job(placed);
            let mut samples = job_samples(job.path(), "j", Some("node-local")).unwrap();
            assert_eq!(samples.len(), 1);
            samples.remove(0)
        };
        let mesh = one(Some(r#","target":"p2p","host":"desk","node":"node-desk""#));
        assert_eq!(mesh.node.as_deref(), Some("node-desk"), "{mesh:?}");
        assert_eq!(mesh.host.as_deref(), Some("desk"));
        assert_eq!(mesh.elapsed_ms, 3000);
        let ctx = NodeContext::new().with_local("node-local", "box");
        assert_eq!(ctx.origin(&mesh), Some("node-desk"));

        let ssh = one(Some(r#","target":"ssh","host":"worker-7""#));
        assert_eq!(ssh.node, None, "an old-style placement names no node");
        assert_eq!(ctx.origin(&ssh), Some("worker-7"));

        let local = one(None);
        assert_eq!(local.node.as_deref(), Some("node-local"));
    }

    /// A node identity belongs to the first peer that ran a stage under
    /// it; a second peer naming it is refused, and the binding outlives the
    /// process (it is on disk).
    #[test]
    fn a_node_identity_stays_with_the_first_peer_that_claimed_it() {
        let dir = tempfile::tempdir().unwrap();
        assert!(bind_node_peer_in(dir.path(), "node-desk", "peer-a", &|| true).unwrap());
        assert!(bind_node_peer_in(dir.path(), "node-desk", "peer-a", &|| true).unwrap());
        assert!(
            !bind_node_peer_in(dir.path(), "node-desk", "peer-b", &|| true).unwrap(),
            "a second peer cannot claim node-desk"
        );
        assert!(bind_node_peer_in(dir.path(), "node-lab", "peer-b", &|| true).unwrap());
        let file = std::fs::read_to_string(dir.path().join(NODE_PEERS_FILE)).unwrap();
        assert!(
            file.contains("peer-a") && file.contains("node-lab"),
            "{file}"
        );
    }

    /// A peer the registry does not trust creates no binding, so it cannot
    /// squat an honest node's identity before that node runs anything.
    #[test]
    fn an_untrusted_peer_cannot_create_a_binding() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!bind_node_peer_in(dir.path(), "node-desk", "squatter", &|| false).unwrap());
        assert!(
            bind_node_peer_in(dir.path(), "node-desk", "honest", &|| true).unwrap(),
            "the honest, trusted peer still binds its node"
        );
        assert!(!bind_node_peer_in(dir.path(), "node-desk", "squatter", &|| false).unwrap());
    }

    /// Dropping a peer's bindings (its key rotated, or it was removed) lets
    /// another trusted peer take the node.
    #[test]
    fn after_unbinding_another_trusted_peer_can_bind() {
        let dir = tempfile::tempdir().unwrap();
        assert!(bind_node_peer_in(dir.path(), "node-desk", "old-key", &|| true).unwrap());
        assert!(bind_node_peer_in(dir.path(), "node-lab", "old-key", &|| true).unwrap());
        assert!(bind_node_peer_in(dir.path(), "node-gpu", "other", &|| true).unwrap());
        assert!(!bind_node_peer_in(dir.path(), "node-desk", "new-key", &|| true).unwrap());
        assert_eq!(unbind_peer_in(dir.path(), "old-key").unwrap(), 2);
        assert!(bind_node_peer_in(dir.path(), "node-desk", "new-key", &|| true).unwrap());
        assert!(
            !bind_node_peer_in(dir.path(), "node-gpu", "new-key", &|| true).unwrap(),
            "other peers' bindings stay"
        );
        assert_eq!(unbind_peer_in(dir.path(), "nobody").unwrap(), 0);
    }

    /// A rotation moves the old key's bindings to the new key, and refuses
    /// (changing nothing) when the node is held by a key outside it.
    #[test]
    fn a_rotation_moves_the_old_keys_bindings_to_the_new_key() {
        let dir = tempfile::tempdir().unwrap();
        assert!(bind_node_peer_in(dir.path(), "node-desk", "key-a", &|| true).unwrap());
        assert!(bind_node_peer_in(dir.path(), "node-gpu", "other", &|| true).unwrap());
        let from = ["key-a".to_string()];
        assert!(
            !transfer_node_bindings_in(dir.path(), "node-gpu", &from, "key-b").unwrap(),
            "node-gpu is held by a key outside the rotation"
        );
        assert_eq!(
            read_node_bindings_in(dir.path()).unwrap()["node-desk"],
            "key-a"
        );
        assert!(transfer_node_bindings_in(dir.path(), "node-desk", &from, "key-b").unwrap());
        let bindings = read_node_bindings_in(dir.path()).unwrap();
        assert_eq!(bindings["node-desk"], "key-b");
        assert_eq!(bindings["node-gpu"], "other", "other peers' bindings stay");
        // The new key keeps the node; the old one cannot claim it back.
        assert!(bind_node_peer_in(dir.path(), "node-desk", "key-b", &|| true).unwrap());
        assert!(!bind_node_peer_in(dir.path(), "node-desk", "key-a", &|| true).unwrap());
        // An unbound node, or one already held by the new key, is no refusal.
        assert!(transfer_node_bindings_in(dir.path(), "node-new", &from, "key-b").unwrap());
        assert!(transfer_node_bindings_in(dir.path(), "node-desk", &from, "key-b").unwrap());
    }

    /// `node`'s run of `ms` under `profile`, ending at `end`.
    fn under(job: &str, node: &str, profile: &str, ms: u64, end: u64) -> DurationSample {
        on(job, node, ms, end).with_profile(profile)
    }

    fn under_profile(
        samples: &[DurationSample],
        node: &str,
        profile: &str,
        ctx: &NodeContext,
    ) -> DetailedEstimate {
        let key = EstimateKey::new(None, "w")
            .with_node(node)
            .with_profile(profile);
        estimate_detail(samples, &key, ctx)
    }

    /// PT-EST by profile: a node's estimate under `present` uses its runs
    /// under `present`, and under `away` its runs under `away`, where the
    /// estimate over every profile mixes them.
    #[test]
    fn estimates_differ_by_profile() {
        let samples = vec![
            under("p1", "desk", "present", 40_000, 1),
            under("a1", "desk", "away", 10_000, 2),
            under("p2", "desk", "present", 40_000, 3),
            under("a2", "desk", "away", 10_000, 4),
            under("p3", "desk", "present", 40_000, 5),
            under("a3", "desk", "away", 10_000, 6),
        ];
        let ctx = NodeContext::new();
        let present = under_profile(&samples, "desk", "present", &ctx);
        assert_eq!(present.estimate, Estimate::known(3, 40_000, 40_000, None));
        assert_eq!(present.basis, Some(EstimateBasis::Node));
        let away = under_profile(&samples, "desk", "away", &ctx);
        assert_eq!(away.estimate, Estimate::known(3, 10_000, 10_000, None));
        assert_eq!(away.basis, Some(EstimateBasis::Node));
        // Without a profile every run of the node counts, as before.
        let any = detail(&samples, "desk", &ctx);
        assert_eq!(any.estimate, Estimate::known(6, 10_000, 40_000, None));
        assert_eq!(any.basis, Some(EstimateBasis::Node));
    }

    /// A profile with too few runs of its own falls back to the node's runs
    /// under `unknown` (history from before profiles were recorded), then
    /// to its runs under every profile, then to every node's.
    #[test]
    fn a_profile_without_history_falls_back_to_unknown_then_every_profile() {
        let ctx = NodeContext::new();
        let mut samples = vec![
            under("p1", "desk", "present", 40_000, 1),
            under("u1", "desk", UNKNOWN_PROFILE, 20_000, 2),
            under("u2", "desk", UNKNOWN_PROFILE, 20_000, 3),
            under("u3", "desk", UNKNOWN_PROFILE, 20_000, 4),
            under("a1", "desk", "away", 10_000, 5),
            under("a2", "desk", "away", 10_000, 6),
            under("a3", "desk", "away", 10_000, 7),
            under("l1", "laptop", "present", 90_000, 8),
            under("l2", "laptop", "present", 90_000, 9),
            under("l3", "laptop", "present", 90_000, 10),
        ];
        // One `present` run is too few: the `unknown` runs stand in, not the
        // `away` ones and not another node's `present` ones.
        let present = under_profile(&samples, "desk", "present", &ctx);
        assert_eq!(present.basis, Some(EstimateBasis::UnknownProfile));
        assert_eq!(present.estimate, Estimate::known(3, 20_000, 20_000, None));
        // A profile no run was recorded under (a trigger's named one) too.
        let game = under_profile(&samples, "desk", "game", &ctx);
        assert_eq!(game.basis, Some(EstimateBasis::UnknownProfile));

        // Without `unknown` runs: every profile of this node.
        samples.retain(|s| s.profile != UNKNOWN_PROFILE);
        let present = under_profile(&samples, "desk", "present", &ctx);
        assert_eq!(present.basis, Some(EstimateBasis::AnyProfile));
        assert_eq!(present.estimate, Estimate::known(4, 10_000, 40_000, None));

        // Enough runs of its own under the profile win again.
        samples.push(under("p2", "desk", "present", 40_000, 11));
        samples.push(under("p3", "desk", "present", 40_000, 12));
        let present = under_profile(&samples, "desk", "present", &ctx);
        assert_eq!(present.basis, Some(EstimateBasis::Node));
        assert_eq!(present.estimate, Estimate::known(3, 40_000, 40_000, None));

        // A node with no runs at all borrows every node's, every profile.
        let new = under_profile(&samples, "new-box", "present", &ctx);
        assert_eq!(new.basis, Some(EstimateBasis::AllNodes));
        // `unknown` asked for directly is the node's own runs under it.
        let samples = vec![
            under("u1", "desk", UNKNOWN_PROFILE, 20_000, 1),
            under("u2", "desk", UNKNOWN_PROFILE, 20_000, 2),
            under("u3", "desk", UNKNOWN_PROFILE, 20_000, 3),
        ];
        let unknown = under_profile(&samples, "desk", UNKNOWN_PROFILE, &ctx);
        assert_eq!(unknown.basis, Some(EstimateBasis::Node));
    }

    /// The history from before profiles: lines without `profile` read as
    /// `unknown`, and the migration writes it into exactly those lines,
    /// once, keeping lines that name one or do not parse.
    #[test]
    fn migration_gives_old_lines_the_unknown_profile() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DURATIONS_FILE);
        assert_eq!(migrate_profiles(&path).unwrap(), 0, "no file, nothing");
        assert!(!path.exists(), "a missing history is not created");
        let old = r#"{"workload":"w","stage":"s","node":"desk","elapsed_ms":5,"outcome":"done","finished_unix_ms":9,"job_id":"old","node_idx":0}"#;
        let new = serde_json::to_string(&under("new", "desk", "away", 7, 10)).unwrap();
        let junk = r#"{"workload":"cut"#;
        std::fs::write(&path, format!("{old}\n{new}\n{junk}\n")).unwrap();
        let before = read_samples_at(&path).unwrap();
        assert_eq!(before[0].profile, UNKNOWN_PROFILE, "read as unknown");

        assert_eq!(migrate_profiles(&path).unwrap(), 1);
        let body = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 3, "{body}");
        assert!(lines[0].contains(r#""profile":"unknown""#), "{body}");
        assert_eq!(lines[1], new, "a line with a profile is kept as it is");
        assert_eq!(lines[2], junk, "a line that does not parse is kept");
        assert_eq!(read_samples_at(&path).unwrap(), before, "same samples");

        let migrated = std::fs::read(&path).unwrap();
        assert_eq!(migrate_profiles(&path).unwrap(), 0);
        assert_eq!(std::fs::read(&path).unwrap(), migrated, "idempotent");
    }

    /// A profile another machine names is filed only when it is a profile
    /// name of at most 64 bytes; a status line naming anything else gives
    /// the run no profile (`unknown`).
    #[test]
    fn only_a_profile_name_is_filed() {
        let longest = "p".repeat(MAX_PROFILE_LEN);
        for good in ["present", "away", "game_2", "x-y", longest.as_str()] {
            assert_eq!(accepted_profile(good), Some(good));
        }
        let too_long = "p".repeat(MAX_PROFILE_LEN + 1);
        for bad in ["", "Away", "a b", "x/y", "\u{1b}[31mred", "é", &too_long] {
            assert_eq!(accepted_profile(bad), None, "{bad:?}");
        }
        let lines = vec![
            line("stage_begin", 0, ""),
            line(
                "stage_admitted",
                0,
                r#","waited_ms":1,"profile":"Away\u001b[0m""#,
            ),
            line("stage_end", 0, ""),
            line("stage_begin", 1, ""),
            line("stage_placed", 1, r#","target":"p2p","profile":"""#),
            line("stage_end", 1, ""),
        ];
        let extras = fold_extras(&lines, 2);
        assert_eq!(extras[0].profile, None);
        assert_eq!(extras[1].profile, None);
    }

    #[test]
    fn compaction_keeps_the_newest_per_profile() {
        let samples = vec![
            under("a", "x", "present", 1, 30),
            under("b", "x", "away", 1, 10),
            under("c", "x", "present", 1, 20),
        ];
        let kept: Vec<String> = compact(samples, 1).into_iter().map(|s| s.job_id).collect();
        assert_eq!(kept, ["a", "b"]);
    }

    /// A run records the profile its node was admitted (`stage_admitted`,
    /// here or forwarded from an SSH host) or placed (`stage_placed`, a mesh
    /// peer's advert) under; a re-run starts over.
    #[test]
    fn the_profile_comes_from_the_admission_or_placement_of_the_last_attempt() {
        let lines = vec![
            line("stage_begin", 0, ""),
            line("stage_admitted", 0, r#","waited_ms":1,"profile":"present""#),
            line("stage_end", 0, ""),
            line("stage_begin", 1, ""),
            line(
                "stage_placed",
                1,
                r#","target":"p2p","node":"peer-desk","profile":"away""#,
            ),
            line("stage_end", 1, ""),
            line("stage_begin", 2, ""),
            line("stage_admitted", 2, r#","waited_ms":1,"profile":"present""#),
            line("stage_failed", 2, r#","error":"boom""#),
            line("stage_begin", 2, ""),
            line("stage_admitted", 2, r#","waited_ms":1"#),
            line("stage_end", 2, ""),
        ];
        let extras = fold_extras(&lines, 3);
        assert_eq!(extras[0].profile.as_deref(), Some("present"));
        assert_eq!(extras[1].profile.as_deref(), Some("away"));
        assert_eq!(extras[2].profile, None, "the re-run named none");

        // Through to the sample of a finished job.
        let job = placed_job(None);
        let status = job.path().join("status.jsonl");
        let body = std::fs::read_to_string(&status).unwrap().replace(
            "\n{\"kind\":\"stage_end\"",
            &format!(
                "\n{}\n{{\"kind\":\"stage_end\"",
                line(
                    "stage_admitted",
                    0,
                    r#","waited_ms":0,"profile":"away","at_ms":1000"#
                )
            ),
        );
        std::fs::write(&status, body).unwrap();
        let samples = job_samples(job.path(), "j", Some("node-local")).unwrap();
        assert_eq!(samples[0].profile, "away", "{samples:?}");
        let plain = placed_job(None);
        let samples = job_samples(plain.path(), "j", Some("node-local")).unwrap();
        assert_eq!(samples[0].profile, UNKNOWN_PROFILE, "none recorded");
    }

    #[test]
    fn speeds_round_trip_and_replace() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_speeds_in(dir.path()).unwrap().is_empty());
        record_speed_in(dir.path(), NodeSpeed::new("a", 1.5, 600, 5, 1, 10)).unwrap();
        record_speed_in(dir.path(), NodeSpeed::new("b", 0.5, 1800, 5, 1, 11)).unwrap();
        record_speed_in(dir.path(), NodeSpeed::new("a", 2.0, 450, 5, 1, 12)).unwrap();
        let speeds = read_speeds_in(dir.path()).unwrap();
        assert_eq!(speeds.len(), 2);
        assert_eq!(speeds["a"].speed, 2.0);
        assert_eq!(speeds["b"].best_ms, 1800);
    }

    #[test]
    fn compaction_keeps_the_newest_per_node() {
        let samples = vec![
            on("a", "x", 1, 30),
            on("b", "y", 1, 10),
            on("c", "x", 1, 20),
        ];
        let kept: Vec<String> = compact(samples, 1).into_iter().map(|s| s.job_id).collect();
        assert_eq!(kept, ["a", "b"]);
    }

    #[test]
    fn compaction_keeps_the_newest_per_key_in_file_order() {
        let samples = vec![
            sample("a", 0, "x", 1, 30),
            sample("b", 0, "x", 1, 10),
            sample("c", 0, "y", 1, 5),
            sample("d", 0, "x", 1, 20),
        ];
        let kept: Vec<String> = compact(samples, 2).into_iter().map(|s| s.job_id).collect();
        assert_eq!(kept, ["a", "c", "d"]);
    }

    #[test]
    fn compact_if_above_rewrites_only_a_large_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DURATIONS_FILE);
        let samples: Vec<_> = (0..10u64)
            .map(|i| sample(&format!("j{i}"), 0, "w", 1, i))
            .collect();
        append(&path, &samples).unwrap();
        let len = std::fs::metadata(&path).unwrap().len();
        assert!(!compact_if_above(&path, len, 3).unwrap());
        assert_eq!(read_samples_at(&path).unwrap().len(), 10);
        assert!(compact_if_above(&path, len - 1, 3).unwrap());
        let left: Vec<String> = read_samples_at(&path)
            .unwrap()
            .into_iter()
            .map(|s| s.job_id)
            .collect();
        assert_eq!(left, ["j7", "j8", "j9"]);
    }

    #[test]
    fn append_after_an_unterminated_tail_starts_a_new_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DURATIONS_FILE);
        std::fs::write(&path, "{\"workload\":\"cut").unwrap();
        append(&path, &[sample("j", 0, "w", 5, 6)]).unwrap();
        let read = read_samples_at(&path).unwrap();
        assert_eq!(read, [sample("j", 0, "w", 5, 6)]);
    }

    fn line(kind: &str, idx: u32, extra: &str) -> String {
        format!(r#"{{"kind":"{kind}","node_idx":{idx},"stage_name":"s"{extra}}}"#)
    }

    #[test]
    fn extras_keep_the_last_attempts_wait_and_pauses() {
        let lines = vec![
            line("stage_begin", 0, ""),
            line("stage_admitted", 0, r#","waited_ms":900"#),
            line("stage_resumed", 0, r#","paused_ms":100"#),
            line("stage_resumed", 0, r#","paused_ms":50"#),
            line("stage_failed", 0, r#","error":"boom""#),
            // A stray event after the end changes nothing.
            line("stage_resumed", 0, r#","paused_ms":7"#),
            line("stage_begin", 1, ""),
            line("stage_resumed", 1, r#","paused_ms":40"#),
            line("stage_end", 1, ""),
            line("stage_begin", 1, ""),
        ];
        let extras = fold_extras(&lines, 2);
        assert_eq!(extras[0].waited_ms, Some(900));
        assert_eq!(extras[0].paused_ms, 150);
        assert_eq!(extras[1].paused_ms, 40, "a done node is not reopened");

        // A resume re-runs the failed node: its first attempt no longer counts.
        let mut resumed = lines;
        resumed.push(line("stage_begin", 0, ""));
        resumed.push(line("stage_resumed", 0, r#","paused_ms":3"#));
        resumed.push(line("stage_end", 0, ""));
        let extras = fold_extras(&resumed, 2);
        assert_eq!(extras[0].waited_ms, None);
        assert_eq!(extras[0].paused_ms, 3);
    }

    #[test]
    fn watermark_floor_and_seen_pruning() {
        let mut mark = Watermark::default();
        assert_eq!(mark.floor(), None);
        let job = |id: &str, state_ms| FinishedJob {
            id: id.into(),
            dir: PathBuf::new(),
            state_ms,
        };
        mark.advance(1_000_000, &[job("old", 900_000), job("new", 990_000)]);
        assert_eq!(mark.floor(), Some(1_000_000 - RESCAN_OVERLAP_MS));
        assert_eq!(mark.seen.keys().collect::<Vec<_>>(), ["new"]);
    }
}
